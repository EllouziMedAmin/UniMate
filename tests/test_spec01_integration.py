"""Cross-ticket integration test exercising Tickets 01 -> 02 -> 03 -> 04 together."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from core.config import UniMateConfig
from core.events import Event, EventType
from core.llm import DynamicFallbackProvider, LLMMessage, LLMProvider, LLMResponse, ToolCall
from core.moodle import MoodleClient
from core.runtime import create_runtime
from core.tools import ToolRegistry


class _FailRateLimitProvider(LLMProvider):
    provider_id = "gemini"
    model_name = "gemini-primary-429"

    def generate(self, system_prompt, messages, registry, *, allow_tools=True):
        raise RuntimeError("429 RESOURCE_EXHAUSTED quota")


class _IntegratedScriptedProvider(LLMProvider):
    """Single scripted provider driving failover (T01), subgraphs/compaction (T02), policy/critic/debrief (T03), and HITL (T04)."""

    provider_id = "gemini"
    model_name = "gemini-backup-ok"

    def __init__(self, state_box: dict[str, Any]) -> None:
        self._box = state_box
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        system_prompt: str,
        messages: list[LLMMessage],
        registry: ToolRegistry,
        *,
        allow_tools: bool = True,
    ) -> LLMResponse:
        sys_low = system_prompt.lower()
        if "supervisor router" in sys_low:
            txt = (messages[-1].content if messages else "").lower()
            route = "course"
            if "hw2" in txt or "assignment" in txt or "quiz me" in txt:
                route = "assignment"
            elif "lecture note" in txt:
                route = "lecture"
            mode = "socratic" if "just quiz me" in txt else ""
            reason = "Student asked for quiz-only guidance." if mode else ""
            return LLMResponse(
                text=json.dumps({"route": route, "assist_mode_override": mode, "override_reason": reason}),
                provider_used=self.provider_id,
                model_used=self.model_name,
            )
        if "academic integrity policy scanner" in sys_low:
            txt = (messages[-1].content if messages else "").lower()
            if "explicitly forbidden" in txt:
                return LLMResponse(
                    text=json.dumps({"ai_restricted": True, "snippet": "AI is explicitly forbidden"}),
                    provider_used=self.provider_id,
                    model_used=self.model_name,
                )
            return LLMResponse(
                text='{"ai_restricted": false, "snippet": ""}',
                provider_used=self.provider_id,
                model_used=self.model_name,
            )
        self.calls.append({
            "system_prompt": system_prompt,
            "messages": list(messages),
            "tool_names": registry.names(),
            "allow_tools": allow_tools,
        })
        if "condense earlier university assistant conversation history" in system_prompt.lower():
            return LLMResponse(
                text="Compacted DS201 study context and lecture notes.",
                provider_used=self.provider_id,
                model_used=self.model_name,
            )
        if "socratic debrief coach" in system_prompt.lower():
            return LLMResponse(
                text=(
                    "**Verified Artifact Summary:** Uploaded `hw2_final.pdf` draft and saved `HW2 Rubric Checklist`.\n\n"
                    "**Conceptual Walkthrough:** Grounded in [DS201 · Lecture04_Regularization.pdf · p.7].\n\n"
                    "**Socratic Check:** How does L2 regularization affect the condition number of X^T X?"
                ),
                provider_used=self.provider_id,
                model_used=self.model_name,
            )

        last = messages[-1]
        if last.role == "user":
            low = last.content.lower()
            if "deadlines" in low:
                return LLMResponse(
                    tool_calls=[ToolCall(id="i_dl", name="moodle_list_deadlines", args={"course_code": "DS201"})],
                    provider_used=self.provider_id,
                    model_used=self.model_name,
                )
            if "lecture note" in low:
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id=f"i_lec_{len(self.calls)}",
                            name="notes_save",
                            args={"course_code": "DS201", "title": f"Lecture Recap {len(self.calls)}", "content_md": "Ridge " * 80},
                        )
                    ],
                    provider_used=self.provider_id,
                    model_used=self.model_name,
                )
            if "just quiz me" in low:
                return LLMResponse(
                    text="Explain why Ridge shrinks correlated feature weights instead of zeroing them.",
                    provider_used=self.provider_id,
                    model_used=self.model_name,
                )
            if "[rubric critic — retry" in low:
                self._box["critic_resolved"] = True
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="i_fix_upload",
                            name="moodle_submit_draft",
                            args={
                                "assign_id": "9001",
                                "file_path": str(self._box["draft_v1"]),
                                "course_code": "DS201",
                                "assignment_title": "HW2 Regularization",
                            },
                        )
                    ],
                    provider_used=self.provider_id,
                    model_used=self.model_name,
                )
            if "hw2" in low:
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="i_asn_note",
                            name="notes_save",
                            args={"course_code": "DS201", "title": "HW2 Rubric Checklist", "content_md": "Checked plots."},
                        )
                    ],
                    provider_used=self.provider_id,
                    model_used=self.model_name,
                )

        if last.role == "tool":
            return LLMResponse(
                text=f"Completed {last.tool_name}.",
                provider_used=self.provider_id,
                model_used=self.model_name,
            )
        return LLMResponse(text="Completed.", provider_used=self.provider_id, model_used=self.model_name)


class _FakeUploadResp:
    def __init__(self, payload: Any) -> None:
        self._payload = payload
        self.status_code = 200
        self.ok = True
        self.headers = {"Content-Type": "application/json"}

    def json(self) -> Any:
        return self._payload


class _MockUploadSession:
    def __init__(self) -> None:
        self.uploads = 0
        self.files: list[str] = []

    def get(self, url: str, params=None, stream: bool = False, timeout: float = 25.0):
        raise AssertionError(f"Unexpected GET: {url}")

    def post(self, url: str, params=None, data=None, files=None, timeout: float = 25.0):
        if "upload.php" in url:
            self.uploads += 1
            fn = str(files["file_1"][0]) if isinstance(files, dict) and "file_1" in files else ""
            self.files.append(fn)
            return _FakeUploadResp([{"itemid": 9900 + self.uploads, "filename": fn}])
        return _FakeUploadResp([])


def test_end_to_end_cross_ticket_integration_01_through_04(tmp_path: Path) -> None:
    draft_v1 = tmp_path / "hw2_v1.pdf"
    draft_v2 = tmp_path / "hw2_final.pdf"
    draft_v1.write_bytes(b"%PDF-1.4 v1")
    draft_v2.write_bytes(b"%PDF-1.4 v2 final")
    mock_sess = _MockUploadSession()
    state_box: dict[str, Any] = {"draft_v1": draft_v1, "critic_resolved": False}
    scripted = _IntegratedScriptedProvider(state_box)

    def _make_provider() -> DynamicFallbackProvider:
        return DynamicFallbackProvider([
            ("gemini", "gemini-primary-429", lambda: _FailRateLimitProvider()),
            ("gemini", "gemini-backup-ok", lambda: scripted),
        ])

    cfg = UniMateConfig(
        root_dir=tmp_path,
        data_dir=tmp_path / "data",
        db_path=tmp_path / "data" / "unimate.db",
        provider="unconfigured",
        moodle_url="https://moodle.test",
        moodle_token="fake-token",
    )

    rt1 = create_runtime(cfg, provider=_make_provider())
    rt1.moodle._client_factory = lambda: MoodleClient("https://moodle.test", "fake-token", session=mock_sess)
    rt1.memory.upsert_moodle_course(moodle_id="201", code="DS201", name="Data Science 201")
    rt1.memory.upsert_deadline(course_code="DS201", title="HW2 Regularization", due_at="2026-12-23 23:59", deadline_id="dl_9001")
    rt1.memory.index_chunk(
        source_type="material",
        source_id="mat_reg",
        course_code="DS201",
        title="Lecture04_Regularization.pdf",
        locator="p.7",
        content="Ridge regression adds lambda * I to X^T X.",
    )

    events: list[Event] = []
    unsub = rt1.bus.subscribe(None, lambda ev: events.append(ev))

    # 1. Ticket 01 failover + Ticket 02 course subgraph + EventBus streaming
    r_course = rt1.submit_prompt("List my DS201 deadlines", thread_id="thr_cross").result(timeout=10)
    assert r_course.status == "completed"
    assert r_course.route == "course"
    assert r_course.model == "gemini-backup-ok"
    assert any(e.type == EventType.STEP_PROGRESS for e in events)
    assert any(e.type == EventType.TOKEN_DELTA for e in events)

    # 2. Ticket 02 lecture subgraph + multi-turn compaction with intact <workspace_manifest>
    rt1.supervisor.close()
    from core.graph import UniMateSupervisor

    rt1.supervisor = UniMateSupervisor(
        config=cfg,
        memory=rt1.memory,
        registry=rt1.registry,
        policy=rt1.policy,
        bus=rt1.bus,
        provider=_make_provider(),
        checkpoint_db_path=cfg.data_dir / "unimate_checkpoints.db",
        summary_trigger_tokens=900,
        summary_keep_tokens=400,
        critic_fn=lambda _st: (
            {"passed": True, "blocking_fixes": [], "rubric_items": [{"id": "r1", "label": "Draft uploaded", "status": "passed", "passed": True}]}
            if state_box["critic_resolved"]
            else {"passed": False, "blocking_fixes": ["Upload the HW2 draft to Moodle"], "rubric_items": [{"id": "r1", "label": "Draft uploaded", "status": "failed"}]}
        ),
    )

    for idx in range(6):
        r_lec = rt1.submit_prompt(f"Save a lecture note #{idx} on Ridge for DS201", thread_id="thr_cross").result(timeout=10)
        assert r_lec.status == "completed"
        assert r_lec.route == "lecture"
        assert len(r_lec.undoable_audits) == 1

    # 3. Ticket 03 soft Socratic override leaves saved pref untouched
    r_soc = rt1.submit_prompt("Just quiz me, don't write code on DS201 HW2", thread_id="thr_cross").result(timeout=10)
    assert r_soc.assist_mode == "socratic"
    assert rt1.memory.get_assist_mode() == "do_then_teach"

    # 4. Ticket 03 Option C policy advisory + rubric_critic retry + Ticket 04 CONFIRM interrupt()
    r_paused = rt1.submit_prompt(
        "Work on DS201 HW2 assignment (AI is explicitly forbidden) and prepare submission.",
        thread_id="thr_cross",
    ).result(timeout=10)
    assert r_paused.status == "awaiting_approval"
    assert r_paused.route == "assignment"
    assert "AI is explicitly forbidden" in r_paused.policy_warning
    assert mock_sess.uploads == 0
    assert len(r_paused.undoable_audits) == 1  # HW2 Rubric Checklist undoable audit preserved
    apr_id = r_paused.pending_approvals[0]["id"]

    # Pre-interrupt undo works while paused
    assert rt1.undo_async(r_paused.undoable_audits[0]).result(timeout=5)[0] is True
    unsub()
    rt1.shutdown()

    # 5. Ticket 04 runtime restart + approve_async(edited_args=...) -> Critic passes -> Socratic debrief
    rt2 = create_runtime(cfg, provider=_make_provider())
    rt2.supervisor.close()
    rt2.supervisor = UniMateSupervisor(
        config=cfg,
        memory=rt2.memory,
        registry=rt2.registry,
        policy=rt2.policy,
        bus=rt2.bus,
        provider=_make_provider(),
        checkpoint_db_path=cfg.data_dir / "unimate_checkpoints.db",
        critic_fn=lambda _st: {"passed": True, "blocking_fixes": [], "rubric_items": [{"id": "r1", "label": "Draft uploaded", "status": "passed", "passed": True}]},
    )
    rt2.moodle._client_factory = lambda: MoodleClient("https://moodle.test", "fake-token", session=mock_sess)

    events2: list[Event] = []
    rt2.bus.subscribe(None, lambda ev: events2.append(ev))
    outcome = rt2.approve_async(apr_id, edited_args={"file_path": str(draft_v2)}).result(timeout=10)
    assert outcome.status == "executed"
    assert mock_sess.uploads == 1
    assert mock_sess.files == ["hw2_final.pdf"]
    assert any(e.type == EventType.APPROVAL_RESOLVED and e.payload.get("decision") == "approved" for e in events2)
    assert any(e.type == EventType.RUN_FINISHED and e.payload.get("status") == "completed" for e in events2)
    asst_final = [e.payload["text"] for e in events2 if e.type == EventType.ASSISTANT_MESSAGE][-1]
    assert "[DS201 · Lecture04_Regularization.pdf · p.7]" in asst_final
    assert "?" in asst_final

    # 6. Clean shutdown leaves zero open connections or worker threads
    graph_ref = rt2.supervisor.graph
    rt2.shutdown()
    assert getattr(graph_ref, "_unimate_checkpoint_conn", None) is None
    deadline = time.perf_counter() + 2.0
    while time.perf_counter() < deadline:
        if not any(t.name.startswith("unimate-agent") and t.is_alive() for t in threading.enumerate()):
            break
        time.sleep(0.02)
    assert not any(t.name.startswith("unimate-agent") and t.is_alive() for t in threading.enumerate())
