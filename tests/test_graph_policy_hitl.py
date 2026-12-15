"""End-to-end SPEC-01 regression suite for resumable HITL, PolicyEngine, and AgentRuntime cutover."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from core.config import UniMateConfig
from core.events import Event, EventType
from core.graph import DEFAULT_MAX_CRITIQUE_ITERS, SUBGRAPH_TOOLS, UniMateSupervisor
from core.llm import DynamicFallbackProvider, LLMMessage, LLMProvider, LLMResponse, ToolCall
from core.moodle import MoodleClient
from core.runtime import create_runtime
from core.tools import RiskTier, ToolRegistry, ToolResult, ToolSpec


class _ScriptedRuntimeProvider(LLMProvider):
    provider_id = "stub"
    model_name = "runtime-e2e-v1"

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    @staticmethod
    def _simulate_router(messages: list[LLMMessage]) -> LLMResponse:
        txt = (messages[-1].content if messages else "").lower()
        route = "course"
        if "assignment" in txt or "hw2" in txt or "rubric" in txt or "sandbox" in txt:
            route = "assignment"
        elif "lecture" in txt:
            route = "lecture"
        mode = ""
        reason = ""
        if "quiz me" in txt:
            mode = "socratic"
            reason = "Student asked for quiz-only guidance."
        elif "only fix syntax" in txt or "no explanation" in txt:
            mode = "direct"
            reason = "Student opted out of explanation/debrief."
        return LLMResponse(
            text=json.dumps({"route": route, "assist_mode_override": mode, "override_reason": reason})
        )

    @staticmethod
    def _simulate_policy(messages: list[LLMMessage]) -> LLMResponse:
        txt = (messages[-1].content if messages else "").lower()
        if "explicitly forbidden" in txt:
            return LLMResponse(text=json.dumps({"ai_restricted": True, "snippet": "AI is explicitly forbidden"}))
        return LLMResponse(text='{"ai_restricted": false, "snippet": ""}')

    def generate(
        self,
        system_prompt: str,
        messages: list[LLMMessage],
        registry: ToolRegistry,
        *,
        allow_tools: bool = True,
    ) -> LLMResponse:
        info = {
            "system_prompt": system_prompt,
            "messages": list(messages),
            "tool_names": registry.names(),
            "allow_tools": allow_tools,
        }
        sys_low = system_prompt.lower()
        if "supervisor router" in sys_low:
            return self._simulate_router(messages)
        if "academic integrity policy scanner" in sys_low:
            return self._simulate_policy(messages)
        self.calls.append(info)
        return self._handler(info, len(self.calls))


class _FakeUploadResp:
    def __init__(self, payload: Any, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self.headers = {"Content-Type": "application/json"}

    def json(self) -> Any:
        return self._payload


class _MockMoodleUploadSession:
    def __init__(self) -> None:
        self.uploads = 0
        self.uploaded_files: list[str] = []
        self.saved_assignments: list[int] = []

    def get(self, url: str, params: dict | None = None, stream: bool = False, timeout: float = 25.0):
        raise AssertionError(f"Unexpected GET during upload test: {url} {params}")

    def post(self, url: str, params=None, data=None, files=None, timeout: float = 25.0):
        if "upload.php" in url:
            self.uploads += 1
            fname = ""
            if isinstance(files, dict) and "file_1" in files:
                fname = str(files["file_1"][0])
            self.uploaded_files.append(fname)
            return _FakeUploadResp([{"itemid": 888001 + self.uploads, "filename": fname}])
        data = dict(data or {})
        fn = data.get("wsfunction", "")
        assert fn != "mod_assign_submit_for_grading"
        if fn == "mod_assign_save_submission":
            self.saved_assignments.append(int(data["assignmentid"]))
            return _FakeUploadResp([])
        raise AssertionError(f"Unexpected POST wsfunction: {fn}")


def _tmp_cfg(tmp_path: Path, **overrides: Any) -> UniMateConfig:
    defaults: dict[str, Any] = dict(
        root_dir=tmp_path,
        data_dir=tmp_path / "data",
        db_path=tmp_path / "data" / "unimate.db",
        provider="unconfigured",
        moodle_url="https://moodle.test",
        moodle_token="fake-token",
        max_steps=6,
        socratic_default=True,
    )
    defaults.update(overrides)
    return UniMateConfig(**defaults)


def test_hp1_hp2_hp3_runtime_routing_streaming_debrief_and_soft_override(tmp_path: Path) -> None:
    def handler(call: dict[str, Any], _idx: int) -> LLMResponse:
        sys_txt = call["system_prompt"]
        if "socratic debrief coach" in sys_txt.lower():
            return LLMResponse(
                text=(
                    "**Verified Artifact Summary:** Saved `HW2 Notes`.\n\n"
                    "**Conceptual Walkthrough:** Grounded in [DS201 · Lecture03_SVD.pdf · p.4].\n\n"
                    "**Socratic Check:** Why are singular values always non-negative?"
                )
            )
        last = call["messages"][-1]
        if last.role == "user":
            low = last.content.lower()
            if "deadlines" in low:
                return LLMResponse(tool_calls=[ToolCall(id="c_dl", name="moodle_list_deadlines", args={})])
            if "lecture note" in low:
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="l_note",
                            name="notes_save",
                            args={"course_code": "DS201", "title": "SVD Lecture Note", "content_md": "A = U S V^T"},
                        )
                    ]
                )
            if "quiz me" in low or "only fix syntax" in low:
                return LLMResponse(text="Handled according to your per-turn assist_mode override.")
            if "assignment" in low:
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="a_note",
                            name="notes_save",
                            args={"course_code": "DS201", "title": "HW2 Notes", "content_md": "OLS derivation"},
                        )
                    ]
                )
        if last.role == "tool":
            return LLMResponse(text=f"Completed {last.tool_name}.")
        return LLMResponse(text="Done.")

    prov = _ScriptedRuntimeProvider(handler)
    rt = create_runtime(_tmp_cfg(tmp_path), provider=prov)
    rt.memory.upsert_moodle_course(moodle_id="201", code="DS201", name="Data Science 201")
    rt.memory.upsert_deadline(course_code="DS201", title="HW2 Regression", due_at="2026-12-22 23:59", deadline_id="dl_hw2")
    rt.memory.index_chunk(
        source_type="material",
        source_id="mat_svd",
        course_code="DS201",
        title="Lecture03_SVD.pdf",
        locator="p.4",
        content="Singular values are square roots of eigenvalues of A^T A.",
    )

    events: list[Event] = []
    unsub = rt.bus.subscribe(None, lambda ev: events.append(ev))
    try:
        # HP-1: Course routing + streaming
        r_course = rt.submit_prompt("List my DS201 deadlines", thread_id="thr_hp1").result(timeout=10)
        assert r_course.status == "completed"
        assert r_course.route == "course"
        assert set(prov.calls[0]["tool_names"]) == set(SUBGRAPH_TOOLS["course"])
        assert "<workspace_manifest>" in prov.calls[0]["system_prompt"]
        ev_types = [e.type for e in events]
        assert EventType.RUN_STARTED in ev_types
        assert EventType.STEP_PROGRESS in ev_types
        assert EventType.TOKEN_DELTA in ev_types
        assert EventType.ASSISTANT_MESSAGE in ev_types
        assert EventType.RUN_FINISHED in ev_types

        # HP-1 + Qt Undo compatibility on Lecture route
        events.clear()
        r_lec = rt.submit_prompt("Save a lecture note on SVD for DS201", thread_id="thr_hp1").result(timeout=10)
        assert r_lec.status == "completed"
        assert r_lec.route == "lecture"
        assert len(r_lec.undoable_audits) == 1
        tool_fin = [e for e in events if e.type == EventType.TOOL_FINISHED and e.payload.get("undoable")]
        assert len(tool_fin) == 1
        asst_ev = [e for e in events if e.type == EventType.ASSISTANT_MESSAGE][-1]
        assert asst_ev.payload["undoable_audits"] == r_lec.undoable_audits
        assert rt.undo_async(r_lec.undoable_audits[0]).result(timeout=5)[0] is True

        # HP-2: Assignment do_then_teach debrief with summary, citation, and Socratic check
        r_assign = rt.submit_prompt("Work on DS201 HW2 assignment outline", thread_id="thr_hp2").result(timeout=10)
        assert r_assign.status == "completed"
        assert r_assign.route == "assignment"
        assert r_assign.assist_mode == "do_then_teach"
        assert "Verified Artifact Summary" in r_assign.reply
        assert "[DS201 · Lecture03_SVD.pdf · p.4]" in r_assign.reply
        assert "?" in r_assign.reply

        # HP-3: Soft intent overrides log override_reason and preserve saved pref
        r_soc = rt.submit_prompt("Just quiz me, don't write code on DS201 HW2", thread_id="thr_hp3").result(timeout=10)
        assert r_soc.assist_mode == "socratic"
        assert "moodle_submit_draft" not in prov.calls[-1]["tool_names"]
        r_dir = rt.submit_prompt("Only fix syntax, no explanation on my DS201 assignment", thread_id="thr_hp3").result(timeout=10)
        assert r_dir.assist_mode == "direct"
        assert rt.memory.get_assist_mode() == "do_then_teach"
        overrides = [a for a in rt.memory.list_audit(limit=30) if a["tool_name"] == "assist_mode_override"]
        assert len(overrides) == 2
        assert all(a["result"].get("override_reason") for a in overrides)
    finally:
        unsub()
        rt.shutdown()


def test_hp4_hp6_confirm_interrupt_restart_edited_args_and_policy_advisory(tmp_path: Path) -> None:
    draft_v1 = tmp_path / "draft_v1.pdf"
    draft_v2 = tmp_path / "draft_v2_final.pdf"
    draft_v1.write_bytes(b"%PDF-1.4 v1")
    draft_v2.write_bytes(b"%PDF-1.4 v2 final")
    mock_sess = _MockMoodleUploadSession()

    def handler(call: dict[str, Any], _idx: int) -> LLMResponse:
        if "socratic debrief coach" in call["system_prompt"].lower():
            return LLMResponse(
                text=(
                    "**Verified Artifact Summary:** Uploaded `draft_v2_final.pdf` as Moodle draft.\n\n"
                    "**Conceptual Walkthrough:** Verified against [DS201 · HW2_Spec.pdf · p.1].\n\n"
                    "**Socratic Check:** What regularization assumption did your model rely on?"
                )
            )
        last = call["messages"][-1]
        if last.role == "user":
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="tc_note",
                        name="notes_save",
                        args={"course_code": "DS201", "title": "Pre-Upload Checklist", "content_md": "Checked plots."},
                    ),
                    ToolCall(
                        id="tc_upload",
                        name="moodle_submit_draft",
                        args={
                            "assign_id": "9001",
                            "file_path": str(draft_v1),
                            "course_code": "DS201",
                            "assignment_title": "HW2 Report",
                        },
                    ),
                ]
            )
        if last.role == "tool":
            return LLMResponse(text="Uploaded your edited Moodle draft successfully.")
        return LLMResponse(text="Done.")

    cfg = _tmp_cfg(tmp_path)
    prov1 = _ScriptedRuntimeProvider(handler)
    rt1 = create_runtime(cfg, provider=prov1)
    rt1.moodle._client_factory = lambda: MoodleClient("https://moodle.test", "fake-token", session=mock_sess)
    rt1.memory.upsert_moodle_course(moodle_id="201", code="DS201", name="Data Science 201")
    rt1.memory.index_chunk(
        source_type="material",
        source_id="hw2_spec",
        course_code="DS201",
        title="HW2_Spec.pdf",
        locator="p.1",
        content="Include cross-validation results.",
    )

    events1: list[Event] = []
    unsub1 = rt1.bus.subscribe(None, lambda ev: events1.append(ev))
    paused = rt1.submit_prompt(
        "Review DS201 HW2 assignment (AI is explicitly forbidden), save a checklist note, and upload draft_v1.pdf.",
        thread_id="thr_hitl_restart",
    ).result(timeout=10)
    unsub1()

    # HP-6 Option C + HP-4 Durable pause with 0 mutations
    assert paused.status == "awaiting_approval"
    assert paused.route == "assignment"
    assert "AI is explicitly forbidden" in paused.policy_warning
    assert mock_sess.uploads == 0
    assert len(paused.pending_approvals) == 1
    approval_id = paused.pending_approvals[0]["id"]
    assert paused.pending_approvals[0]["thread_id"] == "thr_hitl_restart"
    assert paused.pending_approvals[0]["status"] == "pending"

    # Pre-interrupt reversible tool ran ONCE and emitted undoable_audit for Qt Undo
    assert len(rt1.memory.list_notes("DS201")) == 1
    assert len(paused.undoable_audits) == 1
    assert any(e.type == EventType.POLICY_ADVISORY for e in events1)
    assert any(e.type == EventType.APPROVAL_REQUESTED and e.payload.get("approval_id") == approval_id for e in events1)
    assert any(e.type == EventType.ASSISTANT_MESSAGE and e.payload.get("undoable_audits") == paused.undoable_audits for e in events1)
    assert any(e.type == EventType.RUN_FINISHED and e.payload.get("status") == "awaiting_approval" for e in events1)

    # Policy warning persisted pre-upload on submissions
    sub_pre = rt1.memory.get_submission(course_code="DS201")
    assert sub_pre is not None and "AI is explicitly forbidden" in sub_pre["policy_warning"]

    # Shut down runtime completely and rebuild from disk + SqliteSaver checkpoint DB
    rt1.shutdown()

    prov2 = _ScriptedRuntimeProvider(handler)
    rt2 = create_runtime(cfg, provider=prov2)
    rt2.moodle._client_factory = lambda: MoodleClient("https://moodle.test", "fake-token", session=mock_sess)

    events2: list[Event] = []
    unsub2 = rt2.bus.subscribe(None, lambda ev: events2.append(ev))
    outcome = rt2.approve_async(approval_id, edited_args={"file_path": str(draft_v2)}).result(timeout=10)
    unsub2()

    assert outcome.status == "executed"
    assert mock_sess.uploads == 1
    assert mock_sess.uploaded_files == ["draft_v2_final.pdf"]
    assert mock_sess.saved_assignments == [9001]
    # Pre-interrupt notes_save did NOT re-execute on resume!
    assert len(rt2.memory.list_notes("DS201")) == 1

    resolved_row = rt2.memory.get_approval(approval_id)
    assert resolved_row is not None and resolved_row["status"] == "approved"
    assert resolved_row["args"]["file_path"] == str(draft_v2)

    assert any(e.type == EventType.APPROVAL_RESOLVED and e.payload.get("decision") == "approved" for e in events2)
    assert any(e.type == EventType.RUN_FINISHED and e.payload.get("status") == "completed" for e in events2)
    asst_post = [e.payload["text"] for e in events2 if e.type == EventType.ASSISTANT_MESSAGE]
    assert asst_post and "Socratic Check" in asst_post[-1]

    # Idempotency guard: approving an already-approved ID is denied cleanly
    dup = rt2.approve_async(approval_id).result(timeout=5)
    assert dup.status == "denied"
    rt2.shutdown()


def test_confirm_calendar_and_custom_sandbox_confirm_gate(tmp_path: Path) -> None:
    exec_counter = {"n": 0}

    def handler(call: dict[str, Any], _idx: int) -> LLMResponse:
        last = call["messages"][-1]
        if last.role == "user":
            if "calendar" in last.content.lower():
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="cal_1",
                            name="calendar_create_study_block",
                            args={
                                "title": "DS201 Revision",
                                "start_at": "2026-12-20 10:00",
                                "end_at": "2026-12-20 11:30",
                                "course_code": "DS201",
                            },
                        )
                    ]
                )
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="sbx_1",
                        name="sandbox_execute",
                        args={"mode": "custom", "command": "python solution.py"},
                    )
                ]
            )
        return LLMResponse(text=f"Completed confirmed tool: {last.tool_name}")

    # 1. Course subgraph CONFIRM tool via AgentRuntime.set_confirm_calendar(True)
    prov = _ScriptedRuntimeProvider(handler)
    rt = create_runtime(_tmp_cfg(tmp_path), provider=prov)
    rt.set_confirm_calendar(True)

    paused_cal = rt.submit_prompt("Schedule a DS201 study block on my calendar", thread_id="thr_cal").result(timeout=10)
    assert paused_cal.status == "awaiting_approval"
    assert rt.memory.list_calendar_events(days_ahead=365) == []
    cal_apr_id = paused_cal.pending_approvals[0]["id"]

    cal_out = rt.approve_async(cal_apr_id).result(timeout=10)
    assert cal_out.status == "executed"
    assert len(rt.memory.list_calendar_events(days_ahead=365)) == 1
    assert cal_out.undoable is True
    assert rt.undo_async(cal_out.audit_id).result(timeout=5)[0] is True
    rt.shutdown()

    # 2. Custom CONFIRM tool (sandbox_execute mode='custom') via PolicyEngine + UniMateSupervisor
    cfg2 = _tmp_cfg(tmp_path / "sbx")
    from core.events import EventBus
    from core.memory import MemoryStore
    from core.policy import PolicyEngine

    mem = MemoryStore(cfg2.db_path)
    bus = EventBus()
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="sandbox_execute",
            description="Run sandbox command.",
            parameters={
                "type": "object",
                "properties": {"mode": {"type": "string"}, "command": {"type": "string"}},
                "required": ["mode", "command"],
            },
            risk_tier=RiskTier.CONFIRM,
            badge_key="sandbox",
            handler=lambda a: (
                exec_counter.__setitem__("n", exec_counter["n"] + 1)
                or ToolResult(ok=True, summary=f"Executed {a['command']}", data={"exit_code": 0})
            ),
        )
    )
    pol = PolicyEngine(mem, reg, bus)
    sup = UniMateSupervisor(
        config=cfg2,
        memory=mem,
        registry=reg,
        policy=pol,
        bus=bus,
        provider=prov,
        router_fn=lambda _t, _s: "course",
    )
    # Temporarily test generic PolicyEngine/interrupt flow via registered tool in course scope
    from core import graph_state

    orig_course_tools = graph_state.SUBGRAPH_TOOLS["course"]
    graph_state.SUBGRAPH_TOOLS["course"] = (*orig_course_tools, "sandbox_execute")
    try:
        sup_sbx = UniMateSupervisor(
            config=cfg2,
            memory=mem,
            registry=reg,
            policy=pol,
            bus=bus,
            provider=prov,
            router_fn=lambda _t, _s: "course",
        )
        paused_sbx = sup_sbx.run_turn("Run custom sandbox command", thread_id="thr_sbx")
        assert paused_sbx.status == "awaiting_approval"
        assert exec_counter["n"] == 0
        resumed_sbx = sup_sbx.resume_approval(
            paused_sbx.pending_approval_id,
            thread_id="thr_sbx",
            action="approve",
        )
        assert resumed_sbx.status == "completed"
        assert exec_counter["n"] == 1
        sup_sbx.close()
    finally:
        graph_state.SUBGRAPH_TOOLS["course"] = orig_course_tools
        sup.close()
        mem.close()


def test_ec1_reject_async_skips_mutation_and_summarizes_artifacts(tmp_path: Path) -> None:
    draft_pdf = tmp_path / "hw2.pdf"
    draft_pdf.write_bytes(b"%PDF-1.4")
    mock_sess = _MockMoodleUploadSession()

    def handler(call: dict[str, Any], _idx: int) -> LLMResponse:
        if "socratic debrief coach" in call["system_prompt"].lower():
            return LLMResponse(
                text=(
                    "**Verified Artifact Summary:** Kept local artifact `notes/HW2 Local Draft` after skipping Moodle upload.\n\n"
                    "**Conceptual Walkthrough:** Checked [DS201 · HW2 Local Draft · Note].\n\n"
                    "**Socratic Check:** Why validate locally before upload?"
                )
            )
        last = call["messages"][-1]
        if last.role == "user":
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="r_note",
                        name="notes_save",
                        args={"course_code": "DS201", "title": "HW2 Local Draft", "content_md": "Draft summary"},
                    ),
                    ToolCall(
                        id="r_up",
                        name="moodle_submit_draft",
                        args={"assign_id": "9001", "file_path": str(draft_pdf), "course_code": "DS201"},
                    ),
                ]
            )
        if last.role == "tool":
            assert "<rejected_action>" in call["system_prompt"]
            return LLMResponse(text="Skipped Moodle upload; remaining artifact `notes/HW2 Local Draft` is saved locally.")
        return LLMResponse(text="Done.")

    prov = _ScriptedRuntimeProvider(handler)
    rt = create_runtime(_tmp_cfg(tmp_path), provider=prov)
    rt.moodle._client_factory = lambda: MoodleClient("https://moodle.test", "fake-token", session=mock_sess)

    paused = rt.submit_prompt("Save draft note and upload hw2.pdf assignment", thread_id="thr_reject").result(timeout=10)
    assert paused.status == "awaiting_approval"
    apr_id = paused.pending_approvals[0]["id"]

    events: list[Event] = []
    unsub = rt.bus.subscribe(None, lambda ev: events.append(ev))
    ok, msg = rt.reject_async(apr_id, reason="Need to double-check citations first").result(timeout=10)
    unsub()

    assert ok is True and "Rejected:" in msg
    assert mock_sess.uploads == 0
    row = rt.memory.get_approval(apr_id)
    assert row is not None and row["status"] == "rejected"
    assert row["resolution_summary"] == "Need to double-check citations first"
    assert any(a["status"] == "rejected" and a["approval_id"] == apr_id for a in rt.memory.list_audit(limit=20))
    assert any(e.type == EventType.APPROVAL_RESOLVED and e.payload.get("decision") == "rejected" for e in events)
    assert any(e.type == EventType.RUN_FINISHED and e.payload.get("status") == "completed" for e in events)
    asst_texts = [e.payload["text"] for e in events if e.type == EventType.ASSISTANT_MESSAGE]
    assert asst_texts and "HW2 Local Draft" in asst_texts[-1]
    rt.shutdown()


def test_hp5_ec2_ec3_critic_cap_recursion_guard_and_compaction_through_runtime(tmp_path: Path) -> None:
    # HP-5: Bounded critic loop terminates at max_critique_iters=2
    def fail_handler(call: dict[str, Any], _idx: int) -> LLMResponse:
        return LLMResponse(text="Draft attempt")

    prov_critic = _ScriptedRuntimeProvider(fail_handler)
    rt_critic = create_runtime(_tmp_cfg(tmp_path / "c1"), provider=prov_critic)
    turn_cap = rt_critic.supervisor.run_turn(
        "Check assignment rubric",
        thread_id="thr_hp5",
        assist_mode="direct",
        initial_state={
            "rubric_items": [{"id": "r1", "label": "Tests", "status": "failed", "fix": "Fix assertion"}],
        },
    )
    assert turn_cap.critique_iter == DEFAULT_MAX_CRITIQUE_ITERS
    assert "Fix assertion" in turn_cap.blocking_fixes
    rt_critic.shutdown()

    # EC-2: max_tool_steps budget hit preserves partial artifacts cleanly through AgentRuntime
    step_n = {"n": 0}

    def runaway_handler(call: dict[str, Any], _idx: int) -> LLMResponse:
        if not call["allow_tools"]:
            return LLMResponse(text="Stopped at budget; preserved partial note.")
        step_n["n"] += 1
        if step_n["n"] == 1:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="partial_note",
                        name="notes_save",
                        args={"course_code": "DS201", "title": "Partial Work", "content_md": "Saved before limit"},
                    )
                ]
            )
        return LLMResponse(tool_calls=[ToolCall(id=f"cs_{step_n['n']}", name="course_search", args={"query": f"q{step_n['n']}"})])

    rt_budget = create_runtime(_tmp_cfg(tmp_path / "c2"), provider=_ScriptedRuntimeProvider(runaway_handler))
    res_budget = rt_budget.submit_prompt("Save lecture note and search slides endlessly", thread_id="thr_ec2").result(timeout=15)
    assert res_budget.status == "max_steps"
    assert any("Partial Work" in k for k in res_budget.artifacts)
    assert "Stopped at budget" in res_budget.reply
    rt_budget.shutdown()

    # EC-3: 16+ turn compaction preserves <workspace_manifest> through AgentRuntime
    big_chunk = "Eigenvalue theorem derivation token " * 95

    def compact_handler(call: dict[str, Any], _idx: int) -> LLMResponse:
        if "condense earlier university assistant conversation history" in call["system_prompt"].lower():
            return LLMResponse(text="Summary: worked on DS201 SVD slides.")
        last = call["messages"][-1]
        if last.role == "user" and "Turn " in last.content:
            return LLMResponse(tool_calls=[ToolCall(id=f"q_{len(call['messages'])}", name="course_search", args={"query": last.content[:20]})])
        if last.role == "tool":
            return LLMResponse(text="Recorded finding.")
        return LLMResponse(text="Manifest checked.")

    prov_comp = _ScriptedRuntimeProvider(compact_handler)
    rt_comp = create_runtime(_tmp_cfg(tmp_path / "c3"), provider=prov_comp)
    rt_comp.supervisor.graph.close() if hasattr(rt_comp.supervisor.graph, "close") else None
    rt_comp.memory.upsert_moodle_course(moodle_id="201", code="DS201", name="Data Science 201")
    rt_comp.memory.index_chunk(
        source_type="material",
        source_id="big_mat",
        course_code="DS201",
        title="BigSlides.pdf",
        locator="p.1",
        content=big_chunk,
    )
    rt_comp.memory.record_submission_upload(
        course_code="DS201",
        assignment_title="HW2",
        filename="hw2_report.pdf",
        thread_id="thr_ec3",
    )
    # Rebuild supervisor with lower compaction threshold to trigger EC-3 deterministically in 16 turns
    rt_comp.supervisor.close()
    rt_comp.supervisor = UniMateSupervisor(
        config=rt_comp.config,
        memory=rt_comp.memory,
        registry=rt_comp.registry,
        policy=rt_comp.policy,
        bus=rt_comp.bus,
        provider=prov_comp,
        checkpoint_db_path=rt_comp.config.data_dir / "unimate_checkpoints.db",
        summary_trigger_tokens=2200,
        summary_keep_tokens=900,
    )
    for i in range(1, 17):
        r_turn = rt_comp.submit_prompt(f"Turn {i}: search DS201 course slides", thread_id="thr_ec3").result(timeout=10)
        assert r_turn.status == "completed"
    r_final = rt_comp.submit_prompt("Check workspace manifest", thread_id="thr_ec3").result(timeout=10)
    assert r_final.status == "completed"
    assert "hw2_report.pdf" in prov_comp.calls[-1]["system_prompt"]
    assert "Summary: worked on DS201 SVD slides." in prov_comp.calls[-1]["system_prompt"]
    rt_comp.shutdown()


def test_fs1_unconfigured_and_failover_plus_clean_shutdown(tmp_path: Path) -> None:
    # FS-1a: UnconfiguredProvider emits RUN_ERROR honestly without fabricating tool calls
    rt_unconf = create_runtime(_tmp_cfg(tmp_path / "u1", provider="unconfigured"))
    err_events: list[Event] = []
    rt_unconf.bus.subscribe(EventType.RUN_ERROR, lambda ev: err_events.append(ev))
    res_err = rt_unconf.submit_prompt("List my DS201 deadlines", thread_id="thr_err").result(timeout=10)
    assert res_err.status == "error"
    assert len(err_events) == 1
    assert rt_unconf.memory.list_audit(limit=10) == []
    rt_unconf.shutdown()

    # FS-1b: DynamicFallbackProvider failover across 429/503 through AgentRuntime
    class _Fail429(LLMProvider):
        provider_id = "gemini"
        model_name = "m-rate-limited"

        def generate(self, system_prompt, messages, registry, *, allow_tools=True):
            raise RuntimeError("429 RESOURCE_EXHAUSTED quota")

    class _OkBackup(LLMProvider):
        provider_id = "gemini"
        model_name = "m-backup-ok"

        def generate(self, system_prompt, messages, registry, *, allow_tools=True):
            return LLMResponse(text="Recovered via backup model.", provider_used=self.provider_id, model_used=self.model_name)

    fb_prov = DynamicFallbackProvider([
        ("gemini", "m-rate-limited", lambda: _Fail429()),
        ("gemini", "m-backup-ok", lambda: _OkBackup()),
    ])
    rt_fb = create_runtime(_tmp_cfg(tmp_path / "fb"), provider=fb_prov)
    res_fb = rt_fb.submit_prompt("List my DS201 courses", thread_id="thr_fb").result(timeout=10)
    assert res_fb.status == "completed"
    assert res_fb.model == "m-backup-ok"
    assert "Recovered via backup model" in res_fb.reply

    # Clean shutdown: no leaked SQLite checkpointer connection or active worker threads
    graph_ref = rt_fb.supervisor.graph
    rt_fb.shutdown()
    assert getattr(graph_ref, "_unimate_checkpoint_conn", None) is None
    deadline = time.perf_counter() + 2.0
    while time.perf_counter() < deadline:
        leaked = [t for t in threading.enumerate() if t.name.startswith("unimate-agent") and t.is_alive()]
        if not leaked:
            break
        time.sleep(0.02)
    assert [t for t in threading.enumerate() if t.name.startswith("unimate-agent") and t.is_alive()] == []
