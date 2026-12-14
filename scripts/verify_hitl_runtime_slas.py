"""Standalone contract & SLA verification script for SPEC-01 Ticket 04.

Cleanly separated from pytest suites in tests/. Feeds real prompts and
CONFIRM HITL pauses/resumes directly through `AgentRuntime`, `PolicyEngine`,
`UniMateSupervisor`, and `SqliteSaver`.

Usage:
  .venv/bin/python scripts/verify_hitl_runtime_slas.py
"""

from __future__ import annotations

import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import UniMateConfig  # noqa: E402
from core.events import Event, EventType  # noqa: E402
from core.llm import LLMMessage, LLMProvider, LLMResponse, ToolCall  # noqa: E402
from core.moodle import MoodleClient  # noqa: E402
from core.runtime import create_runtime  # noqa: E402
from core.tools import ToolRegistry  # noqa: E402


class _Ticket04SLAProvider(LLMProvider):
    provider_id = "sla-stub"
    model_name = "hitl-sla-v1"

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        system_prompt: str,
        messages: list[LLMMessage],
        registry: ToolRegistry,
        *,
        allow_tools: bool = True,
    ) -> LLMResponse:
        rec = {
            "system_prompt": system_prompt,
            "messages": list(messages),
            "tool_names": registry.names(),
            "allow_tools": allow_tools,
        }
        self.calls.append(rec)
        return self._handler(rec, len(self.calls))


class _FakeResp:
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
            return _FakeResp([{"itemid": 5500 + self.uploads, "filename": fn}])
        return _FakeResp([])


def _cfg(td: Path) -> UniMateConfig:
    return UniMateConfig(
        root_dir=ROOT,
        data_dir=td / "data",
        db_path=td / "data" / "unimate.db",
        provider="unconfigured",
        moodle_url="https://moodle.test",
        moodle_token="fake-token",
    )


def main() -> int:
    t0 = time.perf_counter()

    # SLA-1: Durable CONFIRM pause (0 mutations), restart across runtimes, approve with edited_args
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        v1 = tdir / "draft_v1.pdf"
        v2 = tdir / "draft_v2.pdf"
        v1.write_bytes(b"%PDF-1.4 v1")
        v2.write_bytes(b"%PDF-1.4 v2")
        mock_sess = _MockUploadSession()

        def _hitl_fn(call: dict[str, Any], _idx: int) -> LLMResponse:
            if "socratic debrief coach" in call["system_prompt"].lower():
                return LLMResponse(
                    text=(
                        "**Verified Artifact Summary:** Uploaded `draft_v2.pdf`.\n\n"
                        "**Conceptual Walkthrough:** Checked against [DS201 · HW2_Spec.pdf · p.1].\n\n"
                        "**Socratic Check:** Why validate before uploading?"
                    )
                )
            last = call["messages"][-1]
            if last.role == "user":
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="n1",
                            name="notes_save",
                            args={"course_code": "DS201", "title": "Upload Note", "content_md": "Checklist"},
                        ),
                        ToolCall(
                            id="u1",
                            name="moodle_submit_draft",
                            args={"assign_id": "9001", "file_path": str(v1), "course_code": "DS201"},
                        ),
                    ]
                )
            return LLMResponse(text="Moodle draft upload completed.")

        cfg = _cfg(tdir)
        rt1 = create_runtime(cfg, provider=_Ticket04SLAProvider(_hitl_fn))
        rt1.moodle._client_factory = lambda: MoodleClient("https://moodle.test", "fake-token", session=mock_sess)
        rt1.memory.upsert_moodle_course(moodle_id="201", code="DS201", name="Data Science 201")
        rt1.memory.index_chunk(
            source_type="material",
            source_id="hw2_spec",
            course_code="DS201",
            title="HW2_Spec.pdf",
            locator="p.1",
            content="Submit PDF report.",
        )

        ev1: list[Event] = []
        rt1.bus.subscribe(None, lambda ev: ev1.append(ev))
        paused = rt1.submit_prompt(
            "Review DS201 HW2 assignment (AI is explicitly forbidden), save note, and upload draft.",
            thread_id="sla_hitl_thr",
        ).result(timeout=10)
        assert paused.status == "awaiting_approval"
        assert mock_sess.uploads == 0
        assert len(paused.pending_approvals) == 1
        assert paused.pending_approvals[0]["thread_id"] == "sla_hitl_thr"
        assert len(paused.undoable_audits) == 1
        assert any(e.type == EventType.POLICY_ADVISORY for e in ev1)
        assert any(e.type == EventType.APPROVAL_REQUESTED for e in ev1)
        apr_id = paused.pending_approvals[0]["id"]
        rt1.shutdown()

        # Restart runtime cleanly and resume exact checkpointed thread with edited_args
        rt2 = create_runtime(cfg, provider=_Ticket04SLAProvider(_hitl_fn))
        rt2.moodle._client_factory = lambda: MoodleClient("https://moodle.test", "fake-token", session=mock_sess)
        outcome = rt2.approve_async(apr_id, edited_args={"file_path": str(v2)}).result(timeout=10)
        assert outcome.status == "executed"
        assert mock_sess.uploads == 1
        assert mock_sess.files == ["draft_v2.pdf"]
        assert len(rt2.memory.list_notes("DS201")) == 1  # pre-interrupt note did not duplicate
        rt2.shutdown()
    print("[PASS] SLA-1: Durable interrupt() pause (0 mutations), runtime restart, and Command(resume) with edited_args")

    # SLA-2: Rejection skips mutation, preserves artifacts, and summarizes cleanly
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        v1 = tdir / "reject_draft.pdf"
        v1.write_bytes(b"%PDF-1.4")
        mock_sess = _MockUploadSession()

        def _rej_fn(call: dict[str, Any], _idx: int) -> LLMResponse:
            if "socratic debrief coach" in call["system_prompt"].lower():
                return LLMResponse(text="Debrief [DS201 · Note · Note] — What should be verified next?")
            last = call["messages"][-1]
            if last.role == "user":
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="rn1",
                            name="notes_save",
                            args={"course_code": "DS201", "title": "Local Outline", "content_md": "Draft"},
                        ),
                        ToolCall(
                            id="ru1",
                            name="moodle_submit_draft",
                            args={"assign_id": "9001", "file_path": str(v1), "course_code": "DS201"},
                        ),
                    ]
                )
            return LLMResponse(text="Skipped upload; remaining artifact `notes/Local Outline` preserved.")

        rt = create_runtime(_cfg(tdir), provider=_Ticket04SLAProvider(_rej_fn))
        rt.moodle._client_factory = lambda: MoodleClient("https://moodle.test", "fake-token", session=mock_sess)
        res_p = rt.submit_prompt("Save note and upload assignment draft", thread_id="sla_rej_thr").result(timeout=10)
        assert res_p.status == "awaiting_approval"
        aid = res_p.pending_approvals[0]["id"]
        assert rt.undo_async(res_p.undoable_audits[0]).result(timeout=5)[0] is True
        ok, msg = rt.reject_async(aid, reason="Needs final review").result(timeout=10)
        assert ok is True and "Rejected:" in msg
        assert mock_sess.uploads == 0
        assert rt.memory.get_approval(aid)["status"] == "rejected"
        rt.shutdown()
    print("[PASS] SLA-2: reject_async skips mutation, supports pre-interrupt undo_async, and completes cleanly")

    # SLA-3: Clean AgentRuntime shutdown leaves zero leaked checkpoint connections or worker threads
    with tempfile.TemporaryDirectory() as td:
        rt = create_runtime(_cfg(Path(td)), provider=_Ticket04SLAProvider(lambda *_: LLMResponse(text="Ready.")))
        res_ok = rt.submit_prompt("List my courses", thread_id="sla_clean").result(timeout=10)
        assert res_ok.status == "completed"
        graph_ref = rt.supervisor.graph
        rt.shutdown()
        assert getattr(graph_ref, "_unimate_checkpoint_conn", None) is None
        deadline = time.perf_counter() + 2.0
        while time.perf_counter() < deadline:
            if not any(t.name.startswith("unimate-agent") and t.is_alive() for t in threading.enumerate()):
                break
            time.sleep(0.02)
        assert not any(t.name.startswith("unimate-agent") and t.is_alive() for t in threading.enumerate())
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    print(f"[PASS] SLA-3: AgentRuntime shutdown closed checkpointer & worker threads cleanly ({elapsed_ms}ms)")
    print("ALL SPEC-01 TICKET 04 SLAS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
