"""Standalone cross-ticket integration smoke test for SPEC-01 (Tickets 01..04).

Cleanly separated from pytest suites in tests/. Exercises LLM failover (T01),
3-subgraph routing + SqliteSaver + compaction (T02), Option C policy advisory +
soft override + critic retry + Socratic debrief (T03), and resumable CONFIRM
interrupt/Command(resume=...) + edited_args + clean shutdown (T04) together.

Usage:
  .venv/bin/python scripts/verify_spec01_integration_smoke.py
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import UniMateConfig  # noqa: E402
from core.events import Event, EventType  # noqa: E402
from core.graph import UniMateSupervisor  # noqa: E402
from core.llm import DynamicFallbackProvider, LLMMessage, LLMProvider, LLMResponse, ToolCall  # noqa: E402
from core.moodle import MoodleClient  # noqa: E402
from core.runtime import create_runtime  # noqa: E402
from core.tools import ToolRegistry  # noqa: E402


class _FailRateLimit(LLMProvider):
    provider_id = "gemini"
    model_name = "primary-429"

    def generate(self, system_prompt, messages, registry, *, allow_tools=True):
        raise RuntimeError("429 RESOURCE_EXHAUSTED quota")


class _SmokeProvider(LLMProvider):
    provider_id = "gemini"
    model_name = "backup-ok"

    def __init__(self, state_box: dict[str, Any]) -> None:
        self._box = state_box

    def generate(
        self,
        system_prompt: str,
        messages: list[LLMMessage],
        registry: ToolRegistry,
        *,
        allow_tools: bool = True,
    ) -> LLMResponse:
        if "socratic debrief coach" in system_prompt.lower():
            return LLMResponse(
                text=(
                    "**Verified Artifact Summary:** Uploaded `final.pdf`.\n\n"
                    "**Conceptual Walkthrough:** Verified [DS201 · Slides.pdf · p.3].\n\n"
                    "**Socratic Check:** Why check residual variance after fitting?"
                ),
                provider_used=self.provider_id,
                model_used=self.model_name,
            )
        last = messages[-1]
        if last.role == "user":
            low = last.content.lower()
            if "deadlines" in low:
                return LLMResponse(tool_calls=[ToolCall(id="s_dl", name="moodle_list_deadlines", args={})], provider_used=self.provider_id, model_used=self.model_name)
            if "lecture note" in low:
                return LLMResponse(tool_calls=[ToolCall(id="s_ln", name="notes_save", args={"course_code": "DS201", "title": "SVD", "content_md": "A=USV^T"})], provider_used=self.provider_id, model_used=self.model_name)
            if "just quiz me" in low:
                return LLMResponse(text="What does orthogonality of U and V buy us?", provider_used=self.provider_id, model_used=self.model_name)
            if "[rubric critic — retry" in low:
                self._box["fixed"] = True
                return LLMResponse(
                    tool_calls=[ToolCall(id="s_up", name="moodle_submit_draft", args={"assign_id": "9001", "file_path": str(self._box["v1"]), "course_code": "DS201"})],
                    provider_used=self.provider_id,
                    model_used=self.model_name,
                )
            if "assignment" in low:
                return LLMResponse(tool_calls=[ToolCall(id="s_an", name="notes_save", args={"course_code": "DS201", "title": "Checklist", "content_md": "Done"})], provider_used=self.provider_id, model_used=self.model_name)
        return LLMResponse(text="Smoke step complete.", provider_used=self.provider_id, model_used=self.model_name)


class _MockUpload:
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
            class _R:
                status_code = 200
                ok = True
                headers = {"Content-Type": "application/json"}
                def json(self):
                    return [{"itemid": 7001, "filename": fn}]
            return _R()
        class _R2:
            status_code = 200
            ok = True
            headers = {"Content-Type": "application/json"}
            def json(self):
                return []
        return _R2()


def main() -> int:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        v1 = tdir / "draft.pdf"
        v2 = tdir / "final.pdf"
        v1.write_bytes(b"%PDF-1.4 v1")
        v2.write_bytes(b"%PDF-1.4 v2")
        mock_sess = _MockUpload()
        box: dict[str, Any] = {"v1": v1, "fixed": False}

        def _prov() -> DynamicFallbackProvider:
            return DynamicFallbackProvider([
                ("gemini", "primary-429", lambda: _FailRateLimit()),
                ("gemini", "backup-ok", lambda: _SmokeProvider(box)),
            ])

        cfg = UniMateConfig(
            root_dir=ROOT,
            data_dir=tdir / "data",
            db_path=tdir / "data" / "unimate.db",
            provider="unconfigured",
            moodle_url="https://moodle.test",
            moodle_token="fake-token",
        )
        rt = create_runtime(cfg, provider=_prov())
        rt.memory.upsert_moodle_course(moodle_id="201", code="DS201", name="Data Science 201")
        rt.memory.index_chunk(source_type="material", source_id="m1", course_code="DS201", title="Slides.pdf", locator="p.3", content="Ridge regression.")

        r1 = rt.submit_prompt("List DS201 deadlines", thread_id="smoke_all").result(timeout=10)
        assert r1.status == "completed" and r1.route == "course" and r1.model == "backup-ok"

        r2 = rt.submit_prompt("Save a lecture note on SVD for DS201", thread_id="smoke_all").result(timeout=10)
        assert r2.status == "completed" and r2.route == "lecture" and len(r2.undoable_audits) == 1

        r3 = rt.submit_prompt("Just quiz me, don't write code on DS201 assignment", thread_id="smoke_all").result(timeout=10)
        assert r3.assist_mode == "socratic" and rt.memory.get_assist_mode() == "do_then_teach"

        rt.supervisor.close()
        rt.supervisor = UniMateSupervisor(
            config=cfg,
            memory=rt.memory,
            registry=rt.registry,
            policy=rt.policy,
            bus=rt.bus,
            provider=_prov(),
            checkpoint_db_path=cfg.data_dir / "unimate_checkpoints.db",
            critic_fn=lambda _s: (
                {"passed": True, "blocking_fixes": [], "rubric_items": [{"id": "r1", "label": "Draft", "status": "passed", "passed": True}]}
                if box["fixed"]
                else {"passed": False, "blocking_fixes": ["Submit draft"], "rubric_items": [{"id": "r1", "label": "Draft", "status": "failed"}]}
            ),
        )
        r4 = rt.submit_prompt("Review DS201 assignment (AI is explicitly forbidden) and finish draft", thread_id="smoke_all").result(timeout=10)
        assert r4.status == "awaiting_approval" and "AI is explicitly forbidden" in r4.policy_warning
        assert mock_sess.uploads == 0
        apr_id = r4.pending_approvals[0]["id"]
        rt.shutdown()

        rt2 = create_runtime(cfg, provider=_prov())
        rt2.supervisor.close()
        rt2.supervisor = UniMateSupervisor(
            config=cfg,
            memory=rt2.memory,
            registry=rt2.registry,
            policy=rt2.policy,
            bus=rt2.bus,
            provider=_prov(),
            checkpoint_db_path=cfg.data_dir / "unimate_checkpoints.db",
            critic_fn=lambda _s: (
                {"passed": True, "blocking_fixes": [], "rubric_items": [{"id": "r1", "label": "Draft", "status": "passed", "passed": True}]}
                if box["fixed"]
                else {"passed": False, "blocking_fixes": ["Submit draft"], "rubric_items": [{"id": "r1", "label": "Draft", "status": "failed"}]}
            ),
        )
        rt2.moodle._client_factory = lambda: MoodleClient("https://moodle.test", "fake-token", session=mock_sess)
        evts: list[Event] = []
        rt2.bus.subscribe(None, lambda ev: evts.append(ev))
        out = rt2.approve_async(apr_id, edited_args={"file_path": str(v2)}).result(timeout=10)
        assert out.status == "executed" and mock_sess.uploads == 1 and mock_sess.files == ["final.pdf"]
        assert any(e.type == EventType.RUN_FINISHED and e.payload.get("status") == "completed" for e in evts)
        rt2.shutdown()

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    print(f"[PASS] Cross-ticket SPEC-01 integration smoke (Tickets 01..04) passed in {elapsed_ms}ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
