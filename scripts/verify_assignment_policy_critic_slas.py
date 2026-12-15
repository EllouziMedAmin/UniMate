"""Standalone contract & SLA verification script for SPEC-01 Ticket 03.

Cleanly separated from pytest suites in tests/. Feeds real prompts and stubbed
assignment states directly into core.graph, core.assignment_nodes, MemoryStore,
PolicyEngine, and EventBus.

Usage:
  .venv/bin/python scripts/verify_assignment_policy_critic_slas.py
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

from core.assignment_nodes import SOCRATIC_WITHHELD_ASSIGNMENT_TOOLS  # noqa: E402
from core.config import UniMateConfig  # noqa: E402
from core.events import EventBus, EventType  # noqa: E402
from core.graph import (  # noqa: E402
    DEFAULT_MAX_CRITIQUE_ITERS,
    SUBGRAPH_TOOLS,
    UniMateSupervisor,
)
from core.lecture import LectureSessionManager  # noqa: E402
from core.llm import LLMMessage, LLMProvider, LLMResponse, ToolCall  # noqa: E402
from core.memory import MemoryStore  # noqa: E402
from core.moodle import MoodleService  # noqa: E402
from core.policy import PolicyEngine  # noqa: E402
from core.speech import ParakeetEngine  # noqa: E402
from core.tools import ToolRegistry  # noqa: E402
from tools import build_lecture_tools, build_moodle_tools, build_workspace_tools  # noqa: E402


class _Ticket03SLAProvider(LLMProvider):
    provider_id = "sla-stub"
    model_name = "assign-sla-v1"

    def __init__(self, fn) -> None:
        self._fn = fn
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
        return self._fn(rec, len(self.calls))


def _env(tmp_dir: Path, provider: LLMProvider) -> tuple[UniMateConfig, MemoryStore, ToolRegistry, EventBus, PolicyEngine]:
    cfg = UniMateConfig(
        root_dir=ROOT,
        data_dir=tmp_dir / "data",
        db_path=tmp_dir / "data" / "unimate.db",
        provider="unconfigured",
    )
    mem = MemoryStore(cfg.db_path)
    mem.upsert_moodle_course(moodle_id="201", code="DS201", name="Data Science 201")
    bus = EventBus()
    moodle = MoodleService(config=cfg, memory=mem)
    speech = ParakeetEngine(cfg.root_dir)
    lec = LectureSessionManager(memory=mem, bus=bus, speech=speech, notes_dir=cfg.data_dir / "notes")
    reg = ToolRegistry()
    reg.register_many(build_moodle_tools(mem, moodle))
    reg.register_many(build_workspace_tools(mem))
    reg.register_many(build_lecture_tools(mem, lec, flashcards_dir=cfg.data_dir / "flashcards"))
    pol = PolicyEngine(mem, reg, bus)
    return cfg, mem, reg, bus, pol


def main() -> int:
    t0 = time.perf_counter()

    # SLA-1: Option C Policy Scanner
    with tempfile.TemporaryDirectory() as td:
        def _policy_fn(call: dict[str, Any], _idx: int) -> LLMResponse:
            if "socratic debrief coach" in call["system_prompt"].lower():
                return LLMResponse(text="Summary [DS201 · HW2 Brief · p.1] — Why regularize?")
            if call["messages"][-1].role == "user":
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="pol_note",
                            name="notes_save",
                            args={"course_code": "DS201", "title": "HW2 Plan", "content_md": "Draft"},
                        )
                    ]
                )
            return LLMResponse(text="Plan saved despite Option C warning.")

        prov = _Ticket03SLAProvider(_policy_fn)
        cfg, mem, reg, bus, pol = _env(Path(td), prov)
        advisories: list[dict[str, Any]] = []
        bus.subscribe(EventType.POLICY_ADVISORY, lambda ev: advisories.append(ev.payload))

        sup = UniMateSupervisor(config=cfg, memory=mem, registry=reg, policy=pol, bus=bus, provider=prov)
        r_pol = sup.run_turn(
            "Check DS201 HW2 assignment brief (AI is explicitly forbidden) and save a plan note.",
            thread_id="sla_opt_c",
        )
        assert r_pol.status == "completed" and r_pol.route == "assignment"
        assert "AI is explicitly forbidden" in r_pol.policy_warning
        assert len(advisories) == 1
        assert set(prov.calls[0]["tool_names"]) == set(SUBGRAPH_TOOLS["assignment"])
        sub = mem.get_submission(course_code="DS201")
        assert sub is not None and sub["status"] == "draft_ready"
        assert "AI is explicitly forbidden" in sub["policy_warning"]
        assert any(a["tool_name"] == "policy_scanner" and a["status"] == "advisory" for a in mem.list_audit(limit=10))
        sup.close()
        mem.close()
    print("[PASS] SLA-1: policy_scanner (Option C) emits POLICY_ADVISORY, persists submissions pre-upload, and continues execution")

    # SLA-2: Bounded Rubric Critic Loop (max_critique_iters=2)
    with tempfile.TemporaryDirectory() as td:
        critic_state = {"calls": 0}

        def _resolving_critic(_st) -> dict[str, Any]:
            critic_state["calls"] += 1
            if critic_state["calls"] == 1:
                return {"passed": False, "blocking_fixes": ["Add confusion matrix"], "rubric_items": [{"id": "r1", "label": "Confusion Matrix", "status": "failed"}]}
            return {"passed": True, "blocking_fixes": [], "rubric_items": [{"id": "r1", "label": "Confusion Matrix", "status": "passed", "passed": True}]}

        prov_ok = _Ticket03SLAProvider(lambda _c, _i: LLMResponse(text="Draft updated."))
        cfg, mem, reg, bus, pol = _env(Path(td), prov_ok)
        sup_ok = UniMateSupervisor(config=cfg, memory=mem, registry=reg, policy=pol, bus=bus, provider=prov_ok, critic_fn=_resolving_critic)
        r_retry = sup_ok.run_turn("Draft DS201 assignment solution", thread_id="sla_critic_ok", assist_mode="direct")
        assert r_retry.critique_iter == 1 and r_retry.blocking_fixes == [] and critic_state["calls"] == 2
        sup_ok.close()

        exec_count = {"n": 0}
        prov_fail = _Ticket03SLAProvider(lambda _c, _i: (exec_count.__setitem__("n", exec_count["n"] + 1) or LLMResponse(text="Unresolved")))
        sup_cap = UniMateSupervisor(
            config=cfg, memory=mem, registry=reg, policy=pol, bus=bus, provider=prov_fail,
            max_critique_iters=DEFAULT_MAX_CRITIQUE_ITERS,
        )
        r_cap = sup_cap.run_turn(
            "Verify assignment rubric",
            thread_id="sla_critic_cap",
            assist_mode="direct",
            initial_state={
                "rubric_items": [{"id": "r_unit", "label": "Tests", "status": "failed", "fix": "Fix assertion"}],
                "last_exec_result": {"tool": "sandbox_execute", "ok": False, "exit_code": 1},
            },
        )
        assert r_cap.status == "completed" and r_cap.critique_iter == 2 and exec_count["n"] == 3
        assert any("Fix assertion" in f for f in r_cap.blocking_fixes)
        sup_cap.close()
        mem.close()
    print("[PASS] SLA-2: rubric_critic retries with blocking_fixes and terminates deterministically at critique_iter == 2")

    # SLA-3: Hybrid Assist Mode + Soft Intent Override
    with tempfile.TemporaryDirectory() as td:
        prov_mode = _Ticket03SLAProvider(lambda c, _i: LLMResponse(text=f"ModeReply tools={len(c['tool_names'])}"))
        cfg, mem, reg, bus, pol = _env(Path(td), prov_mode)
        assert mem.get_pref("assist_mode") == "do_then_teach"
        sup_m = UniMateSupervisor(config=cfg, memory=mem, registry=reg, policy=pol, bus=bus, provider=prov_mode)

        r_soc = sup_m.run_turn("Just quiz me, don't write code on DS201 HW2", thread_id="sla_mode")
        assert r_soc.assist_mode == "socratic" and r_soc.override_reason
        assert not (set(prov_mode.calls[-1]["tool_names"]) & SOCRATIC_WITHHELD_ASSIGNMENT_TOOLS)
        assert mem.get_pref("assist_mode") == "do_then_teach"

        r_back = sup_m.run_turn("Draft DS201 HW2 assignment", thread_id="sla_mode")
        assert r_back.assist_mode == "do_then_teach" and r_back.override_reason == ""

        steps_dir: list[str] = []
        unsub = bus.subscribe(EventType.STEP_PROGRESS, lambda ev: steps_dir.append(ev.payload["node"]))
        r_dir = sup_m.run_turn(
            "Only fix syntax, no explanation on my DS201 assignment",
            thread_id="sla_mode",
            initial_state={"artifacts": {"hw2.py": {"status": "verified"}}},
        )
        unsub()
        assert r_dir.assist_mode == "direct" and "assignment.socratic_debrief" not in steps_dir
        assert mem.get_pref("assist_mode") == "do_then_teach"
        assert len([a for a in mem.list_audit(limit=20) if a["tool_name"] == "assist_mode_override"]) == 2
        sup_m.close()
        mem.close()
    print("[PASS] SLA-3: assist_mode preference, socratic tool withholding, direct skip, and logged soft overrides")

    # SLA-4: Socratic Debrief in do_then_teach
    with tempfile.TemporaryDirectory() as td:
        def _debrief_fn(call: dict[str, Any], _i: int) -> LLMResponse:
            if "socratic debrief coach" in call["system_prompt"].lower():
                return LLMResponse(text="Reviewed.")
            if call["messages"][-1].role == "user":
                return LLMResponse(tool_calls=[ToolCall(id="cs1", name="course_search", args={"query": "Ridge", "course_code": "DS201"})])
            return LLMResponse(text="Completed DS201 research.")

        prov_d = _Ticket03SLAProvider(_debrief_fn)
        cfg, mem, reg, bus, pol = _env(Path(td), prov_d)
        mem.index_chunk(source_type="material", source_id="m_ridge", course_code="DS201", title="Week4_Ridge.pdf", locator="p.8", content="Ridge regression adds L2 penalty.")
        steps_d: list[str] = []
        bus.subscribe(EventType.STEP_PROGRESS, lambda ev: steps_d.append(ev.payload["node"]))
        sup_d = UniMateSupervisor(config=cfg, memory=mem, registry=reg, policy=pol, bus=bus, provider=prov_d)
        r_deb = sup_d.run_turn("Research Ridge regression for DS201 HW2", thread_id="sla_debrief")
        assert "assignment.socratic_debrief" in steps_d
        assert "Verified Artifact Summary" in r_deb.reply
        assert "[DS201 · Week4_Ridge.pdf · p.8]" in r_deb.reply
        assert "?" in r_deb.reply
        sup_d.close()
        mem.close()
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    print(f"[PASS] SLA-4: socratic_debrief emits artifact summary, [Course · File · Locator] citations, and check questions ({elapsed_ms}ms)")
    print("ALL SPEC-01 TICKET 03 SLAS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
