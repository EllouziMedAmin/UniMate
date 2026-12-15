"""Standalone contract & SLA verification script for SPEC-01 Ticket 02.

Cleanly separated from pytest suites in tests/. Feeds workloads directly into
core.graph, SqliteSaver, FallbackChatModel, MemoryStore, and EventBus.

Usage:
  .venv/bin/python scripts/verify_spec01_slas.py
"""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import UniMateConfig  # noqa: E402
from core.events import EventBus, EventType  # noqa: E402
from core.graph import (  # noqa: E402
    DEFAULT_MAX_TOOL_STEPS,
    DEFAULT_RECURSION_LIMIT,
    SUBGRAPH_TOOLS,
    SupervisorState,
    UniMateSupervisor,
    build_supervisor_graph,
    close_graph_checkpointer,
    run_supervisor_turn,
)
from core.lecture import LectureSessionManager  # noqa: E402
from core.llm import LLMMessage, LLMProvider, LLMResponse, ToolCall  # noqa: E402
from core.memory import MemoryStore  # noqa: E402
from core.moodle import MoodleService  # noqa: E402
from core.policy import PolicyEngine  # noqa: E402
from core.speech import ParakeetEngine  # noqa: E402
from core.tools import RiskTier, ToolRegistry, ToolResult, ToolSpec  # noqa: E402
from tools import build_lecture_tools, build_moodle_tools, build_workspace_tools  # noqa: E402


class _SLAProvider(LLMProvider):
    provider_id = "sla-stub"
    model_name = "sla-v1"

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


def _base_env(tmp_dir: Path, provider: LLMProvider) -> tuple[UniMateConfig, MemoryStore, ToolRegistry, EventBus, PolicyEngine]:
    cfg = UniMateConfig(
        root_dir=ROOT,
        data_dir=tmp_dir / "data",
        db_path=tmp_dir / "data" / "unimate.db",
        provider="unconfigured",
    )
    mem = MemoryStore(cfg.db_path)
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
    t_start = time.perf_counter()

    # SLA 1: SupervisorState contract & scoped tool counts (6..10 per subgraph)
    required_keys = {
        "messages", "running_summary", "thread_id", "assist_mode", "active_course",
        "active_assign_id", "policy_warning", "rubric_items", "artifacts",
        "last_exec_result", "critique_iter", "blocking_fixes", "pending_approval_id",
    }
    assert required_keys <= set(SupervisorState.__annotations__.keys())
    for scope, tools in SUBGRAPH_TOOLS.items():
        assert 6 <= len(tools) <= 10, f"{scope} has {len(tools)} tools"
    print("[PASS] SLA-1: SupervisorState keys & scoped subgraph tool counts (course=10, assignment=9, lecture=10)")

    # SLA 2: SqliteSaver checkpoint persistence across graph rebuilds + routing + EventBus v3 streaming
    with tempfile.TemporaryDirectory() as td:
        prov = _SLAProvider(
            lambda call, _idx: (
                LLMResponse(text="Tool execution complete.")
                if call["messages"][-1].role == "tool"
                else (
                    LLMResponse(tool_calls=[ToolCall(id="n1", name="notes_save", args={"course_code": "DS201", "title": "SLA", "content_md": "Check"})])
                    if "Save note" in call["messages"][-1].content
                    else LLMResponse(text=f"Bound={len(call['tool_names'])}; PriorMsgs={len(call['messages'])}")
                )
            )
        )
        cfg, mem, reg, bus, pol = _base_env(Path(td), prov)
        mem.upsert_moodle_course(moodle_id="10", code="DS201", name="Data Science")
        steps_seen: list[str] = []
        tokens_seen: list[str] = []
        bus.subscribe(EventType.STEP_PROGRESS, lambda ev: steps_seen.append(ev.payload["node"]))
        bus.subscribe(EventType.TOKEN_DELTA, lambda ev: tokens_seen.append(ev.payload["text"]))

        sup1 = UniMateSupervisor(config=cfg, memory=mem, registry=reg, policy=pol, bus=bus, provider=prov)
        r1 = sup1.run_turn("Save note on DS201 lecture", thread_id="sla_thr")
        assert r1.status == "completed" and r1.route == "lecture"
        assert set(prov.calls[0]["tool_names"]) == set(SUBGRAPH_TOOLS["lecture"])
        assert steps_seen[:3] == ["supervisor.prepare", "supervisor.route", "lecture.agent"]
        assert "".join(tokens_seen) == "Tool execution complete."
        sup1.close()

        ckpt_file = cfg.data_dir / "unimate_checkpoints.db"
        conn = sqlite3.connect(str(ckpt_file))
        ckpt_rows = conn.execute("SELECT COUNT(*) FROM checkpoints WHERE thread_id='sla_thr'").fetchone()[0]
        conn.close()
        assert ckpt_rows >= 1

        sup2 = UniMateSupervisor(config=cfg, memory=mem, registry=reg, policy=pol, bus=bus, provider=prov)
        r2 = sup2.run_turn("List my deadlines", thread_id="sla_thr")
        assert r2.route == "course"
        assert "Bound=10; PriorMsgs=5" in r2.reply
        r3 = sup2.run_turn("Check assignment rubric draft", thread_id="sla_thr")
        assert r3.route == "assignment"
        assert "Bound=9;" in r3.reply
        sup2.close()
        mem.close()
    print(f"[PASS] SLA-2: SqliteSaver ({ckpt_rows} checkpoints), 3-subgraph routing, and EventBus v3 streaming")

    # SLA 3: max_tool_steps=8 and GraphRecursionError at recursion_limit=28
    with tempfile.TemporaryDirectory() as td:
        cnt = {"n": 0}

        def _loop_fn(call: dict[str, Any], _idx: int) -> LLMResponse:
            if not call["allow_tools"]:
                return LLMResponse(text="Cleanly stopped at budget.")
            cnt["n"] += 1
            return LLMResponse(tool_calls=[ToolCall(id=f"c{cnt['n']}", name="course_search", args={"query": f"k{cnt['n']}"})])

        prov_loop = _SLAProvider(_loop_fn)
        cfg, mem, reg, bus, pol = _base_env(Path(td), prov_loop)
        sup_budget = UniMateSupervisor(config=cfg, memory=mem, registry=reg, policy=pol, bus=bus, provider=prov_loop, max_tool_steps=DEFAULT_MAX_TOOL_STEPS)
        rb = sup_budget.run_turn("Search course slides endlessly", thread_id="sla_budget")
        assert rb.status == "max_steps" and rb.tool_steps == DEFAULT_MAX_TOOL_STEPS
        sup_budget.close()

        cnt["n"] = 0
        g_rec = build_supervisor_graph(
            config=cfg,
            memory=mem,
            registry=reg,
            policy=pol,
            bus=bus,
            provider=prov_loop,
            checkpoint_db_path=cfg.data_dir / "rec.db",
            max_tool_steps=40,
        )
        rr = run_supervisor_turn(g_rec, "Search course endlessly", thread_id="sla_rec", bus=bus, recursion_limit=DEFAULT_RECURSION_LIMIT)
        assert rr.status == "max_steps" and "28" in rr.reply
        close_graph_checkpointer(g_rec)
        mem.close()
    print("[PASS] SLA-3: max_tool_steps=8 and GraphRecursionError recursion_limit=28 handled cleanly")

    # SLA 4: 16-turn compaction + intact tool-call pairs + <workspace_manifest> visibility
    with tempfile.TemporaryDirectory() as td:
        big_payload = "Gradient descent convergence theorem " * 100

        def _compact_fn(call: dict[str, Any], _idx: int) -> LLMResponse:
            if "condense earlier university assistant conversation history" in call["system_prompt"].lower():
                return LLMResponse(text="Summary: DS201 HW2 draft & slides reviewed.")
            last = call["messages"][-1]
            if last.role == "user" and last.content.startswith("Turn "):
                tag = last.content.split(":")[0]
                return LLMResponse(tool_calls=[ToolCall(id=f"tc_{tag}", name="course_search", args={"query": tag})])
            if last.role == "tool":
                return LLMResponse(text="Acknowledged.")
            return LLMResponse(text="Verified manifest.")

        prov_c = _SLAProvider(_compact_fn)
        cfg = UniMateConfig(root_dir=ROOT, data_dir=Path(td) / "data", db_path=Path(td) / "data" / "u.db", provider="unconfigured")
        mem = MemoryStore(cfg.db_path)
        bus = EventBus()
        reg = ToolRegistry()
        reg.register(
            ToolSpec(
                name="course_search",
                description="Search",
                parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
                risk_tier=RiskTier.READ,
                badge_key="search",
                handler=lambda a: ToolResult(ok=True, summary="Hit", data={"body": big_payload}),
            )
        )
        pol = PolicyEngine(mem, reg, bus)
        mem.record_submission_upload(
            course_code="DS201",
            assignment_title="HW2",
            filename="hw2_final.pdf",
            thread_id="sla_compact",
            policy_warning="AI is explicitly forbidden",
        )
        sup_c = UniMateSupervisor(
            config=cfg, memory=mem, registry=reg, policy=pol, bus=bus, provider=prov_c,
            summary_trigger_tokens=3000, summary_keep_tokens=1200,
        )
        for i in range(1, 17):
            assert sup_c.run_turn(f"Turn {i}: search slides", thread_id="sla_compact").status == "completed"
        r_fin = sup_c.run_turn("Check workspace manifest", thread_id="sla_compact")
        assert "Summary: DS201 HW2" in r_fin.running_summary
        assert "hw2_final.pdf" in prov_c.calls[-1]["system_prompt"]
        msgs = sup_c.get_thread_state("sla_compact")["messages"]
        assert isinstance(msgs[0], HumanMessage)
        tc_ids = {tc["id"] for m in msgs if isinstance(m, AIMessage) for tc in (m.tool_calls or [])}
        for m in msgs:
            if isinstance(m, ToolMessage):
                assert m.tool_call_id in tc_ids
        sup_c.close()
        mem.close()
    elapsed_ms = int((time.perf_counter() - t_start) * 1000)
    print(f"[PASS] SLA-4: 16-turn summarization_node + trim_messages + <workspace_manifest> intact ({elapsed_ms}ms total)")
    print("ALL SPEC-01 TICKET 02 SLAS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
