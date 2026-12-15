"""Unit & integration tests for Ticket 02: LangGraph Supervisor, Subgraphs, SqliteSaver, Streaming & Compaction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from core.config import UniMateConfig
from core.events import EventBus, EventType
from core.graph import (
    DEFAULT_MAX_TOOL_STEPS,
    DEFAULT_RECURSION_LIMIT,
    SUBGRAPH_TOOLS,
    SupervisorState,
    UniMateSupervisor,
    build_supervisor_graph,
    build_workspace_manifest,
    close_graph_checkpointer,
    run_supervisor_turn,
    summarization_node,
)
from core.graph_state import _merge_dict
from core.lecture import LectureSessionManager
from core.llm import LLMMessage, LLMProvider, LLMResponse, ToolCall
from core.llm_adapter import FallbackChatModel
from core.memory import MemoryStore
from core.moodle import MoodleService
from core.policy import PolicyEngine
from core.speech import ParakeetEngine
from core.tools import RiskTier, ToolRegistry, ToolResult, ToolSpec
from tools import build_lecture_tools, build_moodle_tools, build_workspace_tools


class _ScriptedGraphProvider(LLMProvider):
    provider_id = "stub"
    model_name = "stub-graph-v1"

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []
        self.router_calls: list[dict[str, Any]] = []

    @staticmethod
    def _simulate_router(messages: list[LLMMessage]) -> LLMResponse:
        txt = (messages[-1].content if messages else "").lower()
        route = "course"
        if "assignment" in txt or "rubric" in txt or "hw2" in txt:
            route = "assignment"
        elif "lecture" in txt or "flashcard" in txt or "save note" in txt or "save a note" in txt:
            route = "lecture"
        return LLMResponse(text=json.dumps({"route": route, "assist_mode_override": "", "override_reason": ""}))

    def generate(
        self,
        system_prompt: str,
        messages: list[LLMMessage],
        registry: ToolRegistry,
        *,
        allow_tools: bool = True,
    ) -> LLMResponse:
        call_info = {
            "system_prompt": system_prompt,
            "messages": list(messages),
            "tool_names": registry.names(),
            "allow_tools": allow_tools,
        }
        sys_low = system_prompt.lower()
        if "supervisor router" in sys_low:
            self.router_calls.append(call_info)
            return self._simulate_router(messages)
        if "academic integrity policy scanner" in sys_low:
            return LLMResponse(text='{"ai_restricted": false, "snippet": ""}')
        self.calls.append(call_info)
        return self._handler(call_info, len(self.calls))


def _make_env(
    tmp_path: Path,
    provider: LLMProvider,
    *,
    with_all_tools: bool = True,
) -> tuple[UniMateConfig, MemoryStore, ToolRegistry, EventBus, PolicyEngine]:
    cfg = UniMateConfig(
        root_dir=tmp_path,
        data_dir=tmp_path / "data",
        db_path=tmp_path / "data" / "unimate.db",
        provider="unconfigured",
    )
    mem = MemoryStore(cfg.db_path)
    reg = ToolRegistry()
    if with_all_tools:
        moodle = MoodleService(config=cfg, memory=mem)
        speech = ParakeetEngine(cfg.root_dir)
        lec = LectureSessionManager(memory=mem, bus=EventBus(), speech=speech, notes_dir=cfg.data_dir / "notes")
        reg.register_many(build_moodle_tools(mem, moodle))
        reg.register_many(build_workspace_tools(mem))
        reg.register_many(build_lecture_tools(mem, lec, flashcards_dir=cfg.data_dir / "flashcards"))
    else:
        reg.register(
            ToolSpec(
                name="course_search",
                description="Search notes and slides.",
                parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
                risk_tier=RiskTier.READ,
                badge_key="search",
                handler=lambda a: ToolResult(ok=True, summary=f"Searched {a['query']}", data={"hits": [{"q": a["query"]}]}),
            )
        )
        reg.register(
            ToolSpec(
                name="notes_save",
                description="Save a study note.",
                parameters={
                    "type": "object",
                    "properties": {
                        "course_code": {"type": "string"},
                        "title": {"type": "string"},
                        "content_md": {"type": "string"},
                    },
                    "required": ["title", "content_md"],
                },
                risk_tier=RiskTier.REVERSIBLE,
                badge_key="notes",
                handler=lambda a: ToolResult(
                    ok=True,
                    summary=f"Saved note {a['title']}",
                    data={"note_id": "note_test_1", "local_path": f"notes/{a['title']}.md"},
                ),
            )
        )
    bus = EventBus()
    pol = PolicyEngine(mem, reg, bus)
    return cfg, mem, reg, bus, pol


def test_supervisor_state_reexports_and_subgraph_tool_counts(tmp_path: Path) -> None:
    expected_keys = {
        "messages",
        "running_summary",
        "thread_id",
        "assist_mode",
        "active_course",
        "active_assign_id",
        "policy_warning",
        "rubric_items",
        "artifacts",
        "last_exec_result",
        "critique_iter",
        "blocking_fixes",
        "pending_approval_id",
    }
    assert expected_keys <= set(SupervisorState.__annotations__.keys())

    for scope, tools in SUBGRAPH_TOOLS.items():
        assert len(tools) >= 10, f"{scope} expected >=10 tools, got {len(tools)}"

    merged = _merge_dict({"a.py": {"status": "draft"}}, {"a.py": {"sha256": "abc"}, "b.py": {"status": "ok"}})
    assert merged["a.py"] == {"status": "draft", "sha256": "abc"}
    assert merged["b.py"] == {"status": "ok"}

    # Verify all 25 registered tools appear in at least one subgraph
    _, mem, reg, _, _ = _make_env(tmp_path, _ScriptedGraphProvider(lambda *_: LLMResponse(text="ok")), with_all_tools=True)
    covered = set().union(*SUBGRAPH_TOOLS.values())
    assert set(reg.names()) <= covered
    mem.close()


def test_sqlite_saver_persistence_across_turns_and_rebuilds(tmp_path: Path) -> None:
    def handler(call: dict[str, Any], idx: int) -> LLMResponse:
        last = call["messages"][-1]
        if last.role == "user" and "Save a note" in last.content:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c_note",
                        name="notes_save",
                        args={"course_code": "DS201", "title": "Eigenvalues", "content_md": "Ax = lambda x"},
                    )
                ]
            )
        if last.role == "tool":
            return LLMResponse(text="Saved your DS201 Eigenvalues note.")
        return LLMResponse(text=f"Turn saw {len(call['messages'])} prior messages.")

    prov = _ScriptedGraphProvider(handler)
    cfg, mem, reg, bus, pol = _make_env(tmp_path, prov, with_all_tools=False)
    mem.upsert_moodle_course(moodle_id="101", code="DS201", name="Data Science 201")
    ckpt_path = cfg.data_dir / "unimate_checkpoints.db"

    sup1 = UniMateSupervisor(config=cfg, memory=mem, registry=reg, policy=pol, bus=bus, provider=prov)
    r1 = sup1.run_turn("Save a note on Eigenvalues for DS201 lecture", thread_id="thr_persist")
    assert r1.status == "completed"
    assert r1.active_course == "DS201"
    assert "notes/Eigenvalues.md" in r1.artifacts
    assert ckpt_path.exists()
    sup1.close()

    # Rebuild graph from scratch against the SAME SQLite checkpoint DB
    sup2 = UniMateSupervisor(config=cfg, memory=mem, registry=reg, policy=pol, bus=bus, provider=prov)
    r2 = sup2.run_turn("What did we just save?", thread_id="thr_persist")
    assert r2.status == "completed"
    assert r2.active_course == "DS201"
    assert "notes/Eigenvalues.md" in r2.artifacts
    # Turn 2 sees Turn 1's 4 messages + Turn 2's prompt restored from SqliteSaver
    assert "Turn saw 5 prior messages." in r2.reply

    # Separate thread_id starts clean with zero cross-thread state leakage
    r_other = sup2.run_turn("Hello on a fresh thread", thread_id="thr_isolated")
    assert r_other.active_course == ""
    assert r_other.artifacts == {}
    assert "Turn saw 1 prior messages." in r_other.reply

    sup2.close()
    mem.close()


def test_supervisor_routing_and_scoped_tool_binding(tmp_path: Path) -> None:
    def handler(call: dict[str, Any], _idx: int) -> LLMResponse:
        last = call["messages"][-1]
        if last.role == "user" and "out-of-scope" in last.content:
            return LLMResponse(tool_calls=[ToolCall(id="bad_1", name="lecture_start", args={})])
        if last.role == "tool":
            return LLMResponse(text=f"Handled tool result: {last.content}")
        return LLMResponse(text=f"Bound {len(call['tool_names'])} tools")

    prov = _ScriptedGraphProvider(handler)
    cfg, mem, reg, bus, pol = _make_env(tmp_path, prov, with_all_tools=True)
    sup = UniMateSupervisor(config=cfg, memory=mem, registry=reg, policy=pol, bus=bus, provider=prov)

    r_course = sup.run_turn("List my deadlines and check free calendar slots", thread_id="t_course")
    assert r_course.route == "course"
    assert set(prov.calls[-1]["tool_names"]) == (set(SUBGRAPH_TOOLS["course"]) & set(reg.names()))

    r_assign = sup.run_turn("Read the assignment rubric PDF and draft submission", thread_id="t_assign")
    assert r_assign.route == "assignment"
    assert set(prov.calls[-1]["tool_names"]) == (set(SUBGRAPH_TOOLS["assignment"]) & set(reg.names()))

    r_lec = sup.run_turn("Stop lecture recording and save flashcards", thread_id="t_lec")
    assert r_lec.route == "lecture"
    assert set(prov.calls[-1]["tool_names"]) == (set(SUBGRAPH_TOOLS["lecture"]) & set(reg.names()))

    r_note = sup.run_turn("Save note on SVD for DS201", thread_id="t_note_route")
    assert r_note.route == "lecture"
    assert "notes_save" in prov.calls[-1]["tool_names"]
    assert len(prov.router_calls) >= 4

    # Dynamically registered MCP tools are automatically exposed to LangGraph subgraphs
    reg.register(
        ToolSpec(
            name="mcp_github_search",
            description="[MCP:github] Search GitHub repositories.",
            parameters={"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
            risk_tier=RiskTier.READ,
            badge_key="search",
            handler=lambda a: ToolResult(ok=True, summary=f"MCP {a['q']}"),
        )
    )
    sup.run_turn("Check course deadlines", thread_id="t_mcp_check")
    assert "mcp_github_search" in prov.calls[-1]["tool_names"]

    # Guard against out-of-scope hallucinated tool calls inside a subgraph
    r_guard = sup.run_turn("Check course calendar out-of-scope test", thread_id="t_guard")
    assert r_guard.route == "course"
    assert "outside the 'course' subgraph scope" in r_guard.reply

    sup.close()
    mem.close()


def test_stream_events_v3_emits_step_progress_and_token_delta(tmp_path: Path) -> None:
    def handler(call: dict[str, Any], _idx: int) -> LLMResponse:
        if call["messages"][-1].role == "tool":
            return LLMResponse(text="Found gradient descent slides.", provider_used="stub", model_used="stub-v1")
        return LLMResponse(
            tool_calls=[ToolCall(id="cs_1", name="course_search", args={"query": "gradient descent"})],
            provider_used="stub",
            model_used="stub-v1",
        )

    prov = _ScriptedGraphProvider(handler)
    cfg, mem, reg, bus, pol = _make_env(tmp_path, prov, with_all_tools=False)
    progress_events: list[dict[str, Any]] = []
    token_events: list[str] = []
    bus.subscribe(EventType.STEP_PROGRESS, lambda ev: progress_events.append(ev.payload))
    bus.subscribe(EventType.TOKEN_DELTA, lambda ev: token_events.append(ev.payload["text"]))

    graph = build_supervisor_graph(config=cfg, memory=mem, registry=reg, policy=pol, bus=bus, provider=prov)
    res = run_supervisor_turn(graph, "Search my course slides for gradient descent", thread_id="t_stream", bus=bus)

    assert res.status == "completed"
    assert res.reply == "Found gradient descent slides."
    assert "".join(token_events) == "Found gradient descent slides."
    nodes_seen = [p["node"] for p in progress_events]
    assert nodes_seen == [
        "supervisor.prepare",
        "supervisor.route",
        "course.agent",
        "course.tools",
        "course.agent",
    ]

    # Direct graph streaming also drives EventBus events
    progress_events.clear()
    token_events.clear()
    if hasattr(graph, "stream_events"):
        for _ in graph.stream_events(
            {"messages": [HumanMessage(content="Explain gradient descent")], "thread_id": "t_stream_2"},
            config={"configurable": {"thread_id": "t_stream_2"}, "recursion_limit": DEFAULT_RECURSION_LIMIT},
            version="v3",
        ):
            pass
    else:
        for _ in graph.stream(
            {"messages": [HumanMessage(content="Explain gradient descent")], "thread_id": "t_stream_2"},
            config={"configurable": {"thread_id": "t_stream_2"}, "recursion_limit": DEFAULT_RECURSION_LIMIT},
            stream_mode=["values", "custom"],
            subgraphs=True,
        ):
            pass
    assert len(progress_events) >= 3
    assert any("Found gradient descent" in t or t for t in token_events)

    # Unconfigured provider emits RUN_ERROR and returns status="error"
    err_events: list[dict[str, Any]] = []
    bus.subscribe(EventType.RUN_ERROR, lambda ev: err_events.append(ev.payload))
    bad_graph = build_supervisor_graph(
        config=cfg,
        memory=mem,
        registry=reg,
        policy=pol,
        bus=bus,
        checkpoint_db_path=tmp_path / "data" / "err_ckpt.db",
    )
    err_res = run_supervisor_turn(bad_graph, "Hello", thread_id="t_err", bus=bus)
    assert err_res.status == "error"
    assert len(err_events) == 1

    close_graph_checkpointer(bad_graph)
    close_graph_checkpointer(graph)
    mem.close()


def test_recursion_limit_and_max_tool_steps_guards(tmp_path: Path) -> None:
    counter = {"n": 0}

    def runaway_handler(call: dict[str, Any], _idx: int) -> LLMResponse:
        if not call["allow_tools"]:
            return LLMResponse(text="Budget reached; returning partial findings.")
        counter["n"] += 1
        return LLMResponse(
            tool_calls=[ToolCall(id=f"run_{counter['n']}", name="course_search", args={"query": f"q{counter['n']}"})]
        )

    prov = _ScriptedGraphProvider(runaway_handler)
    cfg, mem, reg, bus, pol = _make_env(tmp_path, prov, with_all_tools=False)

    # 1. max_tool_steps=8 stops loop cleanly without leaving dangling tool_calls
    sup = UniMateSupervisor(config=cfg, memory=mem, registry=reg, policy=pol, bus=bus, provider=prov, max_tool_steps=DEFAULT_MAX_TOOL_STEPS)
    res_budget = sup.run_turn("Search everything in course", thread_id="t_budget")
    assert res_budget.status == "max_steps"
    assert res_budget.tool_steps == DEFAULT_MAX_TOOL_STEPS
    assert "Budget reached" in res_budget.reply
    saved_msgs = sup.get_thread_state("t_budget")["messages"]
    assert isinstance(saved_msgs[-1], AIMessage) and not saved_msgs[-1].tool_calls
    sup.close()

    # 2. GraphRecursionError at recursion_limit=28 returns status="max_steps" cleanly & preserves partial artifacts
    def artifact_then_loop_handler(call: dict[str, Any], _idx: int) -> LLMResponse:
        counter["n"] += 1
        if counter["n"] == 1:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="art_1",
                        name="notes_save",
                        args={"course_code": "DS201", "title": "Draft", "content_md": "Saved before loop"},
                    )
                ]
            )
        return LLMResponse(
            tool_calls=[ToolCall(id=f"loop_{counter['n']}", name="course_search", args={"query": f"k{counter['n']}"})]
        )

    counter["n"] = 0
    prov2 = _ScriptedGraphProvider(artifact_then_loop_handler)
    graph2 = build_supervisor_graph(
        config=cfg,
        memory=mem,
        registry=reg,
        policy=pol,
        bus=bus,
        provider=prov2,
        checkpoint_db_path=tmp_path / "data" / "rec_ckpt.db",
        max_tool_steps=50,
    )
    res_rec = run_supervisor_turn(
        graph2,
        "Save lecture draft notes and keep searching",
        thread_id="t_rec",
        bus=bus,
        recursion_limit=DEFAULT_RECURSION_LIMIT,
    )
    assert res_rec.status == "max_steps"
    assert f"recursion limit ({DEFAULT_RECURSION_LIMIT})" in res_rec.reply.lower()
    assert "notes/Draft.md" in res_rec.artifacts
    close_graph_checkpointer(graph2)
    mem.close()


def test_compaction_16_turns_preserves_tool_pairs_and_workspace_manifest(tmp_path: Path) -> None:
    long_chunk = "Detailed slide derivation token " * 90

    def handler(call: dict[str, Any], _idx: int) -> LLMResponse:
        sys_txt = call["system_prompt"]
        if "condense earlier university assistant conversation history" in sys_txt.lower():
            return LLMResponse(text="Compacted summary: worked on DS201 HW2 and checked rubric.")
        last = call["messages"][-1]
        if last.role == "user" and "Turn " in last.content:
            q = last.content.split(":")[0]
            return LLMResponse(tool_calls=[ToolCall(id=f"tc_{q}", name="course_search", args={"query": q})])
        if last.role == "tool":
            return LLMResponse(text="Noted tool finding.")
        return LLMResponse(text="Manifest checked.")

    prov = _ScriptedGraphProvider(handler)
    cfg, mem, reg, bus, pol = _make_env(tmp_path, prov, with_all_tools=False)
    reg.register(
        ToolSpec(
            name="big_search",
            description="Unused",
            parameters={"type": "object", "properties": {}},
            risk_tier=RiskTier.READ,
            badge_key="search",
            handler=lambda _a: ToolResult(ok=True, summary="ok"),
        )
    )
    # Override course_search handler via MemoryStore/custom registry returning large tool output
    large_reg = ToolRegistry()
    large_reg.register(
        ToolSpec(
            name="course_search",
            description="Search slides.",
            parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            risk_tier=RiskTier.READ,
            badge_key="search",
            handler=lambda a: ToolResult(ok=True, summary="Found chunk", data={"text": long_chunk, "query": a["query"]}),
        )
    )
    large_pol = PolicyEngine(mem, large_reg, bus)

    mem.upsert_moodle_course(moodle_id="201", code="DS201", name="Data Science")
    sub = mem.record_submission_upload(
        course_code="DS201",
        assignment_title="HW2",
        filename="hw2_report.pdf",
        thread_id="t_compact",
        policy_warning="AI is explicitly forbidden",
    )
    assert sub["filename"] == "hw2_report.pdf"

    sup = UniMateSupervisor(
        config=cfg,
        memory=mem,
        registry=large_reg,
        policy=large_pol,
        bus=bus,
        provider=prov,
        summary_trigger_tokens=3000,
        summary_keep_tokens=1200,
    )

    for i in range(1, 17):
        res = sup.run_turn(f"Turn {i}: search DS201 course slides", thread_id="t_compact")
        assert res.status == "completed"

    final_turn = sup.run_turn("Confirm what file and policy are in the workspace", thread_id="t_compact")
    assert final_turn.status == "completed"
    assert "Compacted summary" in final_turn.running_summary

    snap_msgs = sup.get_thread_state("t_compact")["messages"]
    # Compaction kept recent messages only (far fewer than 17 * 4 = 68 messages)
    assert len(snap_msgs) < 30
    assert isinstance(snap_msgs[0], HumanMessage)

    # Every ToolMessage in retained history has its matching AIMessage tool_call intact
    seen_tc_ids: set[str] = set()
    for m in snap_msgs:
        if isinstance(m, AIMessage):
            for tc in m.tool_calls or []:
                seen_tc_ids.add(str(tc["id"]))
        elif isinstance(m, ToolMessage):
            assert str(m.tool_call_id) in seen_tc_ids

    # <workspace_manifest> re-hydrated on final turn still exposes hw2_report.pdf & policy_warning
    last_sys_prompt = prov.calls[-1]["system_prompt"]
    assert "<workspace_manifest>" in last_sys_prompt
    assert "hw2_report.pdf" in last_sys_prompt
    assert "AI is explicitly forbidden" in last_sys_prompt
    assert "Compacted summary" in last_sys_prompt

    # Also verify standalone summarization_node preserves intact pairs on direct invocation
    raw_msgs = []
    for i in range(16):
        raw_msgs.append(HumanMessage(id=f"h_{i}", content=f"Q{i}"))
        raw_msgs.append(AIMessage(id=f"a_{i}", content="", tool_calls=[{"id": f"id_{i}", "name": "course_search", "args": {"query": f"q{i}"}}]))
        raw_msgs.append(ToolMessage(id=f"t_{i}", content="Z " * 400, tool_call_id=f"id_{i}", name="course_search"))
        raw_msgs.append(AIMessage(id=f"f_{i}", content=f"A{i}"))
    raw_msgs.append(HumanMessage(id="h_last", content="Final question"))
    model = FallbackChatModel(provider=prov, registry=large_reg)
    compact_out = summarization_node({"messages": raw_msgs, "running_summary": ""}, model, max_tokens=2000, keep_tokens=900)
    assert compact_out["running_summary"]
    assert len(compact_out["messages"]) > 0

    manifest = build_workspace_manifest(mem, thread_id="t_compact", active_course="DS201")
    assert "hw2_report.pdf" in manifest

    sup.close()
    mem.close()


def test_agent_records_and_replays_fault_lessons(tmp_path: Path) -> None:
    mem = MemoryStore(tmp_path / "lessons.db")
    try:
        # 1. Transient/network noise is ignored
        assert mem.record_agent_lesson("web_search", "429 rate limit exceeded") is None
        assert mem.record_agent_lesson("web_search", "Request timed out after 12s") is None
        assert mem.list_user_memories(category="lesson") == []

        # 2. Actionable tool faults are recorded, deduplicated, and rendered under <learned_lessons>
        r1 = mem.record_agent_lesson("career_workspace_op", "LaTeX Error: Unknown graphics extension: .jfif.")
        r2 = mem.record_agent_lesson("career_workspace_op", "LaTeX Error: Unknown graphics extension: .jfif.")
        assert r1 is not None and r2 is not None and r1["id"] == r2["id"]

        mem.upsert_user_memory(category="profile", key="major", value="Data Science", source="user")
        block = mem.format_long_term_memory_block()
        assert "<long_term_memory>" in block and "Data Science" in block
        assert "<learned_lessons>" in block and ".jfif" in block

        # 3. Lesson list is capped at max_lessons
        for i in range(6):
            mem.record_agent_lesson("report_build_document", f"Syntax error variant {i}", max_lessons=3)
        assert len(mem.list_user_memories(category="lesson")) == 3
    finally:
        mem.close()

    # 4. Supervisor tools_node automatically records an actionable tool error into lessons
    seen_sys_prompts: list[str] = []

    def handler(call: dict[str, Any], _idx: int) -> LLMResponse:
        seen_sys_prompts.append(call["system_prompt"])
        last = call["messages"][-1]
        if last.role == "user" and "first" in last.content.lower():
            return LLMResponse(tool_calls=[ToolCall(id="bad_1", name="web_search", args={"query": "test"})])
        return LLMResponse(text="Recovered cleanly.")

    prov = _ScriptedGraphProvider(handler)
    cfg, mem2, reg, bus, pol = _make_env(tmp_path / "sup_lesson", prov, with_all_tools=False)
    reg.register(
        ToolSpec(
            name="web_search",
            description="Always fails with an actionable format error.",
            parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            risk_tier=RiskTier.READ,
            badge_key="notes",
            handler=lambda _a: ToolResult(ok=False, summary="Missing required YAML frontmatter.", error="bad_format"),
        )
    )
    sup = UniMateSupervisor(config=cfg, memory=mem2, registry=reg, policy=pol, bus=bus, provider=prov)
    try:
        r_turn1 = sup.run_turn("Run first check", thread_id="t_l1")
        assert r_turn1.status == "completed"
        lessons = mem2.list_user_memories(category="lesson")
        assert any("YAML frontmatter" in l["mem_value"] for l in lessons)

        # Next turn automatically sees the learned lesson in its system prompt
        r_turn2 = sup.run_turn("Second turn check", thread_id="t_l2")
        assert r_turn2.status == "completed"
        assert "<learned_lessons>" in seen_sys_prompts[-1]
        assert "YAML frontmatter" in seen_sys_prompts[-1]
    finally:
        sup.close()
        mem2.close()
