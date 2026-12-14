"""Modular LangGraph supervisor orchestration brain with SqliteSaver checkpointing (SPEC-01)."""

from __future__ import annotations

import logging
import sqlite3
import time
import uuid
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from langchain_core._api.beta_decorator import LangChainBetaWarning
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.stream.transformers import CustomTransformer, UpdatesTransformer

from .config import UniMateConfig
from .events import EventBus, EventType
from .assignment_nodes import detect_assist_mode_override, scan_assignment_policy
from .graph_common import GraphNodeContext
from .graph_memory import (
    DEFAULT_SUMMARY_TRIGGER_TOKENS,
    DEFAULT_TRIM_KEEP_TOKENS,
    summarization_node,
    trim_for_context,
)
from .graph_nodes import (
    build_assignment_subgraph,
    build_prepare_node,
    build_route_node,
    build_scoped_subgraph,
    classify_route,
)
from .graph_state import (
    DEFAULT_MAX_CRITIQUE_ITERS,
    DEFAULT_MAX_TOOL_STEPS,
    DEFAULT_RECURSION_LIMIT,
    SUBGRAPH_TOOLS,
    AssistMode,
    RouteName,
    SupervisorState,
    build_workspace_manifest,
)
from .llm import LLMNotConfiguredError, LLMProvider
from .llm_adapter import FallbackChatModel, build_chat_model
from .memory import MemoryStore
from .policy import PolicyEngine
from .tools import ToolRegistry

log = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_MAX_CRITIQUE_ITERS",
    "DEFAULT_MAX_TOOL_STEPS",
    "DEFAULT_RECURSION_LIMIT",
    "GraphTurnResult",
    "SUBGRAPH_TOOLS",
    "SupervisorState",
    "UniMateSupervisor",
    "build_assignment_subgraph",
    "build_supervisor_graph",
    "build_workspace_manifest",
    "classify_route",
    "close_graph_checkpointer",
    "create_sqlite_checkpointer",
    "detect_assist_mode_override",
    "run_supervisor_turn",
    "scan_assignment_policy",
    "summarization_node",
    "trim_for_context",
]


@dataclass
class GraphTurnResult:
    """Structured result returned by `run_supervisor_turn`."""

    run_id: str
    thread_id: str
    route: str
    status: str  # "completed" | "awaiting_approval" | "max_steps" | "error"
    reply: str
    tool_steps: int
    duration_ms: int
    provider: str
    model: str
    running_summary: str = ""
    active_course: str = ""
    active_assign_id: str = ""
    assist_mode: str = "do_then_teach"
    override_reason: str = ""
    policy_warning: str = ""
    critique_iter: int = 0
    blocking_fixes: list[str] = field(default_factory=list)
    artifacts: dict[str, dict[str, Any]] = field(default_factory=dict)
    rubric_items: list[dict[str, Any]] = field(default_factory=list)
    pending_approval_id: str = ""
    undoable_audits: list[str] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=dict)
    error: str = ""


def create_sqlite_checkpointer(
    checkpoint_db_path: Path | str,
) -> tuple[SqliteSaver, sqlite3.Connection]:
    """Open and initialize a thread-safe `SqliteSaver` for LangGraph checkpoints."""
    db_str = str(checkpoint_db_path)
    if db_str != ":memory:":
        Path(db_str).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_str, check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver, conn


def close_graph_checkpointer(graph: CompiledStateGraph) -> None:
    """Close any owned SQLite checkpointer connection attached by `build_supervisor_graph`."""
    conn = getattr(graph, "_unimate_checkpoint_conn", None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
        setattr(graph, "_unimate_checkpoint_conn", None)


def build_supervisor_graph(
    *,
    config: UniMateConfig,
    memory: MemoryStore,
    registry: ToolRegistry,
    policy: PolicyEngine,
    bus: Optional[EventBus] = None,
    provider: Optional[LLMProvider] = None,
    chat_model: Optional[FallbackChatModel] = None,
    checkpointer: Optional[BaseCheckpointSaver] = None,
    checkpoint_db_path: Optional[Path | str] = None,
    max_tool_steps: int = DEFAULT_MAX_TOOL_STEPS,
    max_critique_iters: int = DEFAULT_MAX_CRITIQUE_ITERS,
    summary_trigger_tokens: int = DEFAULT_SUMMARY_TRIGGER_TOKENS,
    summary_keep_tokens: int = DEFAULT_TRIM_KEEP_TOKENS,
    router_fn: Optional[Callable[[str, Mapping[str, Any]], RouteName]] = None,
    critic_fn: Optional[Callable[[SupervisorState], dict[str, Any]]] = None,
) -> CompiledStateGraph:
    """Construct and compile the checkpointed supervisor StateGraph + 3 tool-scoped subgraphs."""
    resolved_model = chat_model or build_chat_model(config, registry=registry, provider=provider)
    owned_conn: Optional[sqlite3.Connection] = None
    resolved_saver = checkpointer
    if resolved_saver is None:
        db_target = checkpoint_db_path if checkpoint_db_path is not None else (Path(config.data_dir) / "unimate_checkpoints.db")
        resolved_saver, owned_conn = create_sqlite_checkpointer(db_target)

    ctx = GraphNodeContext(
        config=config,
        memory=memory,
        registry=registry,
        policy=policy,
        bus=bus,
        chat_model=resolved_model,
        max_tool_steps=max(1, int(max_tool_steps)),
        max_critique_iters=max(1, int(max_critique_iters)),
        summary_trigger_tokens=max(200, int(summary_trigger_tokens)),
        summary_keep_tokens=max(100, int(summary_keep_tokens)),
        router_fn=router_fn,
        critic_fn=critic_fn,
    )

    course_sub = build_scoped_subgraph("course", ctx)
    assignment_sub = build_scoped_subgraph("assignment", ctx)
    lecture_sub = build_scoped_subgraph("lecture", ctx)

    builder = StateGraph(SupervisorState)
    builder.add_node("prepare_turn", build_prepare_node(ctx))
    builder.add_node("route_supervisor", build_route_node(ctx))
    builder.add_node("course", course_sub)
    builder.add_node("assignment", assignment_sub)
    builder.add_node("lecture", lecture_sub)

    builder.add_edge(START, "prepare_turn")
    builder.add_edge("prepare_turn", "route_supervisor")
    builder.add_conditional_edges(
        "route_supervisor",
        lambda state: state.get("route") or "course",
        {"course": "course", "assignment": "assignment", "lecture": "lecture"},
    )
    builder.add_edge("course", END)
    builder.add_edge("assignment", END)
    builder.add_edge("lecture", END)

    compiled = builder.compile(checkpointer=resolved_saver)
    setattr(compiled, "_unimate_checkpoint_conn", owned_conn)
    setattr(compiled, "_unimate_chat_model", resolved_model)
    return compiled


def _extract_last_ai_details(messages: list[BaseMessage], default_provider: str, default_model: str) -> tuple[str, str, str]:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) or getattr(msg, "type", "") == "ai":
            content = msg.content
            if isinstance(content, list):
                text = "\n".join(
                    str(item.get("text") or "") if isinstance(item, dict) else str(item)
                    for item in content
                ).strip()
            else:
                text = str(content or "").strip()
            meta = getattr(msg, "response_metadata", None) or {}
            akw = getattr(msg, "additional_kwargs", None) or {}
            prov = str(meta.get("provider") or akw.get("provider_used") or default_provider)
            mod = str(meta.get("model") or akw.get("model_used") or default_model)
            return text or "Done.", prov, mod
    return "Done.", default_provider, default_model


def _partial_state_snapshot(graph: CompiledStateGraph, thread_id: str) -> dict[str, Any]:
    try:
        snap = graph.get_state({"configurable": {"thread_id": thread_id}}, subgraphs=True)
        if snap is not None and isinstance(snap.values, Mapping):
            merged = dict(snap.values)
            for task in getattr(snap, "tasks", None) or ():
                sub_state = getattr(task, "state", None)
                sub_vals = getattr(sub_state, "values", None)
                if isinstance(sub_vals, Mapping):
                    for key in (
                        "artifacts",
                        "last_exec_result",
                        "tool_steps",
                        "active_assign_id",
                        "rubric_items",
                        "running_summary",
                        "policy_warning",
                        "critique_iter",
                        "blocking_fixes",
                        "assist_mode",
                        "override_reason",
                    ):
                        if sub_vals.get(key):
                            merged[key] = sub_vals[key]
            return merged
    except Exception:
        pass
    return {}


def _format_recursion_summary(partial: Mapping[str, Any], recursion_limit: int) -> str:
    artifacts = partial.get("artifacts") or {}
    base = f"Stopped cleanly at recursion limit ({recursion_limit}) to prevent a runaway loop."
    if artifacts:
        names = ", ".join(str(k) for k in list(artifacts.keys())[:6])
        return f"{base} Preserved workspace artifacts: {names}."
    last_exec = partial.get("last_exec_result") or {}
    if last_exec.get("summary"):
        return f"{base} Last completed step: {last_exec['summary']}"
    return base


def run_supervisor_turn(
    graph: CompiledStateGraph,
    user_text: str,
    *,
    thread_id: str = "default",
    assist_mode: Optional[AssistMode] = None,
    run_id: str = "",
    bus: Optional[EventBus] = None,
    recursion_limit: int = DEFAULT_RECURSION_LIMIT,
    provider_id: str = "",
    model_name: str = "",
    initial_state: Optional[Mapping[str, Any]] = None,
) -> GraphTurnResult:
    """Execute one student turn through `graph.stream_events(..., version='v3')`."""
    prompt = (user_text or "").strip()
    rid = run_id or f"run_{uuid.uuid4().hex[:8]}"
    tid = (thread_id or "default").strip() or "default"
    t0 = time.perf_counter()

    chat_model = getattr(graph, "_unimate_chat_model", None)
    def_prov = provider_id or (chat_model.provider.provider_id if chat_model is not None else "unknown")
    def_model = model_name or (chat_model.provider.model_name if chat_model is not None else "unknown")

    if not prompt:
        return GraphTurnResult(
            run_id=rid,
            thread_id=tid,
            route="",
            status="error",
            reply="Enter a question or task for UniMate.",
            tool_steps=0,
            duration_ms=0,
            provider=def_prov,
            model=def_model,
            error="Empty prompt.",
        )

    input_state: dict[str, Any] = {
        "messages": [HumanMessage(content=prompt)],
        "thread_id": tid,
        "run_id": rid,
        "explicit_assist_mode": assist_mode or "",
    }
    if assist_mode is not None:
        input_state["assist_mode"] = assist_mode
    if initial_state:
        for k, v in initial_state.items():
            if k not in ("messages", "thread_id", "run_id", "explicit_assist_mode"):
                input_state[k] = v

    run_config: dict[str, Any] = {
        "configurable": {"thread_id": tid, "run_id": rid},
        "recursion_limit": int(recursion_limit),
    }

    latest_stream_state: dict[str, Any] = {}
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=LangChainBetaWarning)
            stream = graph.stream_events(
                input_state,
                config=run_config,
                version="v3",
                transformers=[UpdatesTransformer, CustomTransformer],
            )
            for ev in stream:
                if ev.get("method") == "values":
                    data = (ev.get("params") or {}).get("data")
                    if isinstance(data, Mapping):
                        latest_stream_state = dict(data)
            final_state = dict(stream.output or {})
    except GraphRecursionError:
        partial = _partial_state_snapshot(graph, tid)
        if latest_stream_state:
            for k, v in latest_stream_state.items():
                if v or k not in partial:
                    partial[k] = v
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        tool_steps = int(partial.get("tool_steps") or 0)
        if bus is not None:
            bus.publish(
                EventType.STEP_PROGRESS,
                run_id=rid,
                node="supervisor.recursion_guard",
                label=f"Stopped at recursion limit ({recursion_limit})",
                iter=tool_steps,
            )
        reply = _format_recursion_summary(partial, recursion_limit)
        return GraphTurnResult(
            run_id=rid,
            thread_id=tid,
            route=str(partial.get("route") or ""),
            status="max_steps",
            reply=reply,
            tool_steps=tool_steps,
            duration_ms=elapsed_ms,
            provider=def_prov,
            model=def_model,
            running_summary=str(partial.get("running_summary") or ""),
            active_course=str(partial.get("active_course") or ""),
            active_assign_id=str(partial.get("active_assign_id") or ""),
            assist_mode=str(partial.get("assist_mode") or "do_then_teach"),
            override_reason=str(partial.get("override_reason") or ""),
            policy_warning=str(partial.get("policy_warning") or ""),
            critique_iter=int(partial.get("critique_iter") or 0),
            blocking_fixes=list(partial.get("blocking_fixes") or []),
            artifacts=dict(partial.get("artifacts") or {}),
            rubric_items=list(partial.get("rubric_items") or []),
            pending_approval_id=str(partial.get("pending_approval_id") or ""),
            undoable_audits=list(partial.get("undoable_audits") or []),
            state=partial,
        )
    except LLMNotConfiguredError as exc:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        if bus is not None:
            bus.publish(EventType.RUN_ERROR, run_id=rid, error=str(exc))
        return GraphTurnResult(
            run_id=rid,
            thread_id=tid,
            route="",
            status="error",
            reply=f"LLM not configured: {exc}",
            tool_steps=0,
            duration_ms=elapsed_ms,
            provider=def_prov,
            model=def_model,
            error=str(exc),
        )
    except Exception as exc:
        log.exception("Supervisor graph run %s failed", rid)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        if bus is not None:
            bus.publish(EventType.RUN_ERROR, run_id=rid, error=str(exc))
        return GraphTurnResult(
            run_id=rid,
            thread_id=tid,
            route="",
            status="error",
            reply=f"Could not complete that request: {exc}",
            tool_steps=0,
            duration_ms=elapsed_ms,
            provider=def_prov,
            model=def_model,
            error=str(exc),
        )

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    reply, used_prov, used_model = _extract_last_ai_details(
        list(final_state.get("messages") or []),
        def_prov,
        def_model,
    )
    pending_id = str(final_state.get("pending_approval_id") or "")
    if pending_id:
        status = "awaiting_approval"
    elif final_state.get("status") == "max_steps":
        status = "max_steps"
    else:
        status = "completed"

    return GraphTurnResult(
        run_id=rid,
        thread_id=tid,
        route=str(final_state.get("route") or ""),
        status=status,
        reply=reply,
        tool_steps=int(final_state.get("tool_steps") or 0),
        duration_ms=elapsed_ms,
        provider=used_prov,
        model=used_model,
        running_summary=str(final_state.get("running_summary") or ""),
        active_course=str(final_state.get("active_course") or ""),
        active_assign_id=str(final_state.get("active_assign_id") or ""),
        assist_mode=str(final_state.get("assist_mode") or "do_then_teach"),
        override_reason=str(final_state.get("override_reason") or ""),
        policy_warning=str(final_state.get("policy_warning") or ""),
        critique_iter=int(final_state.get("critique_iter") or 0),
        blocking_fixes=list(final_state.get("blocking_fixes") or []),
        artifacts=dict(final_state.get("artifacts") or {}),
        rubric_items=list(final_state.get("rubric_items") or []),
        pending_approval_id=pending_id,
        undoable_audits=list(final_state.get("undoable_audits") or []),
        state=final_state,
    )


class UniMateSupervisor:
    """Lifecycle-managed wrapper around the checkpointed LangGraph brain."""

    def __init__(
        self,
        *,
        config: UniMateConfig,
        memory: MemoryStore,
        registry: ToolRegistry,
        policy: PolicyEngine,
        bus: Optional[EventBus] = None,
        provider: Optional[LLMProvider] = None,
        checkpoint_db_path: Optional[Path | str] = None,
        max_tool_steps: int = DEFAULT_MAX_TOOL_STEPS,
        max_critique_iters: int = DEFAULT_MAX_CRITIQUE_ITERS,
        summary_trigger_tokens: int = DEFAULT_SUMMARY_TRIGGER_TOKENS,
        summary_keep_tokens: int = DEFAULT_TRIM_KEEP_TOKENS,
        router_fn: Optional[Callable[[str, Mapping[str, Any]], RouteName]] = None,
        critic_fn: Optional[Callable[[SupervisorState], dict[str, Any]]] = None,
    ) -> None:
        self.bus = bus
        self.graph = build_supervisor_graph(
            config=config,
            memory=memory,
            registry=registry,
            policy=policy,
            bus=bus,
            provider=provider,
            checkpoint_db_path=checkpoint_db_path,
            max_tool_steps=max_tool_steps,
            max_critique_iters=max_critique_iters,
            summary_trigger_tokens=summary_trigger_tokens,
            summary_keep_tokens=summary_keep_tokens,
            router_fn=router_fn,
            critic_fn=critic_fn,
        )

    def run_turn(
        self,
        prompt: str,
        *,
        thread_id: str = "default",
        assist_mode: Optional[AssistMode] = None,
        run_id: str = "",
        recursion_limit: int = DEFAULT_RECURSION_LIMIT,
        initial_state: Optional[Mapping[str, Any]] = None,
    ) -> GraphTurnResult:
        return run_supervisor_turn(
            self.graph,
            prompt,
            thread_id=thread_id,
            assist_mode=assist_mode,
            run_id=run_id,
            bus=self.bus,
            recursion_limit=recursion_limit,
            initial_state=initial_state,
        )

    def get_thread_state(self, thread_id: str) -> dict[str, Any]:
        return _partial_state_snapshot(self.graph, thread_id)

    def close(self) -> None:
        close_graph_checkpointer(self.graph)
