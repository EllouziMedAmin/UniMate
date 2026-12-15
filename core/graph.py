"""Modular LangGraph supervisor orchestration brain with SqliteSaver checkpointing (SPEC-01)."""

from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal, Optional

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
try:
    from langgraph.checkpoint.sqlite import SqliteSaver
except ImportError:  # pragma: no cover - optional fallback when sqlite checkpointer is not installed
    SqliteSaver = None  # type: ignore[assignment,misc]
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from .assignment_nodes import detect_assist_mode_override, scan_assignment_policy
from .config import UniMateConfig
from .events import EventBus
from .graph_common import GraphNodeContext
from .graph_hitl import extract_pending_interrupt, has_pending_interrupt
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
from .graph_runner import (
    GraphTurnResult,
    execute_graph_stream,
    partial_state_snapshot,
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
from .llm import LLMProvider
from .llm_adapter import FallbackChatModel, build_chat_model
from .memory import MemoryStore
from .policy import PolicyEngine
from .tools import ToolRegistry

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
    "extract_pending_interrupt",
    "has_pending_interrupt",
    "resume_supervisor_approval",
    "run_supervisor_turn",
    "scan_assignment_policy",
    "summarization_node",
    "trim_for_context",
]


def create_sqlite_checkpointer(
    checkpoint_db_path: Path | str,
) -> tuple[BaseCheckpointSaver, Optional[sqlite3.Connection]]:
    """Open and initialize a thread-safe `SqliteSaver` (or `MemorySaver` fallback) for LangGraph."""
    if SqliteSaver is None:
        return MemorySaver(), None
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
        graph._unimate_checkpoint_conn = None  # type: ignore[attr-defined]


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

    builder = StateGraph(SupervisorState)
    builder.add_node("prepare_turn", build_prepare_node(ctx))
    builder.add_node("route_supervisor", build_route_node(ctx))
    builder.add_node("course", build_scoped_subgraph("course", ctx))
    builder.add_node("assignment", build_scoped_subgraph("assignment", ctx))
    builder.add_node("lecture", build_scoped_subgraph("lecture", ctx))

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
    compiled._unimate_checkpoint_conn = owned_conn  # type: ignore[attr-defined]
    compiled._unimate_chat_model = resolved_model  # type: ignore[attr-defined]
    return compiled


def _default_provider_model(
    graph: CompiledStateGraph,
    provider_id: str,
    model_name: str,
) -> tuple[str, str]:
    chat_model = getattr(graph, "_unimate_chat_model", None)
    def_prov = provider_id or (chat_model.provider.provider_id if chat_model is not None else "unknown")
    def_model = model_name or (chat_model.provider.model_name if chat_model is not None else "unknown")
    return def_prov, def_model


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
    cancel_event: Optional[threading.Event] = None,
) -> GraphTurnResult:
    """Execute one student turn through `graph.stream_events(..., version='v3')`."""
    prompt = (user_text or "").strip()
    rid = run_id or f"run_{uuid.uuid4().hex[:8]}"
    tid = (thread_id or "default").strip() or "default"
    t0 = time.perf_counter()
    def_prov, def_model = _default_provider_model(graph, provider_id, model_name)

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

    return execute_graph_stream(
        graph,
        input_state,
        thread_id=tid,
        run_id=rid,
        bus=bus,
        recursion_limit=recursion_limit,
        default_provider=def_prov,
        default_model=def_model,
        cancel_event=cancel_event,
        t0=t0,
    )


def resume_supervisor_approval(
    graph: CompiledStateGraph,
    approval_id: str,
    *,
    thread_id: str,
    action: Literal["approve", "reject"],
    edited_args: Optional[dict[str, Any]] = None,
    reason: str = "Rejected by user.",
    run_id: str = "",
    bus: Optional[EventBus] = None,
    recursion_limit: int = DEFAULT_RECURSION_LIMIT,
    provider_id: str = "",
    model_name: str = "",
    cancel_event: Optional[threading.Event] = None,
) -> GraphTurnResult:
    """Resume a paused `interrupt()` checkpoint via `Command(resume=...)`."""
    tid = (thread_id or "default").strip() or "default"
    rid = run_id or f"run_{uuid.uuid4().hex[:8]}"
    t0 = time.perf_counter()
    def_prov, def_model = _default_provider_model(graph, provider_id, model_name)

    resume_payload: dict[str, Any] = {"action": action, "approval_id": approval_id}
    if action == "approve" and edited_args:
        resume_payload["edited_args"] = dict(edited_args)
    if action == "reject":
        resume_payload["reason"] = reason

    return execute_graph_stream(
        graph,
        Command(resume=resume_payload),
        thread_id=tid,
        run_id=rid,
        bus=bus,
        recursion_limit=recursion_limit,
        default_provider=def_prov,
        default_model=def_model,
        cancel_event=cancel_event,
        t0=t0,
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
        cancel_event: Optional[threading.Event] = None,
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
            cancel_event=cancel_event,
        )

    def resume_approval(
        self,
        approval_id: str,
        *,
        thread_id: str,
        action: Literal["approve", "reject"],
        edited_args: Optional[dict[str, Any]] = None,
        reason: str = "Rejected by user.",
        run_id: str = "",
        recursion_limit: int = DEFAULT_RECURSION_LIMIT,
        cancel_event: Optional[threading.Event] = None,
    ) -> GraphTurnResult:
        return resume_supervisor_approval(
            self.graph,
            approval_id,
            thread_id=thread_id,
            action=action,
            edited_args=edited_args,
            reason=reason,
            run_id=run_id,
            bus=self.bus,
            recursion_limit=recursion_limit,
            cancel_event=cancel_event,
        )

    def has_pending_interrupt(self, thread_id: str, approval_id: str = "") -> bool:
        return has_pending_interrupt(self.graph, thread_id, approval_id=approval_id)

    def get_pending_interrupt(self, thread_id: str) -> Optional[dict[str, Any]]:
        return extract_pending_interrupt(self.graph, thread_id)

    def get_thread_state(self, thread_id: str) -> dict[str, Any]:
        return partial_state_snapshot(self.graph, thread_id)

    def close(self) -> None:
        close_graph_checkpointer(self.graph)
