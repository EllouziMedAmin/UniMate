"""Shared LangGraph v3 stream runner and GraphTurnResult builder (SPEC-01)."""

from __future__ import annotations

import logging
import threading
import time
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Optional

from langchain_core._api.beta_decorator import LangChainBetaWarning
from langchain_core.messages import AIMessage, BaseMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph
try:
    from langgraph.stream.transformers import CustomTransformer, UpdatesTransformer
    _HAS_V3_STREAM = True
except ImportError:
    CustomTransformer = None  # type: ignore[assignment,misc]
    UpdatesTransformer = None  # type: ignore[assignment,misc]
    _HAS_V3_STREAM = False

from .events import EventBus, EventType
from .graph_hitl import extract_pending_interrupt, merge_snapshot_values
from .llm import LLMNotConfiguredError

log = logging.getLogger(__name__)


@dataclass
class GraphTurnResult:
    """Structured result returned by `run_supervisor_turn` and `resume_supervisor_approval`."""

    run_id: str
    thread_id: str
    route: str
    status: str  # "completed" | "awaiting_approval" | "max_steps" | "error" | "cancelled"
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
    approval_outcome: Any = None
    state: dict[str, Any] = field(default_factory=dict)
    error: str = ""


def extract_last_ai_details(
    messages: list[BaseMessage],
    default_provider: str,
    default_model: str,
    *,
    fallback_text: str = "Done.",
) -> tuple[str, str, str]:
    """Extract reply text and provider/model metadata from the latest AIMessage."""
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
            return text or fallback_text, prov, mod
    return fallback_text, default_provider, default_model


def partial_state_snapshot(graph: CompiledStateGraph, thread_id: str) -> dict[str, Any]:
    """Merge parent and active subgraph checkpoint values for `thread_id`."""
    try:
        snap = graph.get_state({"configurable": {"thread_id": thread_id}}, subgraphs=True)
        return merge_snapshot_values(snap)
    except Exception:
        pass
    return {}


def format_recursion_summary(partial: Mapping[str, Any], recursion_limit: int) -> str:
    """Format an honest partial summary when `GraphRecursionError` is hit."""
    artifacts = partial.get("artifacts") or {}
    base = f"Stopped cleanly at recursion limit ({recursion_limit}) to prevent a runaway loop."
    if artifacts:
        names = ", ".join(str(k) for k in list(artifacts.keys())[:6])
        return f"{base} Preserved workspace artifacts: {names}."
    last_exec = partial.get("last_exec_result") or {}
    if last_exec.get("summary"):
        return f"{base} Last completed step: {last_exec['summary']}"
    return base


def build_turn_result(
    state: Mapping[str, Any],
    *,
    run_id: str,
    thread_id: str,
    status: str,
    reply: str,
    duration_ms: int,
    provider: str,
    model: str,
    approval_outcome: Any = None,
    error: str = "",
) -> GraphTurnResult:
    """Construct a `GraphTurnResult` from a merged SupervisorState mapping."""
    return GraphTurnResult(
        run_id=run_id,
        thread_id=thread_id,
        route=str(state.get("route") or ""),
        status=status,
        reply=reply,
        tool_steps=int(state.get("tool_steps") or 0),
        duration_ms=duration_ms,
        provider=provider,
        model=model,
        running_summary=str(state.get("running_summary") or ""),
        active_course=str(state.get("active_course") or ""),
        active_assign_id=str(state.get("active_assign_id") or ""),
        assist_mode=str(state.get("assist_mode") or "do_then_teach"),
        override_reason=str(state.get("override_reason") or ""),
        policy_warning=str(state.get("policy_warning") or ""),
        critique_iter=int(state.get("critique_iter") or 0),
        blocking_fixes=list(state.get("blocking_fixes") or []),
        artifacts=dict(state.get("artifacts") or {}),
        rubric_items=list(state.get("rubric_items") or []),
        pending_approval_id=str(state.get("pending_approval_id") or ""),
        undoable_audits=list(state.get("undoable_audits") or []),
        approval_outcome=approval_outcome,
        state=dict(state),
        error=error,
    )


def execute_graph_stream(
    graph: CompiledStateGraph,
    graph_input: Any,
    *,
    thread_id: str,
    run_id: str,
    bus: Optional[EventBus],
    recursion_limit: int,
    default_provider: str,
    default_model: str,
    cancel_event: Optional[threading.Event],
    t0: float,
) -> GraphTurnResult:
    """Execute a turn or `Command(resume=...)` via `stream_events(..., version='v3')`."""
    configurable: dict[str, Any] = {"thread_id": thread_id, "run_id": run_id}
    if cancel_event is not None:
        configurable["cancel_event"] = cancel_event
    run_config: dict[str, Any] = {
        "configurable": configurable,
        "recursion_limit": int(recursion_limit),
    }

    latest_stream_state: dict[str, Any] = {}
    last_approval_outcome: Any = None
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=LangChainBetaWarning)
            if _HAS_V3_STREAM and hasattr(graph, "stream_events"):
                stream = graph.stream_events(
                    graph_input,
                    config=run_config,
                    version="v3",
                    transformers=[UpdatesTransformer, CustomTransformer],
                )
                for ev in stream:
                    method = ev.get("method")
                    data = (ev.get("params") or {}).get("data")
                    if method == "values" and isinstance(data, Mapping):
                        latest_stream_state = dict(data)
                    elif method == "custom" and isinstance(data, Mapping) and data.get("kind") == "approval_outcome":
                        if data.get("outcome") is not None:
                            last_approval_outcome = data.get("outcome")
                final_state = dict(stream.output or {})
            else:
                for item in graph.stream(
                    graph_input,
                    config=run_config,
                    stream_mode=["values", "custom"],
                    subgraphs=True,
                ):
                    if isinstance(item, tuple) and len(item) == 3:
                        ns, mode, data = item
                    elif isinstance(item, tuple) and len(item) == 2:
                        ns, mode, data = (), item[0], item[1]
                    else:
                        continue
                    if mode == "values" and isinstance(data, Mapping):
                        if not ns:
                            latest_stream_state = dict(data)
                        else:
                            for k, v in data.items():
                                if v or k not in latest_stream_state:
                                    latest_stream_state[k] = v
                    elif mode == "custom" and isinstance(data, Mapping) and data.get("kind") == "approval_outcome":
                        if data.get("outcome") is not None:
                            last_approval_outcome = data.get("outcome")
                final_state = partial_state_snapshot(graph, thread_id)
                for k, v in latest_stream_state.items():
                    if v or k not in final_state:
                        final_state[k] = v
    except GraphRecursionError:
        partial = partial_state_snapshot(graph, thread_id)
        for k, v in latest_stream_state.items():
            if v or k not in partial:
                partial[k] = v
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        tool_steps = int(partial.get("tool_steps") or 0)
        if bus is not None:
            bus.publish(
                EventType.STEP_PROGRESS,
                run_id=run_id,
                node="supervisor.recursion_guard",
                label=f"Stopped at recursion limit ({recursion_limit})",
                iter=tool_steps,
            )
        return build_turn_result(
            partial,
            run_id=run_id,
            thread_id=thread_id,
            status="max_steps",
            reply=format_recursion_summary(partial, recursion_limit),
            duration_ms=elapsed_ms,
            provider=default_provider,
            model=default_model,
            approval_outcome=last_approval_outcome,
        )
    except LLMNotConfiguredError as exc:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        if bus is not None:
            bus.publish(EventType.RUN_ERROR, run_id=run_id, error=str(exc))
        return build_turn_result(
            {},
            run_id=run_id,
            thread_id=thread_id,
            status="error",
            reply=f"LLM not configured: {exc}",
            duration_ms=elapsed_ms,
            provider=default_provider,
            model=default_model,
            approval_outcome=last_approval_outcome,
            error=str(exc),
        )
    except Exception as exc:
        log.exception("Supervisor graph run %s failed", run_id)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        if bus is not None:
            bus.publish(EventType.RUN_ERROR, run_id=run_id, error=str(exc))
        return build_turn_result(
            {},
            run_id=run_id,
            thread_id=thread_id,
            status="error",
            reply=f"Could not complete that request: {exc}",
            duration_ms=elapsed_ms,
            provider=default_provider,
            model=default_model,
            approval_outcome=last_approval_outcome,
            error=str(exc),
        )

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    intr_info = extract_pending_interrupt(graph, thread_id)
    if intr_info is not None:
        merged = dict(latest_stream_state)
        for k, v in (intr_info.get("values") or {}).items():
            if v or k not in merged:
                merged[k] = v
        intr_list = intr_info.get("interrupts") or []
        first_intr = intr_list[0] if intr_list and isinstance(intr_list[0], Mapping) else {}
        req = merged.get("pending_approval_request") or {}
        pending_id = str(
            merged.get("pending_approval_id")
            or first_intr.get("approval_id")
            or req.get("approval_id")
            or ""
        )
        merged["pending_approval_id"] = pending_id
        title = str(first_intr.get("title") or req.get("title") or "action")
        fallback_msg = f"Awaiting confirmation: {title}. Approve or Reject to continue."
        reply, used_prov, used_model = extract_last_ai_details(
            list(merged.get("messages") or []),
            default_provider,
            default_model,
            fallback_text=fallback_msg,
        )
        return build_turn_result(
            merged,
            run_id=run_id,
            thread_id=thread_id,
            status="awaiting_approval",
            reply=reply,
            duration_ms=elapsed_ms,
            provider=used_prov,
            model=used_model,
            approval_outcome=last_approval_outcome,
        )

    reply, used_prov, used_model = extract_last_ai_details(
        list(final_state.get("messages") or []),
        default_provider,
        default_model,
    )
    pending_id = str(final_state.get("pending_approval_id") or "")
    if pending_id:
        status = "awaiting_approval"
    elif final_state.get("status") == "cancelled" or (cancel_event is not None and cancel_event.is_set()):
        status = "cancelled"
    elif final_state.get("status") == "max_steps":
        status = "max_steps"
    else:
        status = "completed"

    return build_turn_result(
        final_state,
        run_id=run_id,
        thread_id=thread_id,
        status=status,
        reply=reply,
        duration_ms=elapsed_ms,
        provider=used_prov,
        model=used_model,
        approval_outcome=last_approval_outcome,
    )


__all__ = [
    "GraphTurnResult",
    "build_turn_result",
    "execute_graph_stream",
    "extract_last_ai_details",
    "format_recursion_summary",
    "partial_state_snapshot",
]
