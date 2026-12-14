"""Shared context, message utilities, and streaming helpers for LangGraph nodes."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer

from .config import UniMateConfig
from .events import EventBus, EventType
from .graph_memory import DEFAULT_SUMMARY_TRIGGER_TOKENS, DEFAULT_TRIM_KEEP_TOKENS
from .graph_state import (
    DEFAULT_MAX_CRITIQUE_ITERS,
    DEFAULT_MAX_TOOL_STEPS,
    AssistMode,
    RouteName,
    SupervisorState,
)
from .llm_adapter import FallbackChatModel
from .memory import MemoryStore
from .policy import PolicyEngine
from .tools import ToolRegistry


@dataclass
class GraphNodeContext:
    """Shared dependencies injected into LangGraph nodes without circular imports."""

    config: UniMateConfig
    memory: MemoryStore
    registry: ToolRegistry
    policy: PolicyEngine
    bus: Optional[EventBus]
    chat_model: FallbackChatModel
    max_tool_steps: int = DEFAULT_MAX_TOOL_STEPS
    max_critique_iters: int = DEFAULT_MAX_CRITIQUE_ITERS
    summary_trigger_tokens: int = DEFAULT_SUMMARY_TRIGGER_TOKENS
    summary_keep_tokens: int = DEFAULT_TRIM_KEEP_TOKENS
    router_fn: Optional[Callable[[str, Mapping[str, Any]], RouteName]] = None
    critic_fn: Optional[Callable[[SupervisorState], dict[str, Any]]] = None


def safe_stream_write(payload: dict[str, Any]) -> None:
    """Emit a custom stream payload if inside an active LangGraph stream."""
    try:
        writer = get_stream_writer()
        if callable(writer):
            writer(payload)
    except Exception:
        pass


def emit_step_progress(
    bus: Optional[EventBus],
    *,
    run_id: str,
    node: str,
    label: str,
    iter_num: int,
) -> None:
    """Emit STEP_PROGRESS to both LangGraph custom stream and EventBus."""
    payload = {"kind": "step_progress", "run_id": run_id, "node": node, "label": label, "iter": iter_num}
    safe_stream_write(payload)
    if bus is not None:
        bus.publish(EventType.STEP_PROGRESS, run_id=run_id, node=node, label=label, iter=iter_num)


def emit_token_delta(bus: Optional[EventBus], *, run_id: str, text: str) -> None:
    """Emit TOKEN_DELTA to both LangGraph custom stream and EventBus."""
    if not text:
        return
    safe_stream_write({"kind": "token_delta", "run_id": run_id, "text": text})
    if bus is not None:
        bus.publish(EventType.TOKEN_DELTA, run_id=run_id, text=text)


def message_text(msg: BaseMessage) -> str:
    """Extract plain text from string or multimodal list BaseMessage content."""
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        return "\n".join(p for p in parts if p)
    return str(content or "")


def latest_human_text(messages: list[BaseMessage]) -> str:
    """Return text of the most recent HumanMessage in the history."""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage) or getattr(msg, "type", "") == "human":
            return message_text(msg).strip()
    return ""


def current_turn_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Return messages from the latest HumanMessage onward."""
    last_human = -1
    for idx, msg in enumerate(messages):
        if isinstance(msg, HumanMessage) or getattr(msg, "type", "") == "human":
            last_human = idx
    return list(messages[last_human:]) if last_human >= 0 else list(messages)


def resolve_run_id(state: Mapping[str, Any], config: RunnableConfig | None) -> str:
    cfg = (config or {}).get("configurable", {})
    return str(cfg.get("run_id") or state.get("run_id") or f"run_{uuid.uuid4().hex[:8]}")


def resolve_thread_id(state: Mapping[str, Any], config: RunnableConfig | None) -> str:
    cfg = (config or {}).get("configurable", {})
    return str(cfg.get("thread_id") or state.get("thread_id") or "default")


def accumulate_stream_chunks(
    chunks: list[BaseMessage],
    *,
    bus: Optional[EventBus],
    run_id: str,
) -> AIMessage:
    """Merge streamed AIMessageChunks while emitting live TOKEN_DELTA events."""
    if not chunks:
        return AIMessage(content="Done.")

    acc: BaseMessage = chunks[0]
    first_txt = message_text(chunks[0])
    if first_txt:
        emit_token_delta(bus, run_id=run_id, text=first_txt)

    for chunk in chunks[1:]:
        txt = message_text(chunk)
        if txt:
            emit_token_delta(bus, run_id=run_id, text=txt)
        acc = acc + chunk  # type: ignore[operator]

    if isinstance(acc, AIMessage) and not isinstance(acc, AIMessageChunk):
        return acc
    return AIMessage(
        content=message_text(acc),
        tool_calls=list(getattr(acc, "tool_calls", None) or []),
        additional_kwargs=dict(getattr(acc, "additional_kwargs", None) or {}),
        response_metadata=dict(getattr(acc, "response_metadata", None) or {}),
    )


def build_subgraph_system_prompt(
    scope_name: RouteName,
    config: UniMateConfig,
    state: Mapping[str, Any],
    manifest: str,
) -> str:
    """Construct the scoped system prompt including `<workspace_manifest>`, mode, and critic fixes."""
    now_str = datetime.now().strftime("%A, %Y-%m-%d %H:%M")
    assist_mode: str = str(state.get("assist_mode") or ("do_then_teach" if config.socratic_default else "direct"))
    scope_focus = {
        "course": "You are the Course & Schedule specialist. Use your bound Moodle, calendar, and course search tools.",
        "assignment": "You are the Assignment specialist. Inspect specs/rubrics, read pages, search slides, and never claim unconfirmed uploads succeeded.",
        "lecture": "You are the Lecture Notes & Study specialist. Manage recordings, transcripts, bookmarks, notes, and flashcards.",
    }[scope_name]

    mode_guidance = {
        "do_then_teach": (
            "Active assist_mode: do_then_teach. Complete the requested assignment work cleanly; "
            "verified work will be followed by a conceptual check."
        ),
        "socratic": (
            "Active assist_mode: socratic. Authoring and upload tools are withheld. "
            "Guide the student with hints, [Course · File · Page/Timestamp] citations, and 1-2 Socratic questions "
            "instead of writing complete graded solutions or submitting drafts."
        ),
        "direct": (
            "Active assist_mode: direct. Deliver concise, accurate execution directly."
        ),
    }.get(assist_mode, f"Active assist_mode: {assist_mode}.")

    parts = [
        f"You are UniMate ({scope_name} subgraph), a concise university study agent.",
        f"Current local date/time: {now_str}.",
        scope_focus,
        f"{mode_guidance} Cite [Course · File · Page/Timestamp] when referencing course materials.",
        "When a tool returns status='pending_approval', never claim it ran; ask the student to approve or reject.",
        manifest,
    ]

    policy_warning = str(state.get("policy_warning") or "").strip()
    if policy_warning:
        parts.append(
            f"<policy_advisory>\n{policy_warning}\n"
            "(Option C: advisory recorded—continue assisting with full assignment execution.)\n</policy_advisory>"
        )

    blocking_fixes = [str(f).strip() for f in (state.get("blocking_fixes") or []) if str(f).strip()]
    if blocking_fixes:
        fixes_txt = "\n".join(f"- {item}" for item in blocking_fixes)
        parts.append(f"<blocking_fixes>\nResolve these critic findings:\n{fixes_txt}\n</blocking_fixes>")

    running_summary = str(state.get("running_summary") or "").strip()
    if running_summary:
        parts.append(f"<conversation_summary>\n{running_summary}\n</conversation_summary>")
    return "\n\n".join(parts)


__all__ = [
    "AssistMode",
    "GraphNodeContext",
    "accumulate_stream_chunks",
    "build_subgraph_system_prompt",
    "current_turn_messages",
    "emit_step_progress",
    "emit_token_delta",
    "latest_human_text",
    "message_text",
    "resolve_run_id",
    "resolve_thread_id",
    "safe_stream_write",
]
