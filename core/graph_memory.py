"""Local message-history compaction and context trimming helpers (SPEC-01 EC-3)."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.utils import count_tokens_approximately, trim_messages

log = logging.getLogger(__name__)

DEFAULT_SUMMARY_TRIGGER_TOKENS = 6000
DEFAULT_TRIM_KEEP_TOKENS = 2400
DEFAULT_AGENT_CONTEXT_TOKENS = 6000

_SUMMARY_SYSTEM_PROMPT = (
    "You condense earlier university assistant conversation history into a concise, accurate running summary.\n"
    "Preserve: course codes, assignment IDs/titles, file/artifact paths, rubric status, decisions made, "
    "pending approvals, and factual tool findings. Omit verbose raw tool dumps and filler."
)


def _text_of(msg: BaseMessage) -> str:
    content = msg.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        return " ".join(p for p in parts if p)
    return str(content)


def _format_evicted_for_summary(evicted: Sequence[BaseMessage], *, per_msg_chars: int = 500) -> str:
    lines: list[str] = []
    for msg in evicted:
        txt = _text_of(msg).strip().replace("\n", " ")
        if len(txt) > per_msg_chars:
            txt = txt[: per_msg_chars - 3] + "..."
        if isinstance(msg, HumanMessage) or getattr(msg, "type", "") == "human":
            lines.append(f"Student: {txt}")
        elif isinstance(msg, ToolMessage) or getattr(msg, "type", "") == "tool":
            tname = getattr(msg, "name", "") or "tool"
            lines.append(f"Tool[{tname}]: {txt}")
        elif isinstance(msg, AIMessage) or getattr(msg, "type", "") == "ai":
            tcs = getattr(msg, "tool_calls", None) or []
            tc_names = ", ".join(str(tc.get("name", "")) for tc in tcs if tc.get("name"))
            if tc_names and txt:
                lines.append(f"Assistant (calls: {tc_names}): {txt}")
            elif tc_names:
                lines.append(f"Assistant called tools: {tc_names}")
            else:
                lines.append(f"Assistant: {txt}")
    return "\n".join(lines)


def _deterministic_fallback_summary(existing_summary: str, evicted: Sequence[BaseMessage]) -> str:
    """Compact fallback summary when an LLM summary call is unavailable or empty."""
    lines: list[str] = []
    if existing_summary.strip():
        lines.append(existing_summary.strip())
    for msg in evicted:
        txt = _text_of(msg).strip().replace("\n", " ")
        if not txt and not getattr(msg, "tool_calls", None):
            continue
        if len(txt) > 160:
            txt = txt[:157] + "..."
        if isinstance(msg, HumanMessage) or getattr(msg, "type", "") == "human":
            lines.append(f"- Student: {txt}")
        elif isinstance(msg, ToolMessage) or getattr(msg, "type", "") == "tool":
            tname = getattr(msg, "name", "") or "tool"
            lines.append(f"- Tool {tname}: {txt}")
        elif isinstance(msg, AIMessage) or getattr(msg, "type", "") == "ai":
            tcs = getattr(msg, "tool_calls", None) or []
            if tcs:
                names = ", ".join(str(tc.get("name", "")) for tc in tcs)
                lines.append(f"- Assistant ran: {names}")
            elif txt:
                lines.append(f"- Assistant: {txt}")
    combined = "\n".join(lines)
    if len(combined) > 2400:
        combined = "...\n" + combined[-2390:]
    return combined


def _ensure_intact_tool_pairs(
    kept: list[BaseMessage],
    *,
    all_messages: Sequence[BaseMessage],
) -> list[BaseMessage]:
    """Ensure kept messages begin on HumanMessage and contain zero orphan tool calls/results."""
    if not all_messages:
        return []

    if not kept:
        last_human = 0
        for idx, msg in enumerate(all_messages):
            if isinstance(msg, HumanMessage) or getattr(msg, "type", "") == "human":
                last_human = idx
        kept = list(all_messages[last_human:])

    # Trim any leading non-human messages so start_on="human" strictly holds.
    first_human = None
    for idx, msg in enumerate(kept):
        if isinstance(msg, HumanMessage) or getattr(msg, "type", "") == "human":
            first_human = idx
            break
    if first_human is None:
        last_human = 0
        for idx, msg in enumerate(all_messages):
            if isinstance(msg, HumanMessage) or getattr(msg, "type", "") == "human":
                last_human = idx
        kept = list(all_messages[last_human:])
    elif first_human > 0:
        kept = kept[first_human:]

    # Validate tool_call <-> ToolMessage pairing.
    known_call_ids: set[str] = set()
    responded_call_ids: set[str] = {
        str(getattr(m, "tool_call_id", "") or "")
        for m in kept
        if isinstance(m, ToolMessage) or getattr(m, "type", "") == "tool"
    }

    cleaned: list[BaseMessage] = []
    for msg in kept:
        if isinstance(msg, AIMessage) or getattr(msg, "type", "") == "ai":
            tcs = getattr(msg, "tool_calls", None) or []
            if tcs:
                tc_ids = [str(tc.get("id") or "") for tc in tcs if tc.get("id")]
                if tc_ids and not all(cid in responded_call_ids for cid in tc_ids):
                    # Incomplete tool-call group -> skip AIMessage and any partial responses
                    continue
                known_call_ids.update(tc_ids)
            cleaned.append(msg)
        elif isinstance(msg, ToolMessage) or getattr(msg, "type", "") == "tool":
            cid = str(getattr(msg, "tool_call_id", "") or "")
            if cid and cid not in known_call_ids:
                continue
            cleaned.append(msg)
        else:
            cleaned.append(msg)

    return cleaned


def trim_for_context(
    messages: Sequence[BaseMessage],
    *,
    max_tokens: int = DEFAULT_AGENT_CONTEXT_TOKENS,
    token_counter: Callable[[Sequence[BaseMessage]], int] = count_tokens_approximately,
) -> list[BaseMessage]:
    """Trim messages for model invocation while preserving intact tool-call/result pairs."""
    if not messages:
        return []
    kept = trim_messages(
        list(messages),
        strategy="last",
        token_counter=token_counter,
        max_tokens=max_tokens,
        start_on="human",
        end_on=("human", "tool"),
        include_system=False,
    )
    return _ensure_intact_tool_pairs(kept, all_messages=messages)


def summarization_node(
    state: Mapping[str, Any],
    model: BaseChatModel | None = None,
    *,
    max_tokens: int = DEFAULT_SUMMARY_TRIGGER_TOKENS,
    keep_tokens: int = DEFAULT_TRIM_KEEP_TOKENS,
    token_counter: Callable[[Sequence[BaseMessage]], int] = count_tokens_approximately,
) -> dict[str, Any]:
    """Fold older turns into `running_summary` and evict them with `RemoveMessage`."""
    messages: list[BaseMessage] = list(state.get("messages") or [])
    if not messages:
        return {}

    total_tokens = token_counter(messages)
    if total_tokens <= max_tokens:
        return {}

    kept = trim_messages(
        messages,
        strategy="last",
        token_counter=token_counter,
        max_tokens=keep_tokens,
        start_on="human",
        end_on=("human", "tool"),
        include_system=False,
    )
    kept = _ensure_intact_tool_pairs(kept, all_messages=messages)

    kept_ids = {getattr(m, "id", None) for m in kept if getattr(m, "id", None) is not None}
    kept_obj_ids = {id(m) for m in kept}
    evicted = [
        m
        for m in messages
        if (getattr(m, "id", None) is not None and getattr(m, "id") not in kept_ids)
        or (getattr(m, "id", None) is None and id(m) not in kept_obj_ids)
    ]
    if not evicted:
        return {}

    existing_summary = str(state.get("running_summary") or "").strip()
    transcript_block = _format_evicted_for_summary(evicted)
    new_summary = ""

    if model is not None and transcript_block.strip():
        prompt_parts: list[str] = []
        if existing_summary:
            prompt_parts.append(f"Existing running summary:\n{existing_summary}")
        prompt_parts.append(f"Older conversation turns to fold into the summary:\n{transcript_block}")
        prompt_parts.append("Produce an updated concise running summary (bullet points or short paragraphs).")
        try:
            summary_runner = model.bind_tools([], tool_choice="none")
            ai_res = summary_runner.invoke(
                [
                    SystemMessage(content=_SUMMARY_SYSTEM_PROMPT),
                    HumanMessage(content="\n\n".join(prompt_parts)),
                ]
            )
            new_summary = _text_of(ai_res).strip()
        except Exception as exc:
            log.warning("FallbackChatModel summarization failed (%s); using extractive summary.", exc)
            new_summary = ""

    if not new_summary:
        new_summary = _deterministic_fallback_summary(existing_summary, evicted)

    removals = [RemoveMessage(id=str(m.id)) for m in evicted if getattr(m, "id", None) is not None]
    update: dict[str, Any] = {"running_summary": new_summary}
    if removals:
        update["messages"] = removals
    return update
