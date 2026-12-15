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
from .policy import ExecutionOutcome, PolicyEngine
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
    long_term_memory: str = "",
) -> str:
    """Construct the scoped system prompt including `<workspace_manifest>`, mode, and critic fixes."""
    now_str = datetime.now().strftime("%A, %Y-%m-%d %H:%M")
    assist_mode: str = str(state.get("assist_mode") or ("do_then_teach" if config.socratic_default else "direct"))
    scope_focus = {
        "course": (
            "You are the Student & Career Companion specialist. Handle Moodle courses/deadlines, schedules, "
            "live web search, career & CV/resume/cover-letter drafting, document compilation (.pdf/.docx/.pptx), "
            "email drafting, and general study Q&A."
        ),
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
            "Active assist_mode: direct. Deliver accurate, thorough execution directly."
        ),
    }.get(assist_mode, f"Active assist_mode: {assist_mode}.")

    parts = [
        f"You are UniMate ({scope_name} subgraph), an intelligent university & career AI agent.",
        f"Current local date/time: {now_str}.",
        scope_focus,
        f"{mode_guidance} Cite [Course · File · Page/Timestamp] when referencing course materials.",
        "When a tool returns status='pending_approval', never claim it ran; ask the student to approve or reject.",
        (
            "Capabilities & style rules:\n"
            "- If the student gives you a local PC file or folder path (such as in Downloads, Desktop, or Documents), "
            "ALWAYS use `local_file_access` (which prompts the user for permission) instead of saying you cannot access local files.\n"
            "- When the student shares durable personal facts (name, university, major, skills, projects, experience, "
            "career goals, preferences) or imports a CV, proactively save them using `memory_remember` so you remember across conversations.\n"
            "- Direct write/reply/fill & paste rules (`paste_to_active_window`):\n"
            "  * Whenever the student asks you to write, reply to, rewrite, or fill text and paste/insert/type it into their app "
            "(for example, highlighting an incoming email or form field via `Ctrl+Alt+U` and saying 'write a reply and paste it'), "
            "ALWAYS call `paste_to_active_window(text=...)` instead of only replying in chat.\n"
            "  * Pass ONLY the clean, ready-to-send plain text in `text` (no 'Here is your reply:' intro, no markdown bold/code fences, "
            "no closing commentary). The approval bubble gives the student a moment to click their Reply/input box before clicking Paste.\n"
            "- Deep web research rules:\n"
            "  * When the student asks for multiple items or thorough research (e.g. 'find 20 internships', market comparisons, "
            "or literature lookups), run MULTIPLE distinct `web_search` queries (with `max_results=15` or `20`) targeting "
            "different boards/sources (e.g. JobStreet, LinkedIn Jobs, Hiredly, GradMalaysia, official career portals) and "
            "call `web_fetch_page` on top listings to verify exact requirements, deadlines, and URLs.\n"
            "  * NEVER give up after one search or substitute a generic list of company names from memory when real live "
            "postings/links were requested; deduplicate and present real verified results with clickable URLs.\n"
            "- When asked to create a document or file (chat replies can stay crisp, but NEVER simplify or strip down generated documents!):\n"
            "  * For CVs and resumes: ALWAYS prefer **LaTeX (.tex)**! Call `career_workspace_op(op='get_cv_template', style='classic')` "
            "(styles: 'classic' serif Overleaf look [default], 'academic' shaded gray banners + academic table, or 'modern' navy sans-serif ATS) "
            "first for a verified 1-page TinyTeX template, write a complete, rich, tailored `.tex` file via `career_workspace_op(op='write')` "
            "with strong quantified achievement bullets, full projects, coursework, and categorized technical skills (never a skeleton or bare summary), "
            "and compile with `career_workspace_op(op='compile_cv')`. Use ONLY verified TinyTeX packages "
            "(geometry, enumitem, xcolor, hyperref, tabularx, lmodern, helvet, parskip, fancyhdr); NEVER use external `resume.cls`, "
            "`titlesec` with `\\MakeUppercase`, `fontawesome5`, or `microtype`. "
            "Balance all content cleanly on 1 full, high-impact page; if compilation errors, fix and recompile.\n"
            "  * For visual reports, proposals, technical briefs, study guides, or executive summaries: ALWAYS prefer **HTML -> PDF**! "
            "Call `report_build_document(get_template='executive')` (or `'academic'`) first for our verified A4 CSS+SVG design system "
            "(gradient hero banner, KPI cards, numbered sections, styled tables with status badges, callout boxes, inline SVG charts/architecture diagrams, "
            "dark code blocks, and clean page breaks). Preserve the full visual richness and populate EVERY section with thorough, real data, "
            "metrics, links, and tailored inline SVG visuals (never strip the template down to plain text), then compile via "
            "`report_build_document(source_content=<full_html>, output_format='pdf', output_name='<Name>.pdf')` "
            "(or write a `.html` file and pass `source_md_path`).\n"
            "  * For presentations: use `report_build_document(..., output_format='pptx')`.\n"
            "  * Always include the exact generated file path in your reply so UniMate displays Preview/Open buttons.\n"
            "  * Loading a template (`get_template` / `get_cv_template`) does NOT create a document. A file exists ONLY after a compile/build "
            "tool result returns its path; NEVER tell the student a file was created, and never write a file path, unless a tool result in this turn "
            "returned that exact path. If compilation fails, fix and retry or explain the failure honestly.\n"
            "- Keep responses natural and direct: NEVER expose internal tool names, subgraph names, or internal critic labels."
        ),
        manifest,
        *( [long_term_memory] if long_term_memory else [] ),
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

    last_exec = state.get("last_exec_result") or {}
    if isinstance(last_exec, Mapping) and str(last_exec.get("status") or "") == "rejected":
        rej_tool = str(last_exec.get("tool") or "action")
        rej_reason = str(last_exec.get("summary") or "Rejected by user.")
        parts.append(
            f"<rejected_action>\nThe user rejected `{rej_tool}` ({rej_reason}). "
            "Do NOT re-attempt that tool; summarize the remaining workspace artifacts concisely.\n</rejected_action>"
        )

    running_summary = str(state.get("running_summary") or "").strip()
    if running_summary:
        parts.append(f"<conversation_summary>\n{running_summary}\n</conversation_summary>")
    return "\n\n".join(parts)


def extract_artifact_update(
    tool_name: str,
    args: dict[str, Any],
    outcome: ExecutionOutcome,
    *,
    run_id: str = "",
) -> dict[str, dict[str, Any]]:
    """Build an `_merge_dict`-compatible artifact delta from a completed tool outcome."""
    if outcome.status != "executed":
        return {}
    data = outcome.llm_payload.get("data")
    if not isinstance(data, dict):
        return {}
    note_obj = data.get("note") if isinstance(data.get("note"), dict) else {}
    path = str(
        data.get("local_path")
        or data.get("csv_path")
        or data.get("output_path")
        or data.get("md_path")
        or data.get("abs_path")
        or data.get("file_path")
        or (args.get("file_path") if tool_name == "moodle_submit_draft" else "")
        or ""
    )
    art_id = str(
        data.get("note_id")
        or note_obj.get("id")
        or data.get("material_id")
        or data.get("lecture_id")
        or data.get("artifact_id")
        or data.get("filename")
        or ""
    )
    key = path or (f"notes/{note_obj.get('title') or art_id}" if note_obj else art_id)
    if not key:
        return {}
    art_status = str(data.get("status") or ("saved" if tool_name in ("notes_save", "flashcards_save") else "executed"))
    return {
        key: {
            "tool": tool_name,
            "path": path or key,
            "status": art_status,
            "course_code": str(args.get("course_code") or note_obj.get("course_code") or ""),
            "run_id": run_id,
        }
    }


def extract_last_exec_fields(
    tool_name: str,
    outcome: ExecutionOutcome,
    *,
    run_id: str,
) -> dict[str, Any]:
    """Build a normalized `last_exec_result` dict from an `ExecutionOutcome`."""
    last_exec: dict[str, Any] = {
        "run_id": run_id,
        "tool": tool_name,
        "status": outcome.status,
        "summary": outcome.summary,
        "ok": outcome.llm_payload.get("ok", True),
    }
    data = outcome.llm_payload.get("data")
    if isinstance(data, dict):
        for key in ("exit_code", "timed_out", "stderr", "passed", "blocking_fixes", "generated_files"):
            if key in data:
                last_exec[key] = data[key]
    return last_exec


__all__ = [
    "AssistMode",
    "GraphNodeContext",
    "accumulate_stream_chunks",
    "build_subgraph_system_prompt",
    "current_turn_messages",
    "emit_step_progress",
    "emit_token_delta",
    "extract_artifact_update",
    "extract_last_exec_fields",
    "latest_human_text",
    "message_text",
    "resolve_run_id",
    "resolve_thread_id",
    "safe_stream_write",
]
