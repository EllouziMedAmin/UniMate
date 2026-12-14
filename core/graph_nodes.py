"""Modular LangGraph supervisor nodes and tool-scoped subgraph builders (SPEC-01)."""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from .config import UniMateConfig
from .events import EventBus, EventType
from .graph_memory import DEFAULT_SUMMARY_TRIGGER_TOKENS, DEFAULT_TRIM_KEEP_TOKENS, summarization_node, trim_for_context
from .graph_state import (
    DEFAULT_MAX_TOOL_STEPS,
    SUBGRAPH_TOOLS,
    AssistMode,
    RouteName,
    SupervisorState,
    build_workspace_manifest,
    default_supervisor_state,
)
from .llm_adapter import FallbackChatModel
from .memory import MemoryStore
from .policy import ExecutionOutcome, PolicyEngine
from .tools import ToolRegistry

_LECTURE_KEYWORDS = (
    "lecture", "recording", "record ", "start notes", "stop notes", "save note",
    "save a note", "take note", "take a note", "note on", "notes", "transcript",
    "bookmark", "flashcard", "flashcards", "anki", "parakeet", "audio",
    "lecture_start", "lecture_stop", "lecture_status", "lecture_bookmark",
    "lecture_list", "lecture_get_transcript", "flashcards_save",
    "notes_save", "notes_list",
)
_ASSIGNMENT_KEYWORDS = (
    "assignment", "homework", "hw", "rubric", "submit", "submission", "draft",
    "upload", "sandbox", "execute", "run code", "deliverable", "report", "essay",
    "policy", "forbidden", "document_read_pages", "moodle_submit_draft",
    "moodle_get_assignment_details", "deadline_upsert", "socratic", "quiz me",
)
_COURSE_KEYWORDS = (
    "course", "courses", "moodle", "deadline", "deadlines", "due", "announcement",
    "announcements", "grade", "grades", "calendar", "schedule", "study block",
    "free slot", "slides", "material", "materials", "syllabus", "sync",
    "moodle_status", "moodle_sync", "moodle_list_courses", "moodle_list_deadlines",
    "calendar_list_events", "calendar_find_free_slots", "calendar_create_study_block",
)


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
    summary_trigger_tokens: int = DEFAULT_SUMMARY_TRIGGER_TOKENS
    summary_keep_tokens: int = DEFAULT_TRIM_KEEP_TOKENS
    router_fn: Optional[Callable[[str, Mapping[str, Any]], RouteName]] = None


def _safe_stream_write(payload: dict[str, Any]) -> None:
    try:
        writer = get_stream_writer()
        if callable(writer):
            writer(payload)
    except Exception:
        pass


def _emit_step_progress(bus: Optional[EventBus], *, run_id: str, node: str, label: str, iter_num: int) -> None:
    payload = {"kind": "step_progress", "run_id": run_id, "node": node, "label": label, "iter": iter_num}
    _safe_stream_write(payload)
    if bus is not None:
        bus.publish(EventType.STEP_PROGRESS, run_id=run_id, node=node, label=label, iter=iter_num)


def _emit_token_delta(bus: Optional[EventBus], *, run_id: str, text: str) -> None:
    if not text:
        return
    _safe_stream_write({"kind": "token_delta", "run_id": run_id, "text": text})
    if bus is not None:
        bus.publish(EventType.TOKEN_DELTA, run_id=run_id, text=text)


def _message_text(msg: BaseMessage) -> str:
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


def _latest_human_text(messages: list[BaseMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage) or getattr(msg, "type", "") == "human":
            return _message_text(msg).strip()
    return ""


def _resolve_run_id(state: Mapping[str, Any], config: RunnableConfig | None) -> str:
    cfg = (config or {}).get("configurable", {})
    return str(cfg.get("run_id") or state.get("run_id") or f"run_{uuid.uuid4().hex[:8]}")


def _resolve_thread_id(state: Mapping[str, Any], config: RunnableConfig | None) -> str:
    cfg = (config or {}).get("configurable", {})
    return str(cfg.get("thread_id") or state.get("thread_id") or "default")


def classify_route(user_text: str, state: Mapping[str, Any]) -> RouteName:
    """Classify a student turn into `course`, `assignment`, or `lecture`."""
    low = (user_text or "").lower()
    lec_score = sum(1 for kw in _LECTURE_KEYWORDS if kw in low)
    asn_score = sum(1 for kw in _ASSIGNMENT_KEYWORDS if kw in low)
    crs_score = sum(1 for kw in _COURSE_KEYWORDS if kw in low)

    if re.search(r"\b(lab|hw)\s*\d+\b", low):
        asn_score += 2
    if lec_score > asn_score and lec_score >= crs_score and lec_score > 0:
        return "lecture"
    if asn_score > crs_score and asn_score > 0:
        return "assignment"
    if crs_score > 0:
        return "course"
    if str(state.get("active_assign_id") or "").strip():
        return "assignment"
    return "course"


def _detect_active_course(prompt_text: str, memory: MemoryStore, current: str) -> str:
    if not prompt_text:
        return current
    for course in memory.list_courses():
        code = str(course.get("code") or "").strip()
        if code and re.search(rf"(?<![A-Za-z0-9]){re.escape(code)}(?![A-Za-z0-9])", prompt_text, re.IGNORECASE):
            return code
    return current


def build_subgraph_system_prompt(
    scope_name: RouteName,
    config: UniMateConfig,
    state: Mapping[str, Any],
    manifest: str,
) -> str:
    """Construct the scoped system prompt including `<workspace_manifest>` and summary."""
    now_str = datetime.now().strftime("%A, %Y-%m-%d %H:%M")
    assist_mode = str(state.get("assist_mode") or ("do_then_teach" if config.socratic_default else "direct"))
    scope_focus = {
        "course": "You are the Course & Schedule specialist. Use your bound Moodle, calendar, and course search tools.",
        "assignment": "You are the Assignment specialist. Inspect specs/rubrics, read pages, search slides, and never claim unconfirmed uploads succeeded.",
        "lecture": "You are the Lecture Notes & Study specialist. Manage recordings, transcripts, bookmarks, notes, and flashcards.",
    }[scope_name]

    parts = [
        f"You are UniMate ({scope_name} subgraph), a concise university study agent.",
        f"Current local date/time: {now_str}.",
        scope_focus,
        f"Active assist_mode: {assist_mode}. Cite [Course · File · Page/Timestamp] when referencing course materials.",
        "When a tool returns status='pending_approval', never claim it ran; ask the student to approve or reject.",
        manifest,
    ]
    running_summary = str(state.get("running_summary") or "").strip()
    if running_summary:
        parts.append(f"<conversation_summary>\n{running_summary}\n</conversation_summary>")
    return "\n\n".join(parts)


def _accumulate_stream_chunks(
    chunks: list[BaseMessage],
    *,
    bus: Optional[EventBus],
    run_id: str,
) -> AIMessage:
    if not chunks:
        return AIMessage(content="Done.")

    acc: BaseMessage = chunks[0]
    first_txt = _message_text(chunks[0])
    if first_txt:
        _emit_token_delta(bus, run_id=run_id, text=first_txt)

    for chunk in chunks[1:]:
        txt = _message_text(chunk)
        if txt:
            _emit_token_delta(bus, run_id=run_id, text=txt)
        acc = acc + chunk  # type: ignore[operator]

    if isinstance(acc, AIMessage) and not isinstance(acc, AIMessageChunk):
        return acc
    return AIMessage(
        content=_message_text(acc),
        tool_calls=list(getattr(acc, "tool_calls", None) or []),
        additional_kwargs=dict(getattr(acc, "additional_kwargs", None) or {}),
        response_metadata=dict(getattr(acc, "response_metadata", None) or {}),
    )


def _current_turn_seen_calls(messages: list[BaseMessage]) -> set[str]:
    last_human = -1
    for idx, msg in enumerate(messages):
        if isinstance(msg, HumanMessage) or getattr(msg, "type", "") == "human":
            last_human = idx
    seen: set[str] = set()
    for msg in messages[last_human + 1 :]:
        if isinstance(msg, AIMessage) or getattr(msg, "type", "") == "ai":
            for tc in getattr(msg, "tool_calls", None) or []:
                sig = f"{tc['name']}:{json.dumps(tc.get('args') or {}, sort_keys=True, ensure_ascii=False)}"
                seen.add(sig)
    return seen


def _extract_artifact_update(tool_name: str, args: dict[str, Any], outcome: ExecutionOutcome) -> dict[str, dict[str, Any]]:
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
        or data.get("file_path")
        or ""
    )
    art_id = str(
        data.get("note_id")
        or note_obj.get("id")
        or data.get("material_id")
        or data.get("lecture_id")
        or data.get("artifact_id")
        or ""
    )
    key = path or (f"notes/{note_obj.get('title') or art_id}" if note_obj else art_id)
    if not key:
        return {}
    return {
        key: {
            "tool": tool_name,
            "path": path or key,
            "status": "saved" if tool_name in ("notes_save", "flashcards_save") else "executed",
            "course_code": str(args.get("course_code") or note_obj.get("course_code") or ""),
        }
    }


def build_prepare_node(ctx: GraphNodeContext) -> Callable[[SupervisorState, RunnableConfig], dict[str, Any]]:
    def prepare_turn(state: SupervisorState, config: RunnableConfig) -> dict[str, Any]:
        run_id = _resolve_run_id(state, config)
        thread_id = _resolve_thread_id(state, config)
        _emit_step_progress(ctx.bus, run_id=run_id, node="supervisor.prepare", label="Loading workspace context...", iter_num=0)

        default_mode: AssistMode = "do_then_teach" if ctx.config.socratic_default else "direct"
        saved_mode = ctx.memory.get_pref("assist_mode", default_mode)
        assist_mode = state.get("assist_mode") or saved_mode
        if assist_mode not in ("do_then_teach", "socratic", "direct"):
            assist_mode = default_mode

        defaults = default_supervisor_state(thread_id=thread_id, assist_mode=assist_mode)
        updates: dict[str, Any] = {
            "run_id": run_id,
            "thread_id": thread_id,
            "assist_mode": assist_mode,
            "tool_steps": 0,
            "pending_approval_id": "",
            "status": "running",
            "undoable_audits": [],
        }
        for key, val in defaults.items():
            if key not in updates and key not in state:
                updates[key] = val

        prompt_text = _latest_human_text(list(state.get("messages") or []))
        active_course = _detect_active_course(prompt_text, ctx.memory, str(state.get("active_course") or ""))
        updates["active_course"] = active_course

        compacted = summarization_node(
            state,
            ctx.chat_model,
            max_tokens=ctx.summary_trigger_tokens,
            keep_tokens=ctx.summary_keep_tokens,
        )
        if compacted:
            updates.update(compacted)
            _emit_step_progress(ctx.bus, run_id=run_id, node="supervisor.compact", label="Compacted older conversation turns", iter_num=0)

        manifest = build_workspace_manifest(
            ctx.memory,
            thread_id=thread_id,
            active_course=active_course,
            active_assign_id=str(state.get("active_assign_id") or ""),
            policy_warning=str(state.get("policy_warning") or ""),
            state_artifacts=state.get("artifacts"),
            state_rubric=state.get("rubric_items"),
        )
        updates["workspace_manifest"] = manifest
        return updates

    return prepare_turn


def build_route_node(ctx: GraphNodeContext) -> Callable[[SupervisorState, RunnableConfig], dict[str, Any]]:
    def route_supervisor(state: SupervisorState, config: RunnableConfig) -> dict[str, Any]:
        run_id = _resolve_run_id(state, config)
        prompt_text = _latest_human_text(list(state.get("messages") or []))
        chosen: RouteName = ctx.router_fn(prompt_text, state) if ctx.router_fn is not None else classify_route(prompt_text, state)
        _emit_step_progress(ctx.bus, run_id=run_id, node="supervisor.route", label=f"Routing to {chosen}...", iter_num=0)
        return {"route": chosen}

    return route_supervisor


def build_scoped_subgraph(scope_name: RouteName, ctx: GraphNodeContext) -> CompiledStateGraph:
    """Build a tool-scoped ReAct subgraph (`course`, `assignment`, or `lecture`)."""
    allowed_set = set(SUBGRAPH_TOOLS[scope_name])

    def agent_node(state: SupervisorState, config: RunnableConfig) -> dict[str, Any]:
        run_id = _resolve_run_id(state, config)
        step_num = int(state.get("tool_steps") or 0) + 1
        _emit_step_progress(ctx.bus, run_id=run_id, node=f"{scope_name}.agent", label=f"Reasoning ({scope_name})...", iter_num=step_num)

        scoped_names = [name for name in SUBGRAPH_TOOLS[scope_name] if ctx.registry.get(name) is not None]
        if state.get("pending_approval_id") or not scoped_names:
            bound = ctx.chat_model.bind_tools([], tool_choice="none")
        else:
            bound = ctx.chat_model.bind_tools(scoped_names)

        manifest = str(state.get("workspace_manifest") or "").strip()
        if not manifest:
            manifest = build_workspace_manifest(
                ctx.memory,
                thread_id=str(state.get("thread_id") or "default"),
                active_course=str(state.get("active_course") or ""),
                active_assign_id=str(state.get("active_assign_id") or ""),
                policy_warning=str(state.get("policy_warning") or ""),
                state_artifacts=state.get("artifacts"),
                state_rubric=state.get("rubric_items"),
            )
        sys_prompt = build_subgraph_system_prompt(scope_name, ctx.config, state, manifest)
        trimmed = trim_for_context(list(state.get("messages") or []))
        chunks = list(bound.stream([SystemMessage(content=sys_prompt), *trimmed]))
        ai_msg = _accumulate_stream_chunks(chunks, bus=ctx.bus, run_id=run_id)
        return {"messages": [ai_msg]}

    def tools_node(state: SupervisorState, config: RunnableConfig) -> dict[str, Any]:
        run_id = _resolve_run_id(state, config)
        messages = list(state.get("messages") or [])
        last_msg = messages[-1] if messages else None
        tool_calls = list(getattr(last_msg, "tool_calls", None) or [])
        prior_seen = _current_turn_seen_calls(messages[:-1])
        next_step = int(state.get("tool_steps") or 0) + 1
        call_names = ", ".join(str(tc.get("name") or "") for tc in tool_calls)
        _emit_step_progress(ctx.bus, run_id=run_id, node=f"{scope_name}.tools", label=f"Running {call_names}...", iter_num=next_step)

        out_messages: list[ToolMessage] = []
        active_assign_id = str(state.get("active_assign_id") or "")
        pending_approval_id = str(state.get("pending_approval_id") or "")
        undoable = list(state.get("undoable_audits") or [])
        artifact_delta: dict[str, dict[str, Any]] = {}
        last_exec: dict[str, Any] = {}

        for tc in tool_calls:
            tc_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}")
            tc_name = str(tc.get("name") or "")
            tc_args = dict(tc.get("args") or {})
            if tc_args.get("assign_id"):
                active_assign_id = str(tc_args["assign_id"])

            if tc_name not in allowed_set:
                payload = {"ok": False, "error": f"Tool '{tc_name}' is outside the '{scope_name}' subgraph scope."}
                out_messages.append(ToolMessage(content=json.dumps(payload), tool_call_id=tc_id, name=tc_name))
                continue

            sig = f"{tc_name}:{json.dumps(tc_args, sort_keys=True, ensure_ascii=False)}"
            if sig in prior_seen:
                payload = {"ok": False, "error": f"Duplicate tool call '{tc_name}' skipped; reuse the earlier result."}
                out_messages.append(ToolMessage(content=json.dumps(payload), tool_call_id=tc_id, name=tc_name))
                continue
            prior_seen.add(sig)

            outcome = ctx.policy.execute_or_queue(tc_name, tc_args, run_id=run_id, step=next_step)
            last_exec = {"tool": tc_name, "status": outcome.status, "summary": outcome.summary}
            if outcome.approval is not None:
                pending_approval_id = str(outcome.approval["id"])
            if outcome.undoable and outcome.audit_id:
                undoable.append(outcome.audit_id)
            artifact_delta.update(_extract_artifact_update(tc_name, tc_args, outcome))
            out_messages.append(
                ToolMessage(
                    content=json.dumps(outcome.llm_payload, ensure_ascii=False),
                    tool_call_id=tc_id,
                    name=tc_name,
                )
            )

        update: dict[str, Any] = {
            "messages": out_messages,
            "tool_steps": next_step,
            "last_exec_result": last_exec,
            "active_assign_id": active_assign_id,
            "pending_approval_id": pending_approval_id,
            "undoable_audits": undoable,
        }
        if artifact_delta:
            update["artifacts"] = artifact_delta
        return update

    def wrapup_node(state: SupervisorState, config: RunnableConfig) -> dict[str, Any]:
        run_id = _resolve_run_id(state, config)
        _emit_step_progress(ctx.bus, run_id=run_id, node=f"{scope_name}.wrapup", label=f"Reached tool step budget ({ctx.max_tool_steps})", iter_num=int(state.get("tool_steps") or 0))
        manifest = str(state.get("workspace_manifest") or "")
        sys_prompt = build_subgraph_system_prompt(scope_name, ctx.config, state, manifest)
        raw_msgs = list(state.get("messages") or [])
        removals: list[BaseMessage] = []
        if raw_msgs and isinstance(raw_msgs[-1], AIMessage) and getattr(raw_msgs[-1], "tool_calls", None):
            dangling = raw_msgs.pop()
            if getattr(dangling, "id", None) is not None:
                removals.append(RemoveMessage(id=str(dangling.id)))
        trimmed = trim_for_context(raw_msgs)
        prompt_tail = HumanMessage(content="Summarize verified findings and remaining next steps concisely without calling tools.")
        try:
            chunks = list(ctx.chat_model.bind_tools([], tool_choice="none").stream([SystemMessage(content=sys_prompt), *trimmed, prompt_tail]))
            ai_msg = _accumulate_stream_chunks(chunks, bus=ctx.bus, run_id=run_id)
        except Exception:
            summary = str((state.get("last_exec_result") or {}).get("summary") or "")
            fallback_txt = f"Stopped at tool step budget ({ctx.max_tool_steps} steps)." + (f" Last result: {summary}" if summary else "")
            _emit_token_delta(ctx.bus, run_id=run_id, text=fallback_txt)
            ai_msg = AIMessage(content=fallback_txt)
        return {"messages": [*removals, ai_msg], "status": "max_steps"}

    def route_after_agent(state: SupervisorState) -> str:
        messages = state.get("messages") or []
        last = messages[-1] if messages else None
        has_calls = bool(getattr(last, "tool_calls", None))
        if not has_calls:
            return "end"
        if int(state.get("tool_steps") or 0) >= ctx.max_tool_steps:
            return "wrapup"
        return "tools"

    builder = StateGraph(SupervisorState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)
    builder.add_node("wrapup", wrapup_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route_after_agent, {"tools": "tools", "wrapup": "wrapup", "end": END})
    builder.add_edge("tools", "agent")
    builder.add_edge("wrapup", END)
    return builder.compile()
