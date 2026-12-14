"""Modular LangGraph supervisor nodes and tool-scoped subgraph builders (SPEC-01)."""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable, Mapping
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from .assignment_nodes import (
    SOCRATIC_WITHHELD_ASSIGNMENT_TOOLS,
    apply_policy_advisory_if_detected,
    build_policy_scanner_node,
    build_rubric_critic_node,
    build_socratic_debrief_node,
    detect_assist_mode_override,
    should_run_socratic_debrief,
)
from .graph_common import (
    GraphNodeContext,
    accumulate_stream_chunks,
    build_subgraph_system_prompt,
    emit_step_progress,
    emit_token_delta,
    extract_artifact_update,
    extract_last_exec_fields,
    latest_human_text,
    message_text,
    resolve_run_id,
    resolve_thread_id,
)
from .graph_hitl import build_approval_gate_node, pending_tool_calls_remaining
from .graph_memory import summarization_node, trim_for_context
from .graph_state import (
    SUBGRAPH_TOOLS,
    AssistMode,
    RouteName,
    SupervisorState,
    build_workspace_manifest,
    default_supervisor_state,
)
from .memory import MemoryStore
from .policy_guard import build_confirm_interrupt_payload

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
    "syntax", "debug", "code", "script",
)
_COURSE_KEYWORDS = (
    "course", "courses", "moodle", "deadline", "deadlines", "due", "announcement",
    "announcements", "grade", "grades", "calendar", "schedule", "study block",
    "free slot", "slides", "material", "materials", "syllabus", "sync",
    "moodle_status", "moodle_sync", "moodle_list_courses", "moodle_list_deadlines",
    "calendar_list_events", "calendar_find_free_slots", "calendar_create_study_block",
)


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


def _current_turn_seen_calls(messages: list[BaseMessage]) -> set[str]:
    last_human = -1
    last_ai_with_calls = -1
    for idx, msg in enumerate(messages):
        if isinstance(msg, HumanMessage) or getattr(msg, "type", "") == "human":
            last_human = idx
            last_ai_with_calls = -1
        elif (isinstance(msg, AIMessage) or getattr(msg, "type", "") == "ai") and getattr(msg, "tool_calls", None):
            last_ai_with_calls = idx
    end_idx = last_ai_with_calls if last_ai_with_calls > last_human else len(messages)
    seen: set[str] = set()
    for msg in messages[last_human + 1 : end_idx]:
        if isinstance(msg, AIMessage) or getattr(msg, "type", "") == "ai":
            for tc in getattr(msg, "tool_calls", None) or []:
                sig = f"{tc['name']}:{json.dumps(tc.get('args') or {}, sort_keys=True, ensure_ascii=False)}"
                seen.add(sig)
    return seen


def _resolve_turn_assist_mode(
    state: Mapping[str, Any],
    ctx: GraphNodeContext,
    *,
    prompt_text: str,
    run_id: str,
    thread_id: str,
) -> tuple[AssistMode, str]:
    default_mode: AssistMode = "do_then_teach" if ctx.config.socratic_default else "direct"
    raw_saved = ctx.memory.get_pref("assist_mode", default_mode)
    saved_mode: AssistMode = raw_saved if raw_saved in ("do_then_teach", "socratic", "direct") else default_mode

    explicit_mode = str(state.get("explicit_assist_mode") or "").strip()
    if explicit_mode in ("do_then_teach", "socratic", "direct"):
        base_mode: AssistMode = explicit_mode  # type: ignore[assignment]
    elif "explicit_assist_mode" not in state and not str(state.get("override_reason") or "").strip():
        raw_state_mode = state.get("assist_mode")
        base_mode = raw_state_mode if raw_state_mode in ("do_then_teach", "socratic", "direct") else saved_mode  # type: ignore[assignment]
    else:
        base_mode = saved_mode

    override_mode, override_reason = detect_assist_mode_override(prompt_text)
    if override_mode is not None:
        ctx.memory.add_audit(
            run_id=run_id,
            tool_name="assist_mode_override",
            risk_tier="read",
            status="overridden",
            args={
                "thread_id": thread_id,
                "saved_mode": saved_mode,
                "effective_mode": override_mode,
                "prompt": prompt_text[:200],
            },
            result={
                "override_reason": override_reason,
                "saved_mode": saved_mode,
                "effective_mode": override_mode,
            },
        )
        return override_mode, override_reason
    return base_mode, ""


def build_prepare_node(ctx: GraphNodeContext) -> Callable[[SupervisorState, RunnableConfig], dict[str, Any]]:
    def prepare_turn(state: SupervisorState, config: RunnableConfig) -> dict[str, Any]:
        run_id = resolve_run_id(state, config)
        thread_id = resolve_thread_id(state, config)
        emit_step_progress(ctx.bus, run_id=run_id, node="supervisor.prepare", label="Loading workspace context...", iter_num=0)

        prompt_text = latest_human_text(list(state.get("messages") or []))
        assist_mode, override_reason = _resolve_turn_assist_mode(
            state,
            ctx,
            prompt_text=prompt_text,
            run_id=run_id,
            thread_id=thread_id,
        )

        defaults = default_supervisor_state(thread_id=thread_id, assist_mode=assist_mode)
        updates: dict[str, Any] = {
            "run_id": run_id,
            "thread_id": thread_id,
            "assist_mode": assist_mode,
            "override_reason": override_reason,
            "tool_steps": 0,
            "critique_iter": 0,
            "blocking_fixes": [],
            "pending_approval_id": "",
            "pending_approval_request": {},
            "status": "running",
            "undoable_audits": [],
        }
        for key, val in defaults.items():
            if key not in updates and key not in state:
                updates[key] = val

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
            emit_step_progress(ctx.bus, run_id=run_id, node="supervisor.compact", label="Compacted older conversation turns", iter_num=0)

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
        run_id = resolve_run_id(state, config)
        prompt_text = latest_human_text(list(state.get("messages") or []))
        chosen: RouteName = ctx.router_fn(prompt_text, state) if ctx.router_fn is not None else classify_route(prompt_text, state)
        emit_step_progress(ctx.bus, run_id=run_id, node="supervisor.route", label=f"Routing to {chosen}...", iter_num=0)
        return {"route": chosen}

    return route_supervisor


def _make_agent_node(scope_name: RouteName, ctx: GraphNodeContext) -> Callable[[SupervisorState, RunnableConfig], dict[str, Any]]:
    def agent_node(state: SupervisorState, config: RunnableConfig) -> dict[str, Any]:
        cancel_event = (config.get("configurable") or {}).get("cancel_event")
        if cancel_event is not None and cancel_event.is_set():
            return {"status": "cancelled", "messages": [AIMessage(content="Run cancelled.")]}

        run_id = resolve_run_id(state, config)
        step_num = int(state.get("tool_steps") or 0) + 1
        critique_iter = int(state.get("critique_iter") or 0)
        label = (
            f"Revising draft (critic retry {critique_iter}/{ctx.max_critique_iters})..."
            if scope_name == "assignment" and critique_iter > 0
            else f"Reasoning ({scope_name})..."
        )
        emit_step_progress(ctx.bus, run_id=run_id, node=f"{scope_name}.agent", label=label, iter_num=step_num)

        scoped_names = [name for name in SUBGRAPH_TOOLS[scope_name] if ctx.registry.get(name) is not None]
        if scope_name == "assignment" and str(state.get("assist_mode") or "") == "socratic":
            scoped_names = [name for name in scoped_names if name not in SOCRATIC_WITHHELD_ASSIGNMENT_TOOLS]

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
        chunks = []
        for chunk in bound.stream([SystemMessage(content=sys_prompt), *trimmed]):
            if cancel_event is not None and cancel_event.is_set():
                return {"status": "cancelled", "messages": [AIMessage(content="Run cancelled.")]}
            chunks.append(chunk)
        ai_msg = accumulate_stream_chunks(chunks, bus=ctx.bus, run_id=run_id)
        return {"messages": [ai_msg]}

    return agent_node


def _make_tools_node(scope_name: RouteName, ctx: GraphNodeContext) -> Callable[[SupervisorState, RunnableConfig], dict[str, Any]]:
    allowed_set = set(SUBGRAPH_TOOLS[scope_name])

    def tools_node(state: SupervisorState, config: RunnableConfig) -> dict[str, Any]:
        run_id = resolve_run_id(state, config)
        thread_id = resolve_thread_id(state, config)
        messages = list(state.get("messages") or [])
        tool_calls = pending_tool_calls_remaining(messages)
        prior_seen = _current_turn_seen_calls(messages)
        next_step = int(state.get("tool_steps") or 0) + 1
        call_names = ", ".join(str(tc.get("name") or "") for tc in tool_calls)
        emit_step_progress(ctx.bus, run_id=run_id, node=f"{scope_name}.tools", label=f"Running {call_names}...", iter_num=next_step)

        is_socratic_assignment = scope_name == "assignment" and str(state.get("assist_mode") or "") == "socratic"
        out_messages: list[ToolMessage] = []
        active_assign_id = str(state.get("active_assign_id") or "")
        pending_approval_id = str(state.get("pending_approval_id") or "")
        pending_approval_request: dict[str, Any] = dict(state.get("pending_approval_request") or {})
        undoable = list(state.get("undoable_audits") or [])
        artifact_delta: dict[str, dict[str, Any]] = {}
        last_exec: dict[str, Any] = {}
        rubric_update: list[dict[str, Any]] | None = None
        scanned_texts: list[str] = []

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

            if is_socratic_assignment and tc_name in SOCRATIC_WITHHELD_ASSIGNMENT_TOOLS:
                payload = {"ok": False, "error": f"Tool '{tc_name}' is withheld in socratic assist_mode."}
                out_messages.append(ToolMessage(content=json.dumps(payload), tool_call_id=tc_id, name=tc_name))
                continue

            sig = f"{tc_name}:{json.dumps(tc_args, sort_keys=True, ensure_ascii=False)}"
            if sig in prior_seen:
                payload = {"ok": False, "error": f"Duplicate tool call '{tc_name}' skipped; reuse the earlier result."}
                out_messages.append(ToolMessage(content=json.dumps(payload), tool_call_id=tc_id, name=tc_name))
                continue
            prior_seen.add(sig)

            outcome = ctx.policy.execute_or_queue(
                tc_name,
                tc_args,
                run_id=run_id,
                step=next_step,
                thread_id=thread_id,
            )
            last_exec = extract_last_exec_fields(tc_name, outcome, run_id=run_id)
            data = outcome.llm_payload.get("data")
            if isinstance(data, dict) and isinstance(data.get("rubric"), list):
                rubric_update = list(data["rubric"])

            if outcome.status == "pending_approval" and outcome.approval is not None:
                apr = outcome.approval
                pending_approval_id = str(apr["id"])
                intr_payload = build_confirm_interrupt_payload(
                    apr,
                    tc_id=tc_id,
                    step=next_step,
                    thread_id=thread_id,
                    route=scope_name,
                )
                pending_approval_request = {
                    "approval_id": pending_approval_id,
                    "tc_id": tc_id,
                    "tool_name": tc_name,
                    "args": dict(apr.get("args") or tc_args),
                    "title": str(apr.get("title") or ""),
                    "summary": str(apr.get("summary") or ""),
                    "approve_label": str(apr.get("approve_label") or "Approve"),
                    "step": next_step,
                    "interrupt_payload": intr_payload,
                }
                emit_step_progress(
                    ctx.bus,
                    run_id=run_id,
                    node=f"{scope_name}.approval_gate",
                    label=f"Awaiting confirmation: {pending_approval_request['title'] or tc_name}",
                    iter_num=next_step,
                )
                break

            if outcome.undoable and outcome.audit_id:
                undoable.append(outcome.audit_id)
            artifact_delta.update(extract_artifact_update(tc_name, tc_args, outcome, run_id=run_id))

            serialized = json.dumps(outcome.llm_payload, ensure_ascii=False)
            scanned_texts.append(serialized)
            out_messages.append(ToolMessage(content=serialized, tool_call_id=tc_id, name=tc_name))

        update: dict[str, Any] = {
            "messages": out_messages,
            "tool_steps": next_step,
            "last_exec_result": last_exec,
            "active_assign_id": active_assign_id,
            "pending_approval_id": pending_approval_id,
            "pending_approval_request": pending_approval_request,
            "undoable_audits": undoable,
        }
        if artifact_delta:
            update["artifacts"] = artifact_delta
        if rubric_update is not None:
            update["rubric_items"] = rubric_update

        if scope_name == "assignment" and scanned_texts:
            merged_state = {**state, **update}
            pol_update = apply_policy_advisory_if_detected(
                merged_state,
                ctx,
                run_id=run_id,
                thread_id=thread_id,
                extra_texts=scanned_texts,
            )
            update.update(pol_update)
        return update

    return tools_node


def _make_wrapup_node(scope_name: RouteName, ctx: GraphNodeContext) -> Callable[[SupervisorState, RunnableConfig], dict[str, Any]]:
    def wrapup_node(state: SupervisorState, config: RunnableConfig) -> dict[str, Any]:
        run_id = resolve_run_id(state, config)
        emit_step_progress(
            ctx.bus,
            run_id=run_id,
            node=f"{scope_name}.wrapup",
            label=f"Reached tool step budget ({ctx.max_tool_steps})",
            iter_num=int(state.get("tool_steps") or 0),
        )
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
            ai_msg = accumulate_stream_chunks(chunks, bus=ctx.bus, run_id=run_id)
        except Exception:
            summary = str((state.get("last_exec_result") or {}).get("summary") or "")
            fallback_txt = f"Stopped at tool step budget ({ctx.max_tool_steps} steps)." + (f" Last result: {summary}" if summary else "")
            emit_token_delta(ctx.bus, run_id=run_id, text=fallback_txt)
            ai_msg = AIMessage(content=fallback_txt)
        return {"messages": [*removals, ai_msg], "status": "max_steps"}

    return wrapup_node


def _make_route_after_agent(ctx: GraphNodeContext) -> Callable[[SupervisorState], str]:
    def route_after_agent(state: SupervisorState) -> str:
        if state.get("status") == "cancelled":
            return "end"
        messages = state.get("messages") or []
        last = messages[-1] if messages else None
        has_calls = bool(getattr(last, "tool_calls", None))
        if not has_calls:
            return "end"
        if int(state.get("tool_steps") or 0) >= ctx.max_tool_steps:
            return "wrapup"
        return "tools"

    return route_after_agent


def _route_after_tools(state: SupervisorState) -> str:
    return "approval_gate" if str(state.get("pending_approval_id") or "").strip() else "agent"


def _route_after_approval_gate(state: SupervisorState) -> str:
    if pending_tool_calls_remaining(list(state.get("messages") or [])):
        return "tools"
    return "agent"


def build_scoped_subgraph(scope_name: RouteName, ctx: GraphNodeContext) -> CompiledStateGraph:
    """Build a tool-scoped ReAct subgraph (`course`, `assignment`, or `lecture`)."""
    if scope_name == "assignment":
        return build_assignment_subgraph(ctx)

    builder = StateGraph(SupervisorState)
    builder.add_node("agent", _make_agent_node(scope_name, ctx))
    builder.add_node("tools", _make_tools_node(scope_name, ctx))
    builder.add_node("approval_gate", build_approval_gate_node(scope_name, ctx))
    builder.add_node("wrapup", _make_wrapup_node(scope_name, ctx))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", _make_route_after_agent(ctx), {"tools": "tools", "wrapup": "wrapup", "end": END})
    builder.add_conditional_edges("tools", _route_after_tools, {"approval_gate": "approval_gate", "agent": "agent"})
    builder.add_conditional_edges("approval_gate", _route_after_approval_gate, {"tools": "tools", "agent": "agent"})
    builder.add_edge("wrapup", END)
    return builder.compile()


def build_assignment_subgraph(ctx: GraphNodeContext) -> CompiledStateGraph:
    """Build Assignment subgraph: policy_scanner -> executor <-> tools <-> approval_gate -> rubric_critic -> socratic_debrief."""
    def route_after_critic(state: SupervisorState) -> str:
        messages = state.get("messages") or []
        last = messages[-1] if messages else None
        if isinstance(last, HumanMessage) and message_text(last).startswith("[Rubric Critic — Retry "):
            return "retry"
        if should_run_socratic_debrief(state):
            return "debrief"
        return "end"

    def route_after_assign_agent(state: SupervisorState) -> str:
        if state.get("status") == "cancelled":
            return "cancelled"
        return _make_route_after_agent(ctx)(state)

    builder = StateGraph(SupervisorState)
    builder.add_node("policy_scanner", build_policy_scanner_node(ctx))
    builder.add_node("agent", _make_agent_node("assignment", ctx))
    builder.add_node("tools", _make_tools_node("assignment", ctx))
    builder.add_node("approval_gate", build_approval_gate_node("assignment", ctx))
    builder.add_node("wrapup", _make_wrapup_node("assignment", ctx))
    builder.add_node("rubric_critic", build_rubric_critic_node(ctx))
    builder.add_node("socratic_debrief", build_socratic_debrief_node(ctx))

    builder.add_edge(START, "policy_scanner")
    builder.add_edge("policy_scanner", "agent")
    builder.add_conditional_edges(
        "agent",
        route_after_assign_agent,
        {"tools": "tools", "wrapup": "wrapup", "end": "rubric_critic", "cancelled": END},
    )
    builder.add_conditional_edges("tools", _route_after_tools, {"approval_gate": "approval_gate", "agent": "agent"})
    builder.add_conditional_edges("approval_gate", _route_after_approval_gate, {"tools": "tools", "agent": "agent"})
    builder.add_edge("wrapup", END)
    builder.add_conditional_edges(
        "rubric_critic",
        route_after_critic,
        {"retry": "agent", "debrief": "socratic_debrief", "end": END},
    )
    builder.add_edge("socratic_debrief", END)
    return builder.compile()


__all__ = [
    "GraphNodeContext",
    "build_assignment_subgraph",
    "build_prepare_node",
    "build_route_node",
    "build_scoped_subgraph",
    "classify_route",
]
