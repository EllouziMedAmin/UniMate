"""Modular assignment subgraph nodes: Policy Advisory (Option C), Rubric Critic & Socratic Debrief."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from .assignment_debrief import (
    build_socratic_debrief_node,
    extract_citations_from_context,
    should_run_socratic_debrief,
)
from .events import EventType
from .graph_common import (
    GraphNodeContext,
    current_turn_messages,
    emit_step_progress,
    message_text,
    resolve_run_id,
    resolve_thread_id,
)
from .graph_state import AssistMode, SupervisorState, build_workspace_manifest

SOCRATIC_WITHHELD_ASSIGNMENT_TOOLS: frozenset[str] = frozenset(
    {
        "moodle_submit_draft",
        "notes_save",
        "deadline_upsert",
        "sandbox_execute",
        "workspace_file_op",
        "report_build_document",
        "rubric_manage",
    }
)

_NON_BLOCKING_EXEC_TOOLS: frozenset[str] = frozenset(
    {
        "moodle_list_deadlines",
        "moodle_get_assignment_details",
        "moodle_list_materials",
        "moodle_download_material",
        "document_read_pages",
        "course_search",
    }
)

_MODE_OVERRIDE_PROMPT = (
    "You classify whether a student message explicitly requests a different tutoring mode for THIS turn only.\n"
    "Respond ONLY with valid JSON: "
    '{"assist_mode": "" | "socratic" | "direct", "reason": "<short reason>"}.\n'
    '- "socratic": student asks for quiz-only, hints-only, or explicitly asks not to write code/answers.\n'
    '- "direct": student explicitly asks for a direct answer/fix without Socratic debrief or explanation.\n'
    '- "": no explicit mode override requested.'
)

_POLICY_SCAN_PROMPT = (
    "You are an academic integrity policy scanner. Inspect the assignment/course text and decide whether "
    "the instructor restricts or forbids using AI / generative AI / LLMs / ChatGPT / Copilot.\n"
    "Respond ONLY with valid JSON: "
    '{"ai_restricted": true | false, "snippet": "<exact short quote if restricted, else empty>"}.'
)


def _parse_json_object(raw: str) -> Optional[dict[str, Any]]:
    txt = (raw or "").strip()
    if not txt:
        return None
    try:
        obj = json.loads(txt)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", txt, re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def detect_assist_mode_override(
    user_text: str,
    chat_model: Any = None,
) -> tuple[Optional[AssistMode], str]:
    """Use the LLM to detect explicit per-turn assist_mode overrides without altering saved prefs."""
    text = (user_text or "").strip()
    if not text or chat_model is None:
        return None, ""
    try:
        bound = chat_model.bind_tools([], tool_choice="none") if hasattr(chat_model, "bind_tools") else chat_model
        resp = bound.invoke([SystemMessage(content=_MODE_OVERRIDE_PROMPT), HumanMessage(content=text[:1200])])
        parsed = _parse_json_object(message_text(resp))
    except Exception:
        return None, ""
    if not parsed:
        return None, ""
    mode = str(parsed.get("assist_mode") or "").strip().lower()
    if mode in ("socratic", "direct"):
        reason = str(parsed.get("reason") or f"LLM detected {mode} mode request.").strip()
        return mode, reason  # type: ignore[return-value]
    return None, ""


def scan_assignment_policy(text: str, chat_model: Any = None) -> str:
    """Use the LLM to inspect brief/document text for AI-restriction clauses (Option C)."""
    raw = (text or "").strip()
    if not raw or chat_model is None:
        return ""
    try:
        bound = chat_model.bind_tools([], tool_choice="none") if hasattr(chat_model, "bind_tools") else chat_model
        resp = bound.invoke([SystemMessage(content=_POLICY_SCAN_PROMPT), HumanMessage(content=raw[:6000])])
        parsed = _parse_json_object(message_text(resp))
    except Exception:
        return ""
    if not parsed or not parsed.get("ai_restricted"):
        return ""
    snippet = " ".join(str(parsed.get("snippet") or "").split()).strip(" .,:;")
    if snippet:
        return (
            f"Academic policy advisory (Option C): Brief mentions '{snippet}'. "
            "Continuing full execution; verify instructor guidelines before submitting."
        )
    return (
        "Academic policy advisory (Option C): Instructor text indicates AI use restrictions. "
        "Continuing full execution; verify instructor guidelines before submitting."
    )


def _extract_readable_text(raw: str) -> str:
    txt = (raw or "").strip()
    if not txt.startswith("{"):
        return txt
    try:
        obj = json.loads(txt)
    except json.JSONDecodeError:
        return txt
    chunks: list[str] = []

    def _walk(val: Any) -> None:
        if isinstance(val, str):
            s = val.strip()
            if s:
                chunks.append(s)
        elif isinstance(val, Mapping):
            for v in val.values():
                _walk(v)
        elif isinstance(val, list):
            for v in val:
                _walk(v)

    _walk(obj)
    return "\n".join(chunks)


def _gather_brief_texts(state: Mapping[str, Any], ctx: GraphNodeContext, extra_texts: list[str] | None = None) -> tuple[str, str]:
    """Collect candidate assignment brief strings and title from state, tools, and MemoryStore."""
    parts: list[str] = []
    if extra_texts:
        parts.extend(_extract_readable_text(t) for t in extra_texts if t)

    turn_msgs = current_turn_messages(list(state.get("messages") or []))
    for msg in turn_msgs:
        if isinstance(msg, (HumanMessage, ToolMessage)) or getattr(msg, "type", "") in ("human", "tool"):
            txt = _extract_readable_text(message_text(msg))
            if txt:
                parts.append(txt)

    active_assign_id = str(state.get("active_assign_id") or "").strip()
    active_course = str(state.get("active_course") or "").strip()
    assign_title = ""

    if active_assign_id:
        for key in (active_assign_id, f"mdl_a_{active_assign_id}"):
            dl = ctx.memory.get_deadline(key)
            if dl:
                assign_title = str(dl.get("title") or assign_title)
                if dl.get("notes"):
                    parts.append(str(dl["notes"]))
                break

    if active_course or not active_assign_id:
        for dl in ctx.memory.list_deadlines(course_code=active_course, include_done=True)[:6]:
            if not assign_title and dl.get("title"):
                assign_title = str(dl["title"])
            if dl.get("notes"):
                parts.append(str(dl["notes"]))

    return "\n".join(parts), assign_title


def apply_policy_advisory_if_detected(
    state: Mapping[str, Any],
    ctx: GraphNodeContext,
    *,
    run_id: str,
    thread_id: str,
    extra_texts: list[str] | None = None,
) -> dict[str, Any]:
    """Run Option C detection, persist onto `submissions`, emit `POLICY_ADVISORY`, and log audit."""
    if str(state.get("policy_advisory_run_id") or "") == run_id and str(state.get("policy_warning") or "").strip():
        return {}

    combined_text, assign_title = _gather_brief_texts(state, ctx, extra_texts=extra_texts)
    warning = scan_assignment_policy(combined_text, chat_model=ctx.chat_model)
    if not warning:
        existing = str(state.get("policy_warning") or "").strip()
        if not existing:
            sub = ctx.memory.get_submission(course_code=str(state.get("active_course") or ""))
            if sub and str(sub.get("policy_warning") or "").strip():
                existing = str(sub["policy_warning"]).strip()
                return {"policy_warning": existing}
        return {}

    already_emitted = str(state.get("policy_advisory_run_id") or "") == run_id
    active_course = str(state.get("active_course") or "").strip()
    active_assign_id = str(state.get("active_assign_id") or "").strip()

    updates: dict[str, Any] = {
        "policy_warning": warning,
        "policy_advisory_run_id": run_id,
    }

    if not already_emitted:
        ctx.memory.upsert_submission_policy_warning(
            policy_warning=warning,
            thread_id=thread_id,
            course_code=active_course,
            assignment_title=assign_title,
        )
        ctx.memory.add_audit(
            run_id=run_id,
            tool_name="policy_scanner",
            risk_tier="read",
            status="advisory",
            args={
                "thread_id": thread_id,
                "course_code": active_course,
                "assign_id": active_assign_id,
                "option": "C",
            },
            result={"policy_warning": warning, "execution_blocked": False},
        )
        if ctx.bus is not None:
            ctx.bus.publish(
                EventType.POLICY_ADVISORY,
                run_id=run_id,
                assign_id=active_assign_id,
                course_code=active_course,
                warning=warning,
            )
        emit_step_progress(
            ctx.bus,
            run_id=run_id,
            node="assignment.policy_scanner",
            label="Policy advisory recorded (Option C); continuing execution",
            iter_num=0,
        )
        updates["workspace_manifest"] = build_workspace_manifest(
            ctx.memory,
            thread_id=thread_id,
            active_course=active_course,
            active_assign_id=active_assign_id,
            policy_warning=warning,
            state_artifacts=state.get("artifacts"),
            state_rubric=state.get("rubric_items"),
        )
    return updates


def build_policy_scanner_node(ctx: GraphNodeContext) -> Callable[[SupervisorState, RunnableConfig], dict[str, Any]]:
    """Create the Option C `policy_scanner` entry node for the assignment subgraph."""

    def policy_scanner(state: SupervisorState, config: RunnableConfig) -> dict[str, Any]:
        run_id = resolve_run_id(state, config)
        thread_id = resolve_thread_id(state, config)
        emit_step_progress(
            ctx.bus,
            run_id=run_id,
            node="assignment.policy_scanner",
            label="Scanning assignment policy...",
            iter_num=0,
        )
        return apply_policy_advisory_if_detected(state, ctx, run_id=run_id, thread_id=thread_id)

    return policy_scanner


def evaluate_rubric_critic(
    state: SupervisorState,
    ctx: GraphNodeContext,
) -> tuple[bool, list[str], list[dict[str, Any]]]:
    """Evaluate rubric completion and execution outcomes without blocking `socratic` mode."""
    rubric: list[dict[str, Any]] = [dict(r) for r in (state.get("rubric_items") or []) if isinstance(r, Mapping)]
    if not rubric:
        sub = ctx.memory.get_submission(course_code=str(state.get("active_course") or ""))
        if sub and sub.get("rubric"):
            rubric = [dict(r) for r in sub["rubric"] if isinstance(r, Mapping)]

    if str(state.get("assist_mode") or "") == "socratic":
        return True, [], rubric

    if ctx.critic_fn is not None:
        custom = ctx.critic_fn(state)
        passed = bool(custom.get("passed", True))
        fixes = [str(x).strip() for x in (custom.get("blocking_fixes") or []) if str(x).strip()]
        custom_rubric = list(custom.get("rubric_items") or rubric)
        return passed, fixes, custom_rubric

    fixes: list[str] = []
    for idx, item in enumerate(rubric, start=1):
        label = str(item.get("label") or item.get("criterion") or item.get("id") or f"Criterion {idx}")
        status = str(item.get("status") or "").strip().lower()
        passed_flag = item.get("passed")
        if status == "needs_local_run":
            continue
        if passed_flag is False or status in ("failed", "fail", "missing", "pending", "incomplete"):
            fix_hint = str(item.get("fix") or item.get("feedback") or "").strip()
            fixes.append(fix_hint or f"Complete rubric item '{label}' (status={status or 'failed'}).")

    last_exec = dict(state.get("last_exec_result") or {})
    exec_run_id = str(last_exec.get("run_id") or "")
    cur_run_id = str(state.get("run_id") or "")
    exec_status = str(last_exec.get("status") or "")
    if last_exec and exec_status != "rejected" and (not exec_run_id or not cur_run_id or exec_run_id == cur_run_id):
        exec_tool = str(last_exec.get("tool") or "")
        explicit_fixes = [str(f).strip() for f in (last_exec.get("blocking_fixes") or []) if str(f).strip()]
        fixes.extend(f for f in explicit_fixes if f not in fixes)

        has_nonzero_exit = "exit_code" in last_exec and last_exec.get("exit_code") not in (0, None)
        timed_out = bool(last_exec.get("timed_out"))
        exec_failed_flag = last_exec.get("passed") is False
        exec_error = (
            exec_tool not in _NON_BLOCKING_EXEC_TOOLS
            and (last_exec.get("ok") is False or str(last_exec.get("status") or "") == "error")
        )
        if has_nonzero_exit or timed_out or exec_failed_flag or exec_error:
            err_detail = str(
                last_exec.get("error")
                or last_exec.get("stderr")
                or last_exec.get("summary")
                or "Execution check failed."
            ).strip()
            if err_detail and err_detail not in fixes:
                fixes.append(f"Fix execution failure ({exec_tool or 'executor'}): {err_detail}")

    return len(fixes) == 0, fixes, rubric


def build_rubric_critic_node(ctx: GraphNodeContext) -> Callable[[SupervisorState, RunnableConfig], dict[str, Any]]:
    """Create the bounded `rubric_critic` node capped at `ctx.max_critique_iters` (2)."""

    def rubric_critic(state: SupervisorState, config: RunnableConfig) -> dict[str, Any]:
        run_id = resolve_run_id(state, config)
        current_iter = int(state.get("critique_iter") or 0)
        cap = max(1, int(ctx.max_critique_iters))

        emit_step_progress(
            ctx.bus,
            run_id=run_id,
            node="assignment.rubric_critic",
            label="Checking Rubric...",
            iter_num=current_iter,
        )
        passed, fixes, rubric = evaluate_rubric_critic(state, ctx)

        if (rubric or fixes) and ctx.bus is not None:
            ctx.bus.publish(
                EventType.RUBRIC_UPDATED,
                run_id=run_id,
                assign_id=str(state.get("active_assign_id") or ""),
                rubric=rubric,
                passed=passed,
                critique_iter=current_iter,
                blocking_fixes=fixes,
            )

        if passed:
            return {"blocking_fixes": [], "rubric_items": rubric}

        if current_iter < cap:
            next_iter = current_iter + 1
            emit_step_progress(
                ctx.bus,
                run_id=run_id,
                node="assignment.rubric_critic",
                label=f"Rubric check failed (retry {next_iter}/{cap})",
                iter_num=next_iter,
            )
            ctx.memory.add_audit(
                run_id=run_id,
                tool_name="rubric_critic",
                risk_tier="read",
                status="retry",
                args={"critique_iter": next_iter, "max_critique_iters": cap},
                result={"passed": False, "blocking_fixes": fixes},
            )
            fixes_bullets = "\n".join(f"- {f}" for f in fixes)
            retry_msg = HumanMessage(
                content=(
                    f"[Rubric Critic — Retry {next_iter}/{cap}] Resolve these blocking fixes before finishing:\n"
                    f"{fixes_bullets}"
                )
            )
            return {
                "critique_iter": next_iter,
                "blocking_fixes": fixes,
                "rubric_items": rubric,
                "messages": [retry_msg],
            }

        emit_step_progress(
            ctx.bus,
            run_id=run_id,
            node="assignment.rubric_critic",
            label=f"Rubric critic cap reached ({current_iter}/{cap}); terminating",
            iter_num=current_iter,
        )
        ctx.memory.add_audit(
            run_id=run_id,
            tool_name="rubric_critic",
            risk_tier="read",
            status="max_critique_iters",
            args={"critique_iter": current_iter, "max_critique_iters": cap},
            result={"passed": False, "blocking_fixes": fixes, "terminated": True},
        )
        return {
            "critique_iter": current_iter,
            "blocking_fixes": fixes,
            "rubric_items": rubric,
        }

    return rubric_critic


__all__ = [
    "SOCRATIC_WITHHELD_ASSIGNMENT_TOOLS",
    "apply_policy_advisory_if_detected",
    "build_policy_scanner_node",
    "build_rubric_critic_node",
    "build_socratic_debrief_node",
    "detect_assist_mode_override",
    "evaluate_rubric_critic",
    "extract_citations_from_context",
    "scan_assignment_policy",
    "should_run_socratic_debrief",
]
