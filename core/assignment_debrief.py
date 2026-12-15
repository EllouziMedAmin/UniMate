"""Socratic Debrief terminal node and citation extraction for Assignment subgraph."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from .graph_common import (
    GraphNodeContext,
    accumulate_stream_chunks,
    current_turn_messages,
    emit_step_progress,
    emit_token_delta,
    latest_human_text,
    message_text,
    resolve_run_id,
)
from .graph_memory import trim_for_context
from .graph_state import SupervisorState


_NON_ASSIGNMENT_TOOLS = frozenset({
    "career_workspace_op",
    "web_search",
    "web_fetch_page",
    "email_draft",
    "paste_to_active_window",
    "local_file_access",
    "memory_remember",
    "memory_forget",
})


def should_run_socratic_debrief(state: SupervisorState) -> bool:
    """Return True when `do_then_teach` assignment execution should finish with `socratic_debrief`."""
    if str(state.get("pending_approval_id") or "").strip():
        return False
    if str(state.get("assist_mode") or "do_then_teach") != "do_then_teach":
        return False

    turn_tools: set[str] = set()
    for msg in current_turn_messages(list(state.get("messages") or [])):
        for tc in getattr(msg, "tool_calls", None) or ():
            name = str(tc.get("name") or "").strip() if isinstance(tc, Mapping) else str(getattr(tc, "name", "") or "").strip()
            if name:
                turn_tools.add(name)
        tname = str(getattr(msg, "name", "") or "").strip()
        if tname and (isinstance(msg, ToolMessage) or getattr(msg, "type", "") == "tool"):
            turn_tools.add(tname)
    if (
        turn_tools
        and turn_tools <= _NON_ASSIGNMENT_TOOLS
        and not str(state.get("active_assign_id") or "").strip()
        and not state.get("rubric_items")
    ):
        return False

    cur_run_id = str(state.get("run_id") or "")
    last_exec = state.get("last_exec_result") or {}
    exec_run_id = str(last_exec.get("run_id") or "") if isinstance(last_exec, Mapping) else ""
    has_current_exec = bool(last_exec) and (not exec_run_id or not cur_run_id or exec_run_id == cur_run_id)
    artifacts = state.get("artifacts") or {}
    has_current_artifact = isinstance(artifacts, Mapping) and any(
        isinstance(meta, Mapping) and (not meta.get("run_id") or not cur_run_id or str(meta.get("run_id")) == cur_run_id)
        for meta in artifacts.values()
    )
    return bool(
        has_current_artifact
        or state.get("rubric_items")
        or has_current_exec
        or int(state.get("tool_steps") or 0) > 0
    )


def extract_citations_from_context(state: Mapping[str, Any], ctx: GraphNodeContext) -> list[str]:
    """Collect `[Course · File · Page/Timestamp]` citations from tool outputs or MemoryStore."""
    citations: list[str] = []
    seen: set[str] = set()

    def _add(cite: str) -> None:
        clean = cite.strip()
        if clean and clean not in seen:
            seen.add(clean)
            citations.append(clean)

    course = str(state.get("active_course") or "").strip() or "Course"
    for msg in current_turn_messages(list(state.get("messages") or [])):
        if not (isinstance(msg, ToolMessage) or getattr(msg, "type", "") == "tool"):
            continue
        raw = message_text(msg).strip()
        if not raw.startswith("{"):
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        data = payload.get("data")
        if not isinstance(data, dict):
            continue
        for hit in data.get("hits") or ():
            if isinstance(hit, dict) and hit.get("citation"):
                _add(str(hit["citation"]))
        fname = str(data.get("filename") or "").strip()
        pages = data.get("pages") or ()
        if fname and isinstance(pages, list) and pages:
            first_loc = str((pages[0] or {}).get("locator") or "p.1")
            _add(f"[{course} · {fname} · {first_loc}]")
        note_obj = data.get("note")
        if isinstance(note_obj, dict) and note_obj.get("title"):
            n_cc = str(note_obj.get("course_code") or course)
            _add(f"[{n_cc} · {note_obj['title']} · Note]")

    if not citations:
        query = latest_human_text(list(state.get("messages") or []))
        if query:
            hits = ctx.memory.search_chunks(query, course_code=str(state.get("active_course") or ""), limit=2)
            for h in hits:
                _add(f"[{h['course_code'] or course} · {h['title']} · {h['locator'] or 'p.1'}]")

    if not citations:
        artifacts = state.get("artifacts") or {}
        if isinstance(artifacts, Mapping) and artifacts:
            first_key = str(next(iter(artifacts.keys())))
            _add(f"[{course} · {first_key} · Artifact]")
        else:
            assign_id = str(state.get("active_assign_id") or "").strip() or "Assignment Brief"
            _add(f"[{course} · {assign_id} · Brief]")

    return citations[:4]


def _format_debrief_fallback_sections(
    *,
    existing_text: str,
    state: Mapping[str, Any],
    citations: list[str],
) -> str:
    """Ensure the Socratic debrief always contains verified artifacts, citations, and 1-2 questions."""
    artifacts = state.get("artifacts") or {}
    rubric = state.get("rubric_items") or []
    last_exec = state.get("last_exec_result") or {}
    fixes = [str(f).strip() for f in (state.get("blocking_fixes") or []) if str(f).strip()]
    policy_warning = str(state.get("policy_warning") or "").strip()
    course = str(state.get("active_course") or "").strip() or "this assignment"

    missing_sections: list[str] = []
    has_citation = bool(re.search(r"\[[^\]]+\s·\s[^\]]+\]", existing_text))
    has_question = "?" in existing_text

    if not existing_text or (not has_citation and not has_question):
        art_parts: list[str] = []
        if isinstance(artifacts, Mapping) and artifacts:
            for key, meta in list(artifacts.items())[:5]:
                st = str(meta.get("status") or "verified") if isinstance(meta, Mapping) else "verified"
                art_parts.append(f"`{key}` ({st})")
        if last_exec.get("summary"):
            art_parts.append(str(last_exec["summary"]))
        if rubric:
            passed_cnt = sum(
                1
                for r in rubric
                if isinstance(r, Mapping) and (r.get("passed") is True or str(r.get("status") or "").lower() == "passed")
            )
            art_parts.append(f"Rubric: {passed_cnt}/{len(rubric)} passed")
        if fixes:
            art_parts.append(f"Remaining fixes: {'; '.join(fixes[:3])}")
        if policy_warning:
            art_parts.append(f"Policy note: {policy_warning}")
        summary_line = "; ".join(art_parts) if art_parts else "Completed assignment inspection."
        missing_sections.append(f"**Verified Artifact Summary:** {summary_line}")

    if not has_citation:
        cite_str = ", ".join(citations)
        missing_sections.append(
            f"**Conceptual Walkthrough:** Reviewed the core requirements and implementation grounded in {cite_str}."
        )

    if not has_question:
        missing_sections.append(
            f"**Socratic Check:**\n"
            f"1. Why does the approach chosen for {course} satisfy the core rubric constraints?\n"
            f"2. Which assumption or edge case would break this result first if the input distribution changed?"
        )

    return "\n\n".join(missing_sections)


def build_socratic_debrief_node(ctx: GraphNodeContext) -> Callable[[SupervisorState, RunnableConfig], dict[str, Any]]:
    """Create the `socratic_debrief` terminal node for `do_then_teach` runs."""

    def socratic_debrief(state: SupervisorState, config: RunnableConfig) -> dict[str, Any]:
        run_id = resolve_run_id(state, config)
        emit_step_progress(
            ctx.bus,
            run_id=run_id,
            node="assignment.socratic_debrief",
            label="Wrapping up...",
            iter_num=int(state.get("critique_iter") or 0),
        )

        citations = extract_citations_from_context(state, ctx)
        raw_artifacts = state.get("artifacts") or {}
        if isinstance(raw_artifacts, Mapping) and run_id:
            artifacts = {
                k: v
                for k, v in raw_artifacts.items()
                if not isinstance(v, Mapping) or not str(v.get("run_id") or "").strip() or str(v.get("run_id")) == run_id
            }
        else:
            artifacts = raw_artifacts
        rubric = state.get("rubric_items") or []
        fixes = [str(f).strip() for f in (state.get("blocking_fixes") or []) if str(f).strip()]
        last_exec = state.get("last_exec_result") or {}
        exec_run_id = str(last_exec.get("run_id") or "") if isinstance(last_exec, Mapping) else ""
        if isinstance(last_exec, Mapping) and run_id and exec_run_id and exec_run_id != run_id:
            last_exec = {}

        manifest = str(state.get("workspace_manifest") or "").strip()
        running_summary = str(state.get("running_summary") or "").strip()
        fixes_line = f"unresolved_fixes={json.dumps(fixes, ensure_ascii=False)}, " if fixes else ""
        debrief_sys_parts = [
            "You are UniMate's Socratic Debrief coach (`do_then_teach` mode).\n"
            "Produce a concise 3-part closing debrief:\n"
            "1. **Verified Artifact Summary**: summarize only files/outputs created or verified in THIS turn using short filenames (not long folder paths). Never mention raw internal tool names or print 'Unresolved Critic Fixes: None'.\n"
            "2. **Conceptual Walkthrough**: explain the reasoning briefly using exact [Course · File · Page/Timestamp] citations.\n"
            "3. **Socratic Check**: ask 1-2 targeted check-for-understanding questions.\n"
            f"Verified context: artifacts={json.dumps(artifacts, ensure_ascii=False)}, "
            f"last_exec_result={json.dumps(last_exec, ensure_ascii=False)}, "
            f"rubric_items={json.dumps(rubric, ensure_ascii=False)}, "
            f"{fixes_line}"
            f"available_citations={json.dumps(citations, ensure_ascii=False)}."
        ]
        if manifest:
            debrief_sys_parts.append(manifest)
        if running_summary:
            debrief_sys_parts.append(f"<conversation_summary>\n{running_summary}\n</conversation_summary>")
        debrief_sys = "\n\n".join(debrief_sys_parts)

        trimmed = trim_for_context(list(state.get("messages") or []))
        debrief_prompt = HumanMessage(
            content=(
                "Provide the 3-part Socratic debrief now: (a) Verified Artifact Summary, "
                "(b) Conceptual Walkthrough with [Course · File · Page/Timestamp] citations, "
                "and (c) 1-2 Socratic check questions."
            )
        )
        chunks = list(
            ctx.chat_model.bind_tools([], tool_choice="none").stream(
                [SystemMessage(content=debrief_sys), *trimmed, debrief_prompt]
            )
        )
        ai_msg = accumulate_stream_chunks(chunks, bus=ctx.bus, run_id=run_id)
        raw_text = message_text(ai_msg).strip()
        addition = _format_debrief_fallback_sections(
            existing_text=raw_text,
            state=state,
            citations=citations,
        )
        if addition:
            prefix = "\n\n" if raw_text else ""
            delta = f"{prefix}{addition}"
            emit_token_delta(ctx.bus, run_id=run_id, text=delta)
            ai_msg = AIMessage(
                content=f"{raw_text}{delta}".strip(),
                additional_kwargs=dict(getattr(ai_msg, "additional_kwargs", None) or {}),
                response_metadata=dict(getattr(ai_msg, "response_metadata", None) or {}),
            )

        return {"messages": [ai_msg]}

    return socratic_debrief


__all__ = [
    "build_socratic_debrief_node",
    "extract_citations_from_context",
    "should_run_socratic_debrief",
]
