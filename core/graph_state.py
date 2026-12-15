"""Shared LangGraph SupervisorState, subgraph tool scopes, and <workspace_manifest> builder."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from typing import Annotated, Any, Literal, Optional

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import NotRequired, TypedDict

from .memory import MemoryStore

RouteName = Literal["course", "assignment", "lecture"]
AssistMode = Literal["do_then_teach", "socratic", "direct"]

DEFAULT_RECURSION_LIMIT = 44
DEFAULT_MAX_TOOL_STEPS = 14
DEFAULT_MAX_CRITIQUE_ITERS = 2

SUBGRAPH_TOOLS: dict[RouteName, tuple[str, ...]] = {
    "course": (
        "moodle_status",
        "moodle_sync",
        "moodle_list_courses",
        "moodle_list_deadlines",
        "moodle_get_announcements",
        "moodle_get_grades",
        "moodle_list_messages",
        "moodle_get_discussion_posts",
        "moodle_send_message",
        "moodle_post_forum_reply",
        "moodle_get_notifications",
        "moodle_list_quizzes",
        "moodle_get_quiz_attempts",
        "moodle_list_participants",
        "moodle_get_completion_status",
        "course_search",
        "calendar_list_events",
        "calendar_find_free_slots",
        "calendar_create_study_block",
        "today_agenda",
        "weekly_review",
        "timetable_list",
        "timetable_add_class",
        "timetable_remove_class",
        "timetable_import",
        "study_plan_suggest",
        "study_plan_apply",
        "preferences_list",
        "preference_set",
        "notes_save",
        "notes_list",
        "email_draft",
        "screen_snip_analyze",
        "web_search",
        "web_fetch_page",
        "career_workspace_op",
        "paste_to_active_window",
        "report_build_document",
        "style_calibrate_text",
        "local_file_access",
        "memory_remember",
        "memory_forget",
        "lecture_list",
        "lecture_get_transcript",
        "flashcards_save",
    ),
    "assignment": (
        "moodle_status",
        "moodle_list_deadlines",
        "moodle_get_assignment_details",
        "moodle_list_materials",
        "moodle_download_material",
        "moodle_list_quizzes",
        "moodle_get_quiz_attempts",
        "moodle_get_completion_status",
        "document_read_pages",
        "course_search",
        "calendar_list_events",
        "deadline_upsert",
        "notes_save",
        "notes_list",
        "email_draft",
        "screen_snip_analyze",
        "web_search",
        "web_fetch_page",
        "career_workspace_op",
        "paste_to_active_window",
        "workspace_file_op",
        "sandbox_execute",
        "rubric_manage",
        "report_build_document",
        "style_calibrate_text",
        "local_file_access",
        "memory_remember",
        "memory_forget",
        "moodle_submit_draft",
    ),
    "lecture": (
        "lecture_start",
        "lecture_stop",
        "lecture_status",
        "lecture_bookmark",
        "lecture_list",
        "lecture_get_transcript",
        "flashcards_save",
        "notes_list",
        "notes_save",
        "course_search",
        "email_draft",
        "screen_snip_analyze",
        "web_search",
        "paste_to_active_window",
        "moodle_list_deadlines",
        "calendar_list_events",
        "moodle_status",
        "memory_remember",
        "memory_forget",
    ),
}


def _merge_dict(
    left: dict[str, dict[str, Any]] | None,
    right: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """Reducer that shallow-merges artifact metadata dictionaries non-destructively."""
    merged: dict[str, dict[str, Any]] = {}
    if isinstance(left, dict):
        for k, v in left.items():
            merged[k] = dict(v) if isinstance(v, dict) else {"value": v}
    if isinstance(right, dict):
        for k, v in right.items():
            if isinstance(v, dict) and isinstance(merged.get(k), dict):
                merged[k] = {**merged[k], **v}
            elif isinstance(v, dict):
                merged[k] = dict(v)
            else:
                merged[k] = {"value": v}
    return merged


class SupervisorState(TypedDict):
    """Canonical SPEC-01 state contract persisted in SqliteSaver."""

    messages: Annotated[list[AnyMessage], add_messages]
    running_summary: str
    thread_id: str
    assist_mode: AssistMode
    active_course: str
    active_assign_id: str
    policy_warning: str
    rubric_items: list[dict[str, Any]]
    artifacts: Annotated[dict[str, dict[str, Any]], _merge_dict]
    last_exec_result: dict[str, Any]
    critique_iter: int
    blocking_fixes: list[str]
    pending_approval_id: str

    # Internal orchestration metadata (optional in caller inputs)
    route: NotRequired[RouteName]
    tool_steps: NotRequired[int]
    run_id: NotRequired[str]
    status: NotRequired[str]
    workspace_manifest: NotRequired[str]
    override_reason: NotRequired[str]
    undoable_audits: NotRequired[list[str]]
    explicit_assist_mode: NotRequired[str]
    policy_advisory_run_id: NotRequired[str]
    pending_approval_request: NotRequired[dict[str, Any]]


def default_supervisor_state(
    *,
    thread_id: str = "default",
    assist_mode: AssistMode = "do_then_teach",
) -> dict[str, Any]:
    """Return baseline default values for uninitialized SupervisorState fields."""
    return {
        "running_summary": "",
        "thread_id": thread_id,
        "assist_mode": assist_mode,
        "active_course": "",
        "active_assign_id": "",
        "policy_warning": "",
        "rubric_items": [],
        "artifacts": {},
        "last_exec_result": {},
        "critique_iter": 0,
        "blocking_fixes": [],
        "pending_approval_id": "",
        "pending_approval_request": {},
        "tool_steps": 0,
        "status": "",
        "override_reason": "",
        "undoable_audits": [],
    }


def _fetch_submissions(memory: MemoryStore, *, thread_id: str, active_course: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if thread_id.strip():
        rows = memory._rows(
            "SELECT * FROM submissions WHERE thread_id = ? ORDER BY created_at DESC LIMIT 4",
            (thread_id.strip(),),
        )
    if not rows and active_course.strip():
        rows = memory._rows(
            "SELECT * FROM submissions WHERE UPPER(course_code) = UPPER(?) ORDER BY created_at DESC LIMIT 4",
            (active_course.strip(),),
        )
    if not rows:
        rows = memory._rows("SELECT * FROM submissions ORDER BY created_at DESC LIMIT 3")
    out: list[dict[str, Any]] = []
    for r in rows:
        hydrated = memory._hydrate_submission(dict(r))
        if hydrated is not None:
            out.append(hydrated)
    return out


def _fetch_workspace_artifacts_table(
    memory: MemoryStore,
    *,
    thread_id: str,
    active_assign_id: str,
) -> list[dict[str, Any]]:
    """Read `workspace_artifacts` when SPEC-02 schema is present; return [] otherwise."""
    try:
        exists = memory._one(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='workspace_artifacts'"
        )
        if not exists:
            return []
        if active_assign_id.strip():
            return memory._rows(
                "SELECT * FROM workspace_artifacts WHERE assign_id = ? ORDER BY updated_at DESC LIMIT 10",
                (active_assign_id.strip(),),
            )
        if thread_id.strip():
            return memory._rows(
                "SELECT * FROM workspace_artifacts WHERE thread_id = ? ORDER BY updated_at DESC LIMIT 10",
                (thread_id.strip(),),
            )
        return memory._rows("SELECT * FROM workspace_artifacts ORDER BY updated_at DESC LIMIT 8")
    except sqlite3.Error:
        return []


def build_workspace_manifest(
    memory: MemoryStore,
    *,
    thread_id: str = "",
    active_course: str = "",
    active_assign_id: str = "",
    policy_warning: str = "",
    state_artifacts: Optional[Mapping[str, Any]] = None,
    state_rubric: Optional[list[dict[str, Any]]] = None,
) -> str:
    """Re-hydrate a compact `<workspace_manifest>` snapshot from SQLite MemoryStore + state."""
    courses = memory.list_courses(active_only=True)
    deadlines = memory.list_deadlines(course_code=active_course, include_done=False)[:6]
    submissions = _fetch_submissions(memory, thread_id=thread_id, active_course=active_course)
    db_artifacts = _fetch_workspace_artifacts_table(
        memory,
        thread_id=thread_id,
        active_assign_id=active_assign_id,
    )
    notes = memory.list_notes(course_code=active_course)[:4]
    lectures = memory.list_lectures(course_code=active_course, limit=3)
    pending_approvals = memory.list_approvals(status="pending", limit=5)

    eff_policy_warning = policy_warning.strip()
    if not eff_policy_warning:
        for sub in submissions:
            if str(sub.get("policy_warning") or "").strip():
                eff_policy_warning = str(sub["policy_warning"]).strip()
                break

    lines: list[str] = ["<workspace_manifest>"]
    lines.append(
        f"thread_id={thread_id or 'default'} | "
        f"active_course={active_course or 'none'} | "
        f"active_assign_id={active_assign_id or 'none'}"
    )
    if eff_policy_warning:
        lines.append(f"policy_warning={eff_policy_warning}")

    if courses:
        course_str = ", ".join(f"{c['code']} ({c['name']})" for c in courses[:6])
        lines.append(f"active_courses: {course_str}")
    else:
        lines.append("active_courses: none")

    if deadlines:
        dl_items = [
            f"[{d.get('moodle_assign_id') or d['id']}] {d['course_code']} {d['title']} (due {d['due_at']})"
            for d in deadlines
        ]
        lines.append("open_deadlines: " + "; ".join(dl_items))
    else:
        lines.append("open_deadlines: none")

    artifact_entries: list[str] = []
    seen_paths: set[str] = set()
    if isinstance(state_artifacts, Mapping):
        for key, meta in state_artifacts.items():
            if isinstance(meta, Mapping):
                path = str(meta.get("abs_path") or meta.get("rel_path") or meta.get("path") or key)
                status = str(meta.get("status") or "tracked")
                artifact_entries.append(f"{path} [{status}]")
                seen_paths.add(path)
            else:
                artifact_entries.append(f"{key} [{meta}]")
                seen_paths.add(str(key))
    for row in db_artifacts:
        path = str(row.get("abs_path") or row.get("rel_path") or row.get("id") or "")
        if path and path not in seen_paths:
            artifact_entries.append(f"{path} [{row.get('status', 'draft')}]")
            seen_paths.add(path)
    for sub in submissions:
        fn = str(sub.get("filename") or "")
        if fn and fn not in seen_paths:
            artifact_entries.append(f"{sub.get('course_code', '')}:{fn} [{sub.get('status', 'draft_ready')}]")
            seen_paths.add(fn)
    lines.append("artifacts: " + ("; ".join(artifact_entries) if artifact_entries else "none"))

    rubric_source: list[dict[str, Any]] = list(state_rubric or [])
    if not rubric_source:
        for sub in submissions:
            if sub.get("rubric"):
                rubric_source = list(sub["rubric"])
                break
    if rubric_source:
        rubric_parts = []
        for idx, item in enumerate(rubric_source[:10], start=1):
            label = str(item.get("label") or item.get("criterion") or item.get("id") or f"item_{idx}")
            st = str(item.get("status") or ("passed" if item.get("passed") else "pending"))
            rubric_parts.append(f"{label}={st}")
        lines.append("rubric_progress: " + "; ".join(rubric_parts))
    else:
        lines.append("rubric_progress: none")

    if notes:
        lines.append("recent_notes: " + "; ".join(f"{n['course_code']}:{n['title']} ({n['id']})" for n in notes))
    if lectures:
        lines.append("recent_lectures: " + "; ".join(f"{lec['course_code']}:{lec['title']} ({lec['id']})" for lec in lectures))
    if pending_approvals:
        lines.append(
            "pending_approvals: "
            + "; ".join(f"{a['id']} ({a['tool_name']}: {a['title']})" for a in pending_approvals)
        )
    lines.append("</workspace_manifest>")
    return "\n".join(lines)


def serialize_state_preview(state: Mapping[str, Any]) -> str:
    """Compact JSON preview for debugging/CLI inspection."""
    return json.dumps(
        {
            "thread_id": state.get("thread_id", ""),
            "route": state.get("route", ""),
            "assist_mode": state.get("assist_mode", ""),
            "active_course": state.get("active_course", ""),
            "active_assign_id": state.get("active_assign_id", ""),
            "policy_warning": state.get("policy_warning", ""),
            "critique_iter": state.get("critique_iter", 0),
            "tool_steps": state.get("tool_steps", 0),
            "artifacts": list((state.get("artifacts") or {}).keys()),
            "rubric_count": len(state.get("rubric_items") or []),
            "message_count": len(state.get("messages") or []),
            "has_running_summary": bool(state.get("running_summary")),
        },
        ensure_ascii=False,
    )
