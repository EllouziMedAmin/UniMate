"""Moodle study-info tools (member B): notifications, quizzes, quiz attempts, course staff, completion.

All five are READ. Nothing here marks a notification as read, starts a quiz attempt or changes
completion. For privacy, the course-member tool returns teachers/assistants only; classmates are
just counted, so their names and emails are never sent to the language model.
"""

from __future__ import annotations

from typing import Any, Callable

from core.moodle import MoodleService
from core.tools import RiskTier, ToolResult, ToolSpec


def build_moodle_study_tools(moodle: MoodleService) -> list[ToolSpec]:
    """Return 5 READ tools for Moodle study information."""

    def _safe(label: str, fn: Callable[[dict[str, Any]], ToolResult]) -> Callable[[dict[str, Any]], ToolResult]:
        def run(args: dict[str, Any]) -> ToolResult:
            try:
                return fn(args)
            except Exception as exc:
                return ToolResult(ok=False, summary=f"Could not read {label} from Moodle: {exc}", error=str(exc))
        return run

    def _notifications(args: dict[str, Any]) -> ToolResult:
        res = moodle.get_notifications(limit=int(args.get("limit", 20)), unread_only=bool(args.get("unread_only")))
        return ToolResult(ok=True, data=res,
                          summary=f"{len(res['notifications'])} notification(s), {res['unread_count']} unread on Moodle.")

    def _quizzes(args: dict[str, Any]) -> ToolResult:
        rows = moodle.list_quizzes(str(args.get("course_code") or ""))
        return ToolResult(ok=True, data={"quizzes": rows}, summary=f"Found {len(rows)} quiz(zes).")

    def _attempts(args: dict[str, Any]) -> ToolResult:
        res = moodle.get_quiz_attempts(str(args.get("quiz_id") or ""))
        best = "no grade yet" if res["best_grade"] is None else f"best grade {res['best_grade']}"
        return ToolResult(ok=True, data=res, summary=f"{len(res['attempts'])} attempt(s), {best}.")

    def _staff(args: dict[str, Any]) -> ToolResult:
        course = str(args.get("course_code") or "").strip()
        if not course:
            return ToolResult(ok=False, summary="Give a course_code.", error="missing course_code")
        res = moodle.list_course_staff(course)
        return ToolResult(ok=True, data=res,
                          summary=f"{res['course_code']}: {len(res['staff'])} teacher/assistant(s), {res['student_count']} student(s).")

    def _completion(args: dict[str, Any]) -> ToolResult:
        course = str(args.get("course_code") or "").strip()
        if not course:
            return ToolResult(ok=False, summary="Give a course_code.", error="missing course_code")
        res = moodle.get_completion_status(course)
        if args.get("only_not_done"):
            res = {**res, "activities": [a for a in res["activities"] if a["status"] in ("not done", "failed")]}
        return ToolResult(ok=True, data=res, summary=f"{res['course_code']}: {res['done']}/{res['total']} activities done.")

    course_prop = {"course_code": {"type": "string", "description": "Course code (e.g. SWE402) or Moodle course id."}}
    return [
        ToolSpec(
            name="moodle_get_notifications",
            description=("Read the student's Moodle notifications (new grades, feedback on submissions, forum posts, "
                         "deadline reminders), newest first. Does not mark them as read."),
            parameters={"type": "object", "properties": {
                "unread_only": {"type": "boolean", "description": "Only unread notifications."},
                "limit": {"type": "integer", "description": "Max notifications (default 20, max 50)."}}},
            risk_tier=RiskTier.READ, badge_key="moodle", handler=_safe("notifications", _notifications),
        ),
        ToolSpec(
            name="moodle_list_quizzes",
            description=("List Moodle quizzes with open/close times, time limit and attempts allowed (0 = unlimited). "
                         "Without course_code, covers all current courses. Gives quiz_id for moodle_get_quiz_attempts."),
            parameters={"type": "object", "properties": course_prop},
            risk_tier=RiskTier.READ, badge_key="moodle", handler=_safe("quizzes", _quizzes),
        ),
        ToolSpec(
            name="moodle_get_quiz_attempts",
            description="The student's own attempts at one quiz (state, start/finish time, score) and best grade.",
            parameters={"type": "object", "properties": {
                "quiz_id": {"type": "string", "description": "quiz_id from moodle_list_quizzes."}}, "required": ["quiz_id"]},
            risk_tier=RiskTier.READ, badge_key="moodle", handler=_safe("quiz attempts", _attempts),
        ),
        ToolSpec(
            name="moodle_list_participants",
            description=("Teachers and teaching assistants of a course, with roles and email, so the student knows who "
                         "to contact. Classmates are only counted; their details are not returned."),
            parameters={"type": "object", "properties": course_prop, "required": ["course_code"]},
            risk_tier=RiskTier.READ, badge_key="moodle", handler=_safe("course participants", _staff),
        ),
        ToolSpec(
            name="moodle_get_completion_status",
            description="Which activities in a course the student has completed and which are still not done.",
            parameters={"type": "object", "properties": {
                **course_prop,
                "only_not_done": {"type": "boolean", "description": "Only list activities still to do."}},
                "required": ["course_code"]},
            risk_tier=RiskTier.READ, badge_key="moodle", handler=_safe("completion status", _completion),
        ),
    ]
