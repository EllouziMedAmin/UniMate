"""Agent tools for the proactive features: today/week view, timetable, study planning, preferences.

Everything here only touches LOCAL data (calendar, preferences); nothing is written to Moodle.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from core import planner
from core.briefing import format_agenda, format_weekly, today_agenda, weekly_review
from core.memory import MemoryStore
from core.timetable import DAYS, Timetable, make_slot, parse_ics, parse_image
from core.tools import RiskTier, ToolResult, ToolSpec


def build_proactive_tools(memory: MemoryStore, *, gemini_api_key: str = "") -> list[ToolSpec]:
    tt = Timetable(memory)

    # -- today / week -----------------------------------------------------------
    def _today(_args: dict[str, Any]) -> ToolResult:
        a = today_agenda(memory)
        return ToolResult(ok=True, summary=f"Agenda for {a['weekday']} {a['date']}.", data={"agenda": a, "text": format_agenda(a)})

    def _week(_args: dict[str, Any]) -> ToolResult:
        w = weekly_review(memory)
        return ToolResult(ok=True, summary="Weekly review.", data={"review": w, "text": format_weekly(w)})

    # -- timetable ----------------------------------------------------------------
    def _tt_list(_args: dict[str, Any]) -> ToolResult:
        rows = tt.describe()
        return ToolResult(ok=True, summary=f"{len(rows)} weekly class slot(s).", data={"slots": tt.slots(), "lines": rows})

    def _tt_restore(undo: dict[str, Any]) -> str:
        tt.replace_all(undo["prev_slots"])
        return "Timetable restored."

    def _tt_add(args: dict[str, Any]) -> ToolResult:
        try:
            slot = make_slot(args["course_code"], args["weekday"], args["start"], args["end"],
                             args.get("location", ""), args.get("title", ""))
        except ValueError as exc:
            return ToolResult(ok=False, summary=str(exc), error=str(exc))
        prev, _ = tt.add([slot])
        return ToolResult(ok=True, summary=f"Added {slot['course_code']} every {DAYS[slot['weekday']]} {slot['start']}-{slot['end']}.",
                          data={"slot": slot}, undo_data={"prev_slots": prev})

    def _tt_remove(args: dict[str, Any]) -> ToolResult:
        prev, ok = tt.remove(args["slot_id"])
        if not ok:
            return ToolResult(ok=False, summary="No slot with that id. Use timetable_list.", error="not found")
        return ToolResult(ok=True, summary="Removed the weekly class.", undo_data={"prev_slots": prev})

    def _read_file(args: dict[str, Any]) -> list[dict[str, Any]]:
        p = Path(str(args["file_path"]).strip().strip('"')).expanduser()
        if not p.is_file():
            raise ValueError(f"File not found: {p}")
        if p.suffix.lower() == ".ics":
            return parse_ics(p.read_text(encoding="utf-8", errors="replace"))
        if not gemini_api_key:
            raise ValueError("Reading a timetable image needs a Gemini API key.")
        return parse_image(p, api_key=gemini_api_key)

    def _tt_import(args: dict[str, Any]) -> ToolResult:
        try:
            slots = _read_file(args)
        except Exception as exc:
            return ToolResult(ok=False, summary=str(exc), error=str(exc))
        if not slots:
            return ToolResult(ok=False, summary="No weekly classes found in that file.", error="empty")
        prev = tt.slots()
        if args.get("replace"):
            tt.replace_all(slots)
        else:
            tt.add(slots)
        return ToolResult(ok=True, summary=f"Imported {len(slots)} weekly class(es).",
                          data={"lines": tt.describe()}, undo_data={"prev_slots": prev})

    def _tt_import_preview(args: dict[str, Any]) -> tuple[str, str, str]:
        mode = "replace your timetable" if args.get("replace") else "merge into your timetable"
        return "Import timetable", f"Read {Path(str(args['file_path'])).name} and {mode}.", "Import"

    # -- study planning -------------------------------------------------------------
    def _plan_suggest(args: dict[str, Any]) -> ToolResult:
        ids = set(args["deadline_ids"]) if args.get("deadline_ids") else None
        props = planner.propose(memory, deadline_ids=ids, include_declined=True)
        return ToolResult(ok=True, summary=f"{len(props)} study block(s) proposed (not added yet).",
                          data={"proposals": props, "rules": planner.get_prefs(memory)})

    def _plan_apply(args: dict[str, Any]) -> ToolResult:
        ids = set(args["deadline_ids"]) if args.get("deadline_ids") else None
        props = planner.propose(memory, deadline_ids=ids, include_declined=True)
        if not props:
            return ToolResult(ok=True, summary="Nothing to plan: deadlines are already covered or no free time fits.")
        created = planner.apply(memory, props)
        return ToolResult(ok=True, summary=f"Added {len(created)} study block(s).", data={"blocks": props},
                          undo_data={"event_ids": created})

    def _plan_undo(undo: dict[str, Any]) -> str:
        for eid in undo["event_ids"]:
            memory.delete_calendar_event(eid)
        return f"Removed {len(undo['event_ids'])} study block(s)."

    # -- preferences ------------------------------------------------------------------
    def _pref_list(_args: dict[str, Any]) -> ToolResult:
        return ToolResult(ok=True, summary="Current study/alert preferences.",
                          data={"preferences": planner.get_prefs(memory), "meaning": planner.PREF_DESCRIPTIONS})

    def _pref_set(args: dict[str, Any]) -> ToolResult:
        try:
            old, new = planner.set_pref_value(memory, args["key"], args["value"])
        except (ValueError, TypeError) as exc:
            return ToolResult(ok=False, summary=str(exc), error=str(exc))
        return ToolResult(ok=True, summary=f"Remembered: {args['key']} = {new}.", data={"old": old, "new": new},
                          undo_data={"key": args["key"], "old": old})

    def _pref_undo(undo: dict[str, Any]) -> str:
        planner.set_pref_value(memory, undo["key"], undo["old"])
        return f"Preference {undo['key']} restored."

    obj = lambda props, req=(): {"type": "object", "properties": props, "required": list(req)}  # noqa: E731
    ids_prop = {"deadline_ids": {"type": "array", "items": {"type": "string"},
                                 "description": "Optional deadline ids; default = all open deadlines in the next 14 days."}}
    return [
        ToolSpec("today_agenda", "Today's schedule (classes, replacement classes, study blocks), deadlines due in 48h and news from the last 24h.",
                 obj({}), RiskTier.READ, "calendar", _today),
        ToolSpec("weekly_review", "Overview of the next 7 days: deadlines, classes, schedule changes, planned study hours.",
                 obj({}), RiskTier.READ, "calendar", _week),
        ToolSpec("timetable_list", "List the student's weekly class timetable slots (with ids).",
                 obj({}), RiskTier.READ, "calendar", _tt_list),
        ToolSpec("timetable_add_class", "Add one weekly recurring class to the timetable (local calendar only).",
                 obj({"course_code": {"type": "string"}, "weekday": {"type": "string", "description": "Mon..Sun"},
                      "start": {"type": "string", "description": "HH:MM 24h"}, "end": {"type": "string", "description": "HH:MM 24h"},
                      "location": {"type": "string"}, "title": {"type": "string"}},
                     ["course_code", "weekday", "start", "end"]),
                 RiskTier.REVERSIBLE, "calendar", _tt_add, undo_handler=_tt_restore),
        ToolSpec("timetable_remove_class", "Remove one weekly class slot by id (see timetable_list).",
                 obj({"slot_id": {"type": "string"}}, ["slot_id"]), RiskTier.REVERSIBLE, "calendar", _tt_remove,
                 undo_handler=_tt_restore),
        ToolSpec("timetable_import", "Import the weekly timetable from a local .ics calendar file or a screenshot/photo (.png/.jpg) of the school timetable.",
                 obj({"file_path": {"type": "string", "description": "Absolute path of the .ics or image file."},
                      "replace": {"type": "boolean", "description": "Replace the whole timetable instead of merging (default false)."}},
                     ["file_path"]),
                 RiskTier.CONFIRM, "calendar", _tt_import, undo_handler=_tt_restore, preview_builder=_tt_import_preview),
        ToolSpec("study_plan_suggest", "Compute a study plan for upcoming deadlines WITHOUT adding it: free-time blocks chosen by an algorithm (deadline order, effort estimate, timetable, preferences). Explain the reasons to the student.",
                 obj(ids_prop), RiskTier.READ, "calendar", _plan_suggest),
        ToolSpec("study_plan_apply", "Add the computed study plan blocks to the local calendar (undoable).",
                 obj(ids_prop), RiskTier.REVERSIBLE, "calendar", _plan_apply, undo_handler=_plan_undo),
        ToolSpec("preferences_list", "Show remembered study/alert preferences (study hours, daily cap, muted courses, quiet hours, brief time).",
                 obj({}), RiskTier.READ, "notes", _pref_list),
        ToolSpec("preference_set", "Remember a study/alert preference, e.g. study_end=22:00, muted_courses=['MPU3123'], max_hours_per_day=2. Keys: "
                 + ", ".join(planner.DEFAULT_PREFS), obj({"key": {"type": "string"}, "value": {"type": "string",
                 "description": "New value; for muted_courses a comma-separated list of codes."}}, ["key", "value"]),
                 RiskTier.REVERSIBLE, "notes", _pref_set, undo_handler=_pref_undo),
    ]
