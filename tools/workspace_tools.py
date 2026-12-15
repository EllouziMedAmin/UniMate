"""Real local SQLite + FTS5 workspace tools: calendar, course search, notes & deadlines."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any

from core.memory import MemoryStore
from core.retrieval import hybrid_search
from core.tools import RiskTier, ToolResult, ToolSpec
from core.profile import get_profile


def _parse_hhmm(dt_str: str) -> tuple[str, int] | None:
    m = re.match(r"^(\d{4}-\d{2}-\d{2})[T ](\d{2}):(\d{2})", (dt_str or "").strip())
    if not m:
        return None
    day, hh, mm = m.group(1), int(m.group(2)), int(m.group(3))
    return day, hh * 60 + mm


def _fmt_hhmm(day: str, minutes: int) -> str:
    return f"{day} {minutes // 60:02d}:{minutes % 60:02d}"


def build_workspace_tools(memory: MemoryStore) -> list[ToolSpec]:
    """Return local SQLite-backed Calendar, FTS5 search, Notes & Deadline tools."""

    def _calendar_list_events(args: dict[str, Any]) -> ToolResult:
        days = max(1, min(30, int(args.get("days_ahead", 7))))
        rows = memory.list_calendar_events(days_ahead=days)
        return ToolResult(
            ok=True,
            summary=f"Loaded {len(rows)} calendar event(s) for the next {days} day(s).",
            data={"events": rows},
        )

    def _calendar_find_free_slots(args: dict[str, Any]) -> ToolResult:
        days = max(1, min(14, int(args.get("days_ahead", 4))))
        duration_min = max(30, min(240, int(args.get("duration_minutes", 90))))
        max_slots = max(1, min(8, int(args.get("max_slots", 4))))
        events = memory.list_calendar_events(days_ahead=days)

        busy_by_day: dict[str, list[tuple[int, int]]] = {}
        for ev in events:
            s = _parse_hhmm(ev["start_at"])
            e = _parse_hhmm(ev["end_at"])
            if s and e and s[0] == e[0] and e[1] > s[1]:
                busy_by_day.setdefault(s[0], []).append((s[1], e[1]))

        slots: list[dict[str, Any]] = []
        today = datetime.now().date()
        prof = get_profile(memory)  # student's study window (default 09:00-19:00)
        work_start = int(prof["study_window_start"][:2]) * 60 + int(prof["study_window_start"][3:5])
        work_end = int(prof["study_window_end"][:2]) * 60 + int(prof["study_window_end"][3:5])
        for offset in range(days):
            d = today + timedelta(days=offset)
            day_str = d.isoformat()
            weekday = d.strftime("%a")
            busy = sorted(busy_by_day.get(day_str, []))
            cursor = work_start
            for bs, be in busy:
                if bs - cursor >= duration_min:
                    slots.append({
                        "day": weekday,
                        "start_at": _fmt_hhmm(day_str, cursor),
                        "end_at": _fmt_hhmm(day_str, cursor + duration_min),
                        "duration_minutes": duration_min,
                    })
                    if len(slots) >= max_slots:
                        break
                cursor = max(cursor, be + 15)
            if len(slots) >= max_slots:
                break
            if work_end - cursor >= duration_min:
                slots.append({
                    "day": weekday,
                    "start_at": _fmt_hhmm(day_str, cursor),
                    "end_at": _fmt_hhmm(day_str, cursor + duration_min),
                    "duration_minutes": duration_min,
                })
            if len(slots) >= max_slots:
                break

        return ToolResult(
            ok=True,
            summary=f"Found {len(slots)} open {duration_min}-min slot(s) across next {days} day(s).",
            data={"free_slots": slots},
        )

    def _course_search(args: dict[str, Any]) -> ToolResult:
        query = args["query"]
        cc = args.get("course_code", "")
        limit = max(1, min(10, int(args.get("limit", 4))))
        hits = hybrid_search(memory, query, course_code=cc, limit=limit)
        formatted = [
            {
                "citation": h.get("citation") or f"[{h['course_code']} · {h['title']} · {h['locator']}]",
                "source_type": h["source_type"],
                "source_id": h["source_id"],
                "course_code": h["course_code"],
                "locator": h["locator"],
                "search_mode": h.get("search_mode", "fts5"),
                "score": h.get("rrf_score", 0.0),
                "content": h["content"][:1200],
            }
            for h in hits
        ]
        return ToolResult(
            ok=True,
            summary=f"Retrieved {len(formatted)} matching chunk(s) for '{query[:32]}'.",
            data={"hits": formatted},
        )

    def _notes_save(args: dict[str, Any]) -> ToolResult:
        row = memory.save_note(
            course_code=args.get("course_code", "GEN"),
            title=args["title"],
            content_md=args["content_md"],
            tags=args.get("tags", ""),
        )
        return ToolResult(
            ok=True,
            summary=f"Saved note '{row['title']}' ({row['course_code']}).",
            data={"note": row},
            undo_data={"note_id": row["id"], "title": row["title"]},
        )

    def _notes_save_undo(undo_data: dict[str, Any]) -> str:
        memory.delete_note(undo_data["note_id"])
        return f"Removed note '{undo_data.get('title', undo_data['note_id'])}'."

    def _notes_list(args: dict[str, Any]) -> ToolResult:
        cc = args.get("course_code", "")
        rows = memory.list_notes(course_code=cc)
        items = [
            {
                "id": r["id"],
                "course_code": r["course_code"],
                "title": r["title"],
                "tags": r.get("tags", ""),
                "updated_at": r.get("updated_at", ""),
                "preview": (r.get("content_md") or "")[:240],
            }
            for r in rows[:20]
        ]
        return ToolResult(ok=True, summary=f"Found {len(items)} saved note(s).", data={"notes": items})

    def _deadline_upsert(args: dict[str, Any]) -> ToolResult:
        row, prev = memory.upsert_deadline(
            course_code=args["course_code"],
            title=args["title"],
            due_at=args["due_at"],
            notes=args.get("notes", ""),
            source=args.get("source", "agent"),
            deadline_id=args.get("deadline_id", ""),
        )
        verb = "Updated" if prev else "Added"
        return ToolResult(
            ok=True,
            summary=f"{verb} {row['course_code']} deadline '{row['title']}' -> {row['due_at']}.",
            data={"deadline": row, "previous_due_at": prev["due_at"] if prev else None},
            undo_data={"deadline_id": row["id"], "previous": prev, "title": row["title"]},
        )

    def _deadline_upsert_undo(undo_data: dict[str, Any]) -> str:
        memory.restore_deadline(undo_data["deadline_id"], undo_data.get("previous"))
        if undo_data.get("previous") is None:
            return f"Deleted deadline '{undo_data.get('title', '')}'."
        return f"Restored deadline '{undo_data['previous']['title']}' to {undo_data['previous']['due_at']}."

    def _calendar_create_block(args: dict[str, Any]) -> ToolResult:
        row = memory.create_calendar_event(
            title=args["title"],
            start_at=args["start_at"],
            end_at=args["end_at"],
            course_code=args.get("course_code", ""),
            location=args.get("location", "Self-Study"),
            notes=args.get("notes", ""),
            source="unimate",
        )
        return ToolResult(
            ok=True,
            summary=f"Scheduled '{row['title']}' ({row['start_at']} to {row['end_at'][-5:]}).",
            data={"event": row},
            undo_data={"event_id": row["id"], "title": row["title"], "start_at": row["start_at"]},
        )

    def _calendar_create_block_undo(undo_data: dict[str, Any]) -> str:
        memory.delete_calendar_event(undo_data["event_id"])
        return f"Removed event '{undo_data.get('title', '')}'."

    def _calendar_preview(args: dict[str, Any]) -> tuple[str, str, str]:
        title = f"Add study block: {args['title']}"
        summary = f"{args['start_at']} -> {args['end_at']}  |  {args.get('notes') or args.get('course_code', '')}".strip(" |")
        return title, summary, "Add"

    def _memory_remember(args: dict[str, Any]) -> ToolResult:
        cat = str(args.get("category") or "facts").strip().lower()
        key = str(args.get("key") or "").strip()
        val = str(args.get("value") or "").strip()
        if not key or not val:
            return ToolResult(ok=False, summary="Provide both key and value to remember.", error="missing_key_or_value")
        existing = [
            r for r in memory.list_user_memories(category=cat, limit=200)
            if str(r.get("mem_key") or "").lower() == key.lower()
        ]
        prev = existing[0] if existing else None
        saved = memory.upsert_user_memory(category=cat, key=key, value=val, source="agent")
        return ToolResult(
            ok=True,
            summary=f"Remembered [{saved.get('category', cat)}] {saved.get('mem_key', key)}: {saved.get('mem_value', val)}.",
            data={"memory": saved},
            undo_data={"op": "remember", "id": saved.get("id", ""), "prev": prev},
        )

    def _memory_remember_undo(undo: dict[str, Any]) -> str:
        prev = undo.get("prev")
        if undo.get("id"):
            memory.delete_user_memory(undo["id"])
        if isinstance(prev, dict):
            memory.upsert_user_memory(
                category=str(prev.get("category") or "facts"),
                key=str(prev.get("mem_key") or ""),
                value=str(prev.get("mem_value") or ""),
                source=str(prev.get("source") or "agent"),
            )
            return f"Restored previous memory '{prev.get('mem_key', '')}'."
        return "Removed remembered fact."

    def _memory_forget(args: dict[str, Any]) -> ToolResult:
        q = str(args.get("key_or_id") or "").strip()
        if not q:
            return ToolResult(ok=False, summary="Provide a memory key or id to forget.", error="missing_key")
        deleted = memory.delete_user_memory(q)
        if deleted is None:
            return ToolResult(ok=False, summary=f"No saved memory matched '{q}'.", error="not_found")
        return ToolResult(
            ok=True,
            summary=f"Forgot [{deleted.get('category', 'facts')}] {deleted.get('mem_key', q)}.",
            data={"deleted": deleted},
            undo_data={"deleted": deleted},
        )

    def _memory_forget_undo(undo: dict[str, Any]) -> str:
        d = undo.get("deleted")
        if isinstance(d, dict):
            memory.upsert_user_memory(
                category=str(d.get("category") or "facts"),
                key=str(d.get("mem_key") or ""),
                value=str(d.get("mem_value") or ""),
                source=str(d.get("source") or "agent"),
            )
            return f"Restored memory '{d.get('mem_key', '')}'."
        return "Memory restored."

    return [
        ToolSpec(
            name="calendar_list_events",
            description="Read upcoming calendar events (synced Moodle events and local study blocks).",
            parameters={
                "type": "object",
                "properties": {
                    "days_ahead": {"type": "integer", "description": "Number of days ahead to fetch (1-30, default 7)."},
                },
            },
            risk_tier=RiskTier.READ,
            badge_key="calendar",
            handler=_calendar_list_events,
        ),
        ToolSpec(
            name="calendar_find_free_slots",
            description="Find open daytime study slots between existing calendar events.",
            parameters={
                "type": "object",
                "properties": {
                    "days_ahead": {"type": "integer", "description": "Search window in days (default 4)."},
                    "duration_minutes": {"type": "integer", "description": "Desired slot duration in minutes (default 90)."},
                    "max_slots": {"type": "integer", "description": "Max open slots to return (default 4)."},
                },
            },
            risk_tier=RiskTier.READ,
            badge_key="calendar",
            handler=_calendar_find_free_slots,
        ),
        ToolSpec(
            name="course_search",
            description="Search across downloaded Moodle PDFs/notebooks, recorded lecture transcripts, and saved notes using SQLite FTS5. Returns citations.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search keywords or concept."},
                    "course_code": {"type": "string", "description": "Optional course code filter."},
                    "limit": {"type": "integer", "description": "Maximum passages to return (default 4)."},
                },
                "required": ["query"],
            },
            risk_tier=RiskTier.READ,
            badge_key="search",
            handler=_course_search,
        ),
        ToolSpec(
            name="notes_list",
            description="List saved Markdown study notes from local storage.",
            parameters={
                "type": "object",
                "properties": {
                    "course_code": {"type": "string", "description": "Optional course code filter."},
                },
            },
            risk_tier=RiskTier.READ,
            badge_key="notes",
            handler=_notes_list,
        ),
        ToolSpec(
            name="notes_save",
            description="Save a structured Markdown/LaTeX study note and index it in local search (supports Undo).",
            parameters={
                "type": "object",
                "properties": {
                    "course_code": {"type": "string", "description": "Course code."},
                    "title": {"type": "string", "description": "Short note title."},
                    "content_md": {"type": "string", "description": "Markdown/LaTeX content."},
                    "tags": {"type": "string", "description": "Comma-separated tags."},
                },
                "required": ["title", "content_md"],
            },
            risk_tier=RiskTier.REVERSIBLE,
            badge_key="notes",
            handler=_notes_save,
            undo_handler=_notes_save_undo,
        ),
        ToolSpec(
            name="deadline_upsert",
            description="Add or update a tracked course deadline (supports Undo). Check moodle_list_deadlines first and pass deadline_id when updating an existing row.",
            parameters={
                "type": "object",
                "properties": {
                    "deadline_id": {"type": "string", "description": "Optional existing deadline ID to update in place."},
                    "course_code": {"type": "string", "description": "Course code."},
                    "title": {"type": "string", "description": "Assignment or exam title."},
                    "due_at": {"type": "string", "description": "Due date/time as 'YYYY-MM-DD HH:MM'."},
                    "notes": {"type": "string", "description": "Optional note or slide reference."},
                },
                "required": ["course_code", "title", "due_at"],
            },
            risk_tier=RiskTier.REVERSIBLE,
            badge_key="moodle",
            handler=_deadline_upsert,
            undo_handler=_deadline_upsert_undo,
        ),
        ToolSpec(
            name="calendar_create_study_block",
            description="Create a study block on the local calendar (supports Undo).",
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Event title."},
                    "start_at": {"type": "string", "description": "Start time 'YYYY-MM-DD HH:MM'."},
                    "end_at": {"type": "string", "description": "End time 'YYYY-MM-DD HH:MM'."},
                    "course_code": {"type": "string", "description": "Optional course code."},
                    "notes": {"type": "string", "description": "Optional study details."},
                },
                "required": ["title", "start_at", "end_at"],
            },
            risk_tier=RiskTier.REVERSIBLE,
            badge_key="calendar",
            handler=_calendar_create_block,
            undo_handler=_calendar_create_block_undo,
            preview_builder=_calendar_preview,
        ),
        ToolSpec(
            name="memory_remember",
            description=(
                "Save or update a durable long-term fact about the user across all conversations (name, degree, "
                "skills, projects, experience, career goals, or preferences). Supports Undo."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": ["profile", "education", "skills", "projects", "experience", "goals", "preferences", "facts"],
                        "description": "Memory category.",
                    },
                    "key": {"type": "string", "description": "Short fact label (e.g. 'full_name', 'core_skills', 'university')."},
                    "value": {"type": "string", "description": "Fact value to remember."},
                },
                "required": ["category", "key", "value"],
            },
            risk_tier=RiskTier.REVERSIBLE,
            badge_key="notes",
            handler=_memory_remember,
            undo_handler=_memory_remember_undo,
        ),
        ToolSpec(
            name="memory_forget",
            description="Forget/delete a previously saved long-term personal memory by key or id (supports Undo).",
            parameters={
                "type": "object",
                "properties": {
                    "key_or_id": {"type": "string", "description": "Memory key (e.g. 'core_skills') or memory id."},
                },
                "required": ["key_or_id"],
            },
            risk_tier=RiskTier.REVERSIBLE,
            badge_key="notes",
            handler=_memory_forget,
            undo_handler=_memory_forget_undo,
        ),
    ]
