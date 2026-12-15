"""Turn a course announcement into structured, validated calendar events.

The LLM only proposes events in a fixed JSON shape; this module checks every field
(dates must parse, relative dates are resolved against the post's own date, times must be
sane, past events are dropped) and only high-confidence events are applied automatically.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Optional

from .llm import LLMMessage, LLMProvider
from .tools import ToolRegistry

log = logging.getLogger(__name__)

EVENT_KINDS = {
    "replacement_class": "Replacement class",
    "class_cancelled": "Class cancelled",
    "room_change": "Room change",
    "deadline_change": "Deadline change",
    "exam": "Exam / test",
    "other_event": "Event",
}
AUTO_APPLY_CONFIDENCE = 0.75
MAX_DAYS_AHEAD = 200

SYSTEM_PROMPT = """You read one university course announcement and extract scheduled events a student must act on.
Return ONLY a JSON object, no prose, no code fences:
{"events": [{"kind": "...", "title": "...", "date": "YYYY-MM-DD", "start": "HH:MM", "end": "HH:MM or null",
 "location": "... or empty", "confidence": 0.0-1.0, "evidence": "short exact quote from the announcement"}]}
kind is one of: replacement_class, class_cancelled, room_change, deadline_change, exam, other_event.
Rules:
- Resolve relative dates ("tomorrow", "next Monday", "this Friday") against the ANNOUNCEMENT DATE given, not today.
- For deadline_change, "start" is the new due time and "end" is null.
- For class_cancelled, give the date/time of the cancelled class.
- If the announcement contains no dated event (general info, reminders without a date), return {"events": []}.
- confidence < 0.6 if the date or time is ambiguous. Never invent a time that is not stated; use null for start if unknown.
- title: short, e.g. "SWE402 replacement lecture".
"""


@dataclass
class ExtractedEvent:
    kind: str
    title: str
    start_at: str  # "YYYY-MM-DD HH:MM"
    end_at: str  # "" for point-in-time (deadline)
    location: str
    confidence: float
    evidence: str
    status: str = "auto"  # auto | needs_review | past | invalid
    problems: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return EVENT_KINDS.get(self.kind, "Event")


def _parse_json_obj(text: str) -> dict[str, Any]:
    s = (text or "").strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE)
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if not m:
        raise ValueError("LLM did not return a JSON object.")
    return json.loads(m.group(0))


def _parse_hhmm(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    m = re.match(r"^\s*(\d{1,2})[:.](\d{2})\s*$", str(raw))
    if not m:
        return None
    h, mi = int(m.group(1)), int(m.group(2))
    if not (0 <= h <= 23 and 0 <= mi <= 59):
        return None
    return f"{h:02d}:{mi:02d}"


def validate_event(raw: dict[str, Any], *, posted_at: datetime, now: datetime) -> ExtractedEvent:
    """Check one LLM-proposed event; never trusts the model blindly."""
    kind = str(raw.get("kind") or "other_event").strip().lower()
    if kind not in EVENT_KINDS:
        kind = "other_event"
    problems: list[str] = []
    try:
        conf = max(0.0, min(1.0, float(raw.get("confidence", 0.0))))
    except (TypeError, ValueError):
        conf = 0.0

    date_s = str(raw.get("date") or "").strip()
    try:
        day = datetime.strptime(date_s, "%Y-%m-%d").date()
    except ValueError:
        return ExtractedEvent(kind, str(raw.get("title") or ""), "", "", "", conf, str(raw.get("evidence") or ""),
                              status="invalid", problems=[f"unparseable date '{date_s}'"])

    start = _parse_hhmm(raw.get("start"))
    end = _parse_hhmm(raw.get("end"))
    if start is None and kind != "class_cancelled":  # "Monday's lecture is cancelled" often has no time
        problems.append("no start time stated")
    start_s = start or "00:00"
    start_dt = datetime.strptime(f"{day.isoformat()} {start_s}", "%Y-%m-%d %H:%M")

    end_s = ""
    if kind != "deadline_change":
        if end:
            end_dt = datetime.strptime(f"{day.isoformat()} {end}", "%Y-%m-%d %H:%M")
            if end_dt <= start_dt:
                problems.append("end time is not after start time")
                end_dt = start_dt + timedelta(hours=2)
        else:
            end_dt = start_dt + timedelta(hours=2)
        end_s = end_dt.strftime("%Y-%m-%d %H:%M")

    if day < (posted_at.date() - timedelta(days=1)):
        problems.append("event date is before the announcement was posted")
    if day > (posted_at.date() + timedelta(days=MAX_DAYS_AHEAD)):
        problems.append("event date is implausibly far after the announcement")

    ev = ExtractedEvent(
        kind=kind,
        title=str(raw.get("title") or EVENT_KINDS[kind]).strip()[:120],
        start_at=start_dt.strftime("%Y-%m-%d %H:%M"),
        end_at=end_s,
        location=str(raw.get("location") or "").strip()[:120],
        confidence=conf,
        evidence=str(raw.get("evidence") or "").strip()[:300],
        problems=problems,
    )
    if start_dt < now:
        ev.status = "past"
    elif problems or conf < AUTO_APPLY_CONFIDENCE:
        ev.status = "needs_review"
    return ev


def extract_events(
    provider: LLMProvider,
    *,
    subject: str,
    message: str,
    posted_at: datetime,
    course_code: str,
    course_name: str = "",
    now: Optional[datetime] = None,
) -> list[ExtractedEvent]:
    """Ask the LLM for events in one announcement, then validate each one."""
    user = (
        f"COURSE: {course_code} {course_name}".strip()
        + f"\nANNOUNCEMENT DATE: {posted_at.strftime('%Y-%m-%d %H:%M')} ({posted_at.strftime('%A')})"
        + f"\nSUBJECT: {subject}\nMESSAGE:\n{message[:3000]}"
    )
    resp = provider.generate(SYSTEM_PROMPT, [LLMMessage(role="user", content=user)], ToolRegistry(), allow_tools=False)
    data = _parse_json_obj(resp.text)
    raw_events = data.get("events") if isinstance(data, dict) else None
    if not isinstance(raw_events, list):
        raise ValueError("LLM JSON has no 'events' list.")
    ref = now or datetime.now()
    out = [validate_event(r, posted_at=posted_at, now=ref) for r in raw_events if isinstance(r, dict)]
    for ev in out:
        if not ev.title.upper().startswith(course_code.upper()):
            ev.title = f"{course_code} {ev.title}".strip()
    return out
