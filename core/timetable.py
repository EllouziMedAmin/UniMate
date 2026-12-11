"""Weekly class timetable: Moodle does not know when your classes are, so UniMate keeps it.

Slots are stored as a preference and expanded into real calendar events (source "timetable")
for the coming weeks, so the free-slot finder, the conflict checks, the study planner and the
"start notes?" lecture prompt all see your classes automatically.

Import paths: manual add, an .ics calendar file, or a screenshot of the school timetable read by Gemini.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Optional

from .memory import MemoryStore

log = logging.getLogger(__name__)

PREF_SLOTS = "timetable_slots"
PREF_UNTIL = "timetable_until"
SOURCE = "timetable"
DEFAULT_WEEKS = 16
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
_CODE_RE = re.compile(r"\b([A-Z]{2,4}\s?\d{3}[A-Z]?)\b")
IMAGE_MODELS = ("gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.1-flash-lite")


def _hhmm(raw: Any) -> Optional[str]:
    m = re.match(r"^\s*(\d{1,2})[:.]?(\d{2})\s*$", str(raw or ""))
    if not m:
        return None
    h, mi = int(m.group(1)), int(m.group(2))
    return f"{h:02d}:{mi:02d}" if 0 <= h <= 23 and 0 <= mi <= 59 else None


def _weekday(raw: Any) -> Optional[int]:
    if isinstance(raw, int) or (isinstance(raw, str) and raw.strip().isdigit()):
        n = int(raw)
        return n if 0 <= n <= 6 else None
    s = str(raw or "").strip()[:3].lower()
    for i, d in enumerate(DAYS):
        if d.lower() == s:
            return i
    return None


def make_slot(course_code: str, weekday: Any, start: Any, end: Any, location: str = "", title: str = "") -> dict[str, Any]:
    """Validate one weekly slot; raises ValueError with a readable reason."""
    wd, st, en = _weekday(weekday), _hhmm(start), _hhmm(end)
    if wd is None:
        raise ValueError(f"bad weekday '{weekday}' (use Mon..Sun)")
    if st is None or en is None or en <= st:
        raise ValueError(f"bad time range '{start}'-'{end}'")
    cc = (course_code or "").strip().upper()
    m = _CODE_RE.search(cc)
    cc = m.group(1).replace(" ", "") if m else cc[:16]
    if not cc:
        raise ValueError("course_code is required")
    return {"id": f"tt{uuid.uuid4().hex[:6]}", "course_code": cc, "weekday": wd, "start": st, "end": en,
            "location": (location or "").strip()[:60], "title": (title or "").strip()[:80]}


class Timetable:
    def __init__(self, memory: MemoryStore) -> None:
        self.memory = memory

    def slots(self) -> list[dict[str, Any]]:
        raw = self.memory.get_pref(PREF_SLOTS, []) or []
        return sorted((s for s in raw if isinstance(s, dict)), key=lambda s: (s["weekday"], s["start"]))

    def _key(self, s: dict[str, Any]) -> tuple:
        return (s["course_code"], s["weekday"], s["start"])

    def replace_all(self, slots: list[dict[str, Any]], *, today: Optional[date] = None) -> None:
        self.memory.set_pref(PREF_SLOTS, list(slots))
        self.materialize(today=today)

    def add(self, slots: list[dict[str, Any]], *, today: Optional[date] = None) -> tuple[list[dict[str, Any]], int]:
        """Merge slots (same course/day/start replaces). Returns (previous_slots, added_count)."""
        prev = self.slots()
        merged = {self._key(s): s for s in prev}
        for s in slots:
            merged[self._key(s)] = s
        self.replace_all(list(merged.values()), today=today)
        return prev, len(merged) - len(prev)

    def remove(self, slot_id: str, *, today: Optional[date] = None) -> tuple[list[dict[str, Any]], bool]:
        prev = self.slots()
        keep = [s for s in prev if s["id"] != slot_id]
        if len(keep) != len(prev):
            self.replace_all(keep, today=today)
        return prev, len(keep) != len(prev)

    def until(self, today: date) -> date:
        raw = self.memory.get_pref(PREF_UNTIL, "")
        try:
            return datetime.strptime(str(raw), "%Y-%m-%d").date()
        except ValueError:
            return today + timedelta(weeks=DEFAULT_WEEKS)

    def materialize(self, *, today: Optional[date] = None) -> int:
        """Rewrite future timetable events from the slots (past occurrences are kept)."""
        d0 = today or datetime.now().date()
        self.memory.delete_calendar_events_by_source(SOURCE, from_start=d0.isoformat())
        end, n = self.until(d0), 0
        for s in self.slots():
            day = d0 + timedelta(days=(s["weekday"] - d0.weekday()) % 7)
            while day <= end:
                ds = day.isoformat()
                self.memory.put_calendar_event(
                    event_id=f"tt_{s['id']}_{ds}", title=s.get("title") or f"{s['course_code']} class",
                    start_at=f"{ds} {s['start']}", end_at=f"{ds} {s['end']}", source=SOURCE,
                    course_code=s["course_code"], location=s.get("location", ""), notes="Weekly timetable",
                )
                n += 1
                day += timedelta(days=7)
        return n

    def describe(self) -> list[str]:
        return [f"{DAYS[s['weekday']]} {s['start']}-{s['end']} {s['course_code']}"
                + (f" @ {s['location']}" if s.get("location") else "") + f"  (id {s['id']})" for s in self.slots()]


# -- importers ------------------------------------------------------------------
def _unfold(text: str) -> list[str]:
    out: list[str] = []
    for line in text.splitlines():
        if line[:1] in (" ", "\t") and out:
            out[-1] += line[1:]
        else:
            out.append(line.rstrip("\r"))
    return out


def _ics_dt(prop: str, val: str) -> Optional[datetime]:
    v = val.strip()
    try:
        if v.endswith("Z"):
            from datetime import timezone
            return datetime.strptime(v, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).astimezone().replace(tzinfo=None)
        return datetime.strptime(v[:15], "%Y%m%dT%H%M%S")
    except ValueError:
        return None


def parse_ics(text: str) -> list[dict[str, Any]]:
    """Weekly classes from an .ics file: repeating (RRULE weekly) events, or one-offs that recur on the same weekday/time."""
    events: list[dict[str, str]] = []
    cur: Optional[dict[str, str]] = None
    for line in _unfold(text):
        if line == "BEGIN:VEVENT":
            cur = {}
        elif line == "END:VEVENT" and cur is not None:
            events.append(cur)
            cur = None
        elif cur is not None and ":" in line:
            k, v = line.split(":", 1)
            cur[k.split(";")[0].upper()] = v
    seen: dict[tuple, int] = {}
    cand: dict[tuple, dict[str, Any]] = {}
    for e in events:
        st, en = _ics_dt("DTSTART", e.get("DTSTART", "")), _ics_dt("DTEND", e.get("DTEND", ""))
        if st is None or en is None:
            continue
        summary = e.get("SUMMARY", "").replace("\\,", ",")
        m = _CODE_RE.search(summary.upper())
        code = m.group(1).replace(" ", "") if m else summary[:16]
        key = (code, st.weekday(), st.strftime("%H:%M"))
        weekly = "FREQ=WEEKLY" in e.get("RRULE", "").upper()
        seen[key] = seen.get(key, 0) + (2 if weekly else 1)
        cand[key] = {"course_code": code, "weekday": st.weekday(), "start": st.strftime("%H:%M"),
                     "end": en.strftime("%H:%M"), "location": e.get("LOCATION", "").replace("\\,", ","), "title": summary}
    out = []
    for key, c in cand.items():
        if seen[key] >= 2:  # weekly rule, or seen on 2+ weeks
            try:
                out.append(make_slot(c["course_code"], c["weekday"], c["start"], c["end"], c["location"], c["title"]))
            except ValueError:
                continue
    return out


IMAGE_PROMPT = """This is a university weekly class timetable. List every weekly class session.
Return ONLY JSON: {"classes": [{"course_code": "e.g. SWE402", "weekday": "Mon..Sun", "start": "HH:MM (24h)",
"end": "HH:MM (24h)", "location": "room or empty", "title": "course name or type e.g. Lecture/Tutorial"}]}
Do not guess cells you cannot read; skip them."""


def parse_image(path: Path, *, api_key: str, models: tuple[str, ...] = IMAGE_MODELS) -> list[dict[str, Any]]:
    """Read a timetable screenshot with Gemini (multimodal), then validate every slot."""
    from google import genai  # type: ignore[import-untyped]
    from google.genai import types  # type: ignore[import-untyped]

    mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(path.suffix.lower())
    if mime is None:
        raise ValueError("Image must be .png, .jpg or .webp")
    client = genai.Client(api_key=api_key)
    part = types.Part.from_bytes(data=path.read_bytes(), mime_type=mime)
    last: Optional[Exception] = None
    for model in models:
        try:
            resp = client.models.generate_content(model=model, contents=[part, IMAGE_PROMPT])
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (resp.text or "").strip())
            data = json.loads(re.search(r"\{.*\}", text, re.DOTALL).group(0))  # type: ignore[union-attr]
            break
        except Exception as exc:  # try the next model
            last = exc
            log.warning("timetable image via %s failed: %s", model, exc)
    else:
        raise RuntimeError(f"Could not read the timetable image: {last}")
    out = []
    for c in data.get("classes", []):
        try:
            out.append(make_slot(c.get("course_code", ""), c.get("weekday"), c.get("start"), c.get("end"),
                                 c.get("location", ""), c.get("title", "")))
        except ValueError:
            continue
    return out
