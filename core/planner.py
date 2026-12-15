"""Deterministic study planner + remembered study preferences.

The *algorithm* decides when to study (deadline order, effort estimate, free time, your rules);
the LLM is only used elsewhere to explain plans in words. Plans are proposals until accepted.

Plan blocks are ordinary local calendar events (source "unimate", like other study blocks) tagged
"[plan:<deadline_id>]" in notes, so they can be found and moved when something new collides with them.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timedelta
from typing import Any, Optional

from .memory import MemoryStore

PREF_PREFS = "study_prefs"
PREF_PENDING = "planner_pending"
PREF_OFFERED = "planner_offered"
PREF_DECLINED = "planner_declined"
PLAN_TAG = re.compile(r"\[plan:([^\]]+)\]")
HORIZON_DAYS = 14

DEFAULT_PREFS: dict[str, Any] = {
    "study_start": "09:00",      # earliest study block
    "study_end": "19:00",        # no study blocks ending after this
    "max_hours_per_day": 3,      # total planned study per day
    "block_minutes": 60,
    "weekend_study": True,
    "muted_courses": [],         # no alerts or plans for these
    "quiet_start": "23:00",      # no pop-up alerts in this window (they wait)
    "quiet_end": "07:00",
    "brief_time": "07:30",       # morning brief, once per day
}
PREF_DESCRIPTIONS = {
    "study_start": "earliest time a study block may start (HH:MM)",
    "study_end": "latest time a study block may end (HH:MM)",
    "max_hours_per_day": "max planned study hours per day (1-8)",
    "block_minutes": "length of one study block in minutes (30-180)",
    "weekend_study": "allow study blocks on Sat/Sun (true/false)",
    "muted_courses": "course codes to never alert or plan for (list)",
    "quiet_start": "start of quiet hours for pop-ups (HH:MM)",
    "quiet_end": "end of quiet hours (HH:MM)",
    "brief_time": "time of the daily morning brief (HH:MM)",
}


def _hm(s: str) -> int:
    h, m = str(s).split(":")
    return int(h) * 60 + int(m)


def get_prefs(memory: MemoryStore) -> dict[str, Any]:
    from . import profile  # study window & block length live in the student profile

    p = dict(DEFAULT_PREFS)
    p.update({k: v for k, v in (memory.get_pref(PREF_PREFS, {}) or {}).items() if k in DEFAULT_PREFS})
    prof = profile.get_profile(memory)
    for pkey, key in profile.PLANNER_KEYS.items():
        p[key] = prof[pkey]
    return p


def set_pref_value(memory: MemoryStore, key: str, value: Any) -> tuple[Any, Any]:
    """Validate and store one preference. Returns (old, new)."""
    if key not in DEFAULT_PREFS:
        raise ValueError(f"Unknown preference '{key}'. Known: {', '.join(DEFAULT_PREFS)}")
    if key in ("study_start", "study_end", "quiet_start", "quiet_end", "brief_time"):
        m = re.match(r"^(\d{1,2}):(\d{2})$", str(value).strip())
        if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
            raise ValueError("Use HH:MM, e.g. 22:00")
        value = f"{int(m.group(1)):02d}:{m.group(2)}"
    elif key == "max_hours_per_day":
        value = max(1, min(8, int(value)))
    elif key == "block_minutes":
        value = max(30, min(180, int(value)))
    elif key == "weekend_study":
        value = str(value).strip().lower() in ("1", "true", "yes", "on")
    elif key == "muted_courses":
        items = value if isinstance(value, list) else re.split(r"[,\s]+", str(value))
        value = sorted({str(x).strip().upper() for x in items if str(x).strip()})
    old = get_prefs(memory)[key]
    from . import profile

    pkey = next((pk for pk, k in profile.PLANNER_KEYS.items() if k == key), None)
    if pkey:
        profile.update_profile(memory, **{pkey: value})
        return old, value
    stored = dict(memory.get_pref(PREF_PREFS, {}) or {})
    stored[key] = value
    memory.set_pref(PREF_PREFS, stored)
    return old, value


def is_muted(memory: MemoryStore, course_code: str) -> bool:
    cc = (course_code or "").upper()
    return bool(cc) and any(cc.startswith(m) or m.startswith(cc) for m in get_prefs(memory)["muted_courses"])


def in_quiet_hours(memory: MemoryStore, now: datetime) -> bool:
    p = get_prefs(memory)
    t, a, b = now.hour * 60 + now.minute, _hm(p["quiet_start"]), _hm(p["quiet_end"])
    return (a <= t < b) if a < b else (t >= a or t < b)


def estimate_hours(deadline: dict[str, Any]) -> tuple[int, str]:
    """Rough effort estimate from the title; explained so the student can override it."""
    t = (deadline.get("title") or "").lower()
    if any(k in t for k in ("project", "report", "essay", "thesis", "presentation", "proposal")):
        return 4, "project/report-type work"
    if any(k in t for k in ("exam", "midterm", "final", "test")):
        return 4, "exam preparation"
    if any(k in t for k in ("quiz", "lab", "tutorial", "worksheet", "exercise")):
        return 1, "short exercise"
    return 2, "regular assignment"


def _busy(memory: MemoryStore, start: datetime, end: datetime) -> list[tuple[datetime, datetime, dict]]:
    out = []
    for ev in memory.calendar_events_between(start.strftime("%Y-%m-%d 00:00"), end.strftime("%Y-%m-%d 23:59")):
        try:
            s = datetime.strptime(ev["start_at"][:16], "%Y-%m-%d %H:%M")
            e = datetime.strptime((ev["end_at"] or ev["start_at"])[:16], "%Y-%m-%d %H:%M")
        except ValueError:
            continue
        out.append((s, max(e, s + timedelta(minutes=1)), ev))
    return out


def planned_hours(memory: MemoryStore, deadline_id: str, *, after: datetime) -> float:
    total = 0.0
    for s, e, ev in _busy(memory, after, after + timedelta(days=60)):
        m = PLAN_TAG.search(ev.get("notes") or "")
        if m and m.group(1) == deadline_id and s >= after:
            total += (e - s).total_seconds() / 3600
    return total


def propose(memory: MemoryStore, *, now: Optional[datetime] = None, deadline_ids: Optional[set[str]] = None,
            include_declined: bool = False) -> list[dict[str, Any]]:
    """Propose study blocks for open deadlines in the next HORIZON_DAYS that are not yet covered.

    Earliest deadline first; at most one block per deadline per day, so work is spread out;
    never overlaps a class/event; respects study hours, daily cap, weekends and muted courses;
    every block ends at least 12 h before its deadline.
    """
    now = now or datetime.now()
    p = get_prefs(memory)
    block = timedelta(minutes=int(p["block_minutes"]))
    declined = set(memory.get_pref(PREF_DECLINED, []) or [])
    deadlines = []
    for d in memory.list_deadlines():
        try:
            due = datetime.strptime(d["due_at"][:16], "%Y-%m-%d %H:%M")
        except ValueError:
            continue
        if not (now + timedelta(hours=12) < due <= now + timedelta(days=HORIZON_DAYS)):
            continue
        if deadline_ids is not None and d["id"] not in deadline_ids:
            continue
        if (d["id"] in declined and not include_declined) or is_muted(memory, d["course_code"]):
            continue
        need, why = estimate_hours(d)
        remaining = need - planned_hours(memory, d["id"], after=now)
        if remaining > 0.01:
            deadlines.append((due, d, remaining, need, why))
    deadlines.sort(key=lambda x: x[0])
    if not deadlines:
        return []

    horizon_end = max(x[0] for x in deadlines)
    busy = [(s, e) for s, e, _ in _busy(memory, now, horizon_end)]
    used_per_day: dict[str, float] = {}
    for s, e, ev in _busy(memory, now, horizon_end):
        if PLAN_TAG.search(ev.get("notes") or ""):
            used_per_day[s.date().isoformat()] = used_per_day.get(s.date().isoformat(), 0) + (e - s).total_seconds() / 3600

    proposals: list[dict[str, Any]] = []
    for due, d, remaining, need, why in deadlines:
        day = now.date() if now.hour * 60 + now.minute < _hm(p["study_end"]) - 60 else now.date() + timedelta(days=1)
        last_end = due - timedelta(hours=12)
        while remaining > 0.01 and day <= last_end.date():
            ds = day.isoformat()
            if (day.weekday() < 5 or p["weekend_study"]) and used_per_day.get(ds, 0) + block.total_seconds() / 3600 <= p["max_hours_per_day"]:
                t = datetime.combine(day, datetime.min.time()) + timedelta(minutes=_hm(p["study_start"]))
                day_end = datetime.combine(day, datetime.min.time()) + timedelta(minutes=_hm(p["study_end"]))
                t = max(t, (now + timedelta(minutes=30)).replace(second=0, microsecond=0)) if day == now.date() else t
                if t.minute % 15:
                    t += timedelta(minutes=15 - t.minute % 15)
                while t + block <= min(day_end, last_end):
                    clash = next((e for s, e in busy if s < t + block and t < e), None)
                    if clash is None:
                        cc = (d["course_code"] or "").split(" ")[0]
                        proposals.append({
                            "deadline_id": d["id"], "course_code": cc, "deadline_title": d["title"],
                            "due_at": d["due_at"], "start_at": t.strftime("%Y-%m-%d %H:%M"),
                            "end_at": (t + block).strftime("%Y-%m-%d %H:%M"),
                            "reason": f"{need}h estimated ({why}); due {d['due_at']}",
                        })
                        busy.append((t, t + block))
                        used_per_day[ds] = used_per_day.get(ds, 0) + block.total_seconds() / 3600
                        remaining -= block.total_seconds() / 3600
                        break
                    t = clash + timedelta(minutes=15)
            day += timedelta(days=1)
    return proposals


def apply(memory: MemoryStore, proposals: list[dict[str, Any]], *, now: Optional[datetime] = None) -> list[str]:
    """Write proposed blocks to the local calendar. Returns created event ids.

    Re-checks the calendar at write time, so an old or repeated suggestion can never
    stack blocks: a block is skipped if it overlaps anything already in the calendar,
    or if its deadline already has enough study time planned.
    """
    now = now or datetime.now()
    ids = []
    remaining: dict[str, float] = {}
    for pr in proposals:
        try:
            s = datetime.strptime(pr["start_at"][:16], "%Y-%m-%d %H:%M")
            e = datetime.strptime(pr["end_at"][:16], "%Y-%m-%d %H:%M")
        except (KeyError, ValueError):
            continue
        did = pr["deadline_id"]
        if did not in remaining:
            need, _ = estimate_hours({"title": pr.get("deadline_title", "")})
            remaining[did] = need - planned_hours(memory, did, after=now)
        if remaining[did] <= 0.01 or s < now:
            continue
        if any(bs < e and s < be for bs, be, _ in _busy(memory, s, e)):
            continue
        eid = f"ev_plan_{uuid.uuid4().hex[:8]}"
        memory.put_calendar_event(
            event_id=eid, title=f"Study: {pr['course_code']} {pr['deadline_title']}"[:120],
            start_at=pr["start_at"], end_at=pr["end_at"], source="unimate", course_code=pr["course_code"],
            location="Self-Study", notes=f"[plan:{did}] Planned by UniMate. {pr['reason']}",
        )
        remaining[did] -= (e - s).total_seconds() / 3600
        ids.append(eid)
    return ids


def clear_future_blocks(memory: MemoryStore, *, now: Optional[datetime] = None) -> int:
    """Delete every UniMate study block that has not started yet. Classes and deadlines are untouched."""
    now = now or datetime.now()
    n = 0
    for s, _e, ev in _busy(memory, now, now + timedelta(days=HORIZON_DAYS + 60)):
        if s >= now and PLAN_TAG.search(ev.get("notes") or ""):
            memory.delete_calendar_event(ev["id"])
            n += 1
    return n


def repair(memory: MemoryStore, *, now: Optional[datetime] = None) -> list[dict[str, Any]]:
    """Move future plan blocks that now collide with a class/event (e.g. a new replacement class).

    The student already accepted these plans, so moving them keeps that decision. Returns moves.
    """
    now = now or datetime.now()
    rows = _busy(memory, now, now + timedelta(days=HORIZON_DAYS + 1))
    fixed = [(s, e) for s, e, ev in rows if not PLAN_TAG.search(ev.get("notes") or "")]
    moves = []
    for s, e, ev in rows:
        m = PLAN_TAG.search(ev.get("notes") or "")
        if not m or s < now or not any(fs < e and s < fe for fs, fe in fixed):
            continue
        memory.delete_calendar_event(ev["id"])
        new = propose(memory, now=now, deadline_ids={m.group(1)}, include_declined=True)
        apply(memory, new, now=now)
        moves.append({"title": ev["title"], "from": ev["start_at"], "to": [n["start_at"] for n in new]})
    return moves


def new_pending(memory: MemoryStore, proposals: list[dict[str, Any]]) -> str:
    pid = f"pl_{uuid.uuid4().hex[:8]}"
    # Only one suggestion is open at a time: a new one replaces the old, so old cards can't add twice.
    memory.set_pref(PREF_PENDING, {pid: proposals})
    offered = set(memory.get_pref(PREF_OFFERED, []) or [])
    offered.update(p["deadline_id"] for p in proposals)
    memory.set_pref(PREF_OFFERED, sorted(offered)[-300:])
    return pid


def accept_pending(memory: MemoryStore, pid: str) -> tuple[bool, str]:
    pending = dict(memory.get_pref(PREF_PENDING, {}) or {})
    props = pending.pop(pid, None)
    memory.set_pref(PREF_PENDING, pending)
    if not props:
        return False, "That plan is no longer pending."
    added = apply(memory, props)
    if not added:
        return True, "Nothing added: those times are taken or the work is already planned."
    return True, f"Added {len(added)} study block(s) to your calendar."


def decline_pending(memory: MemoryStore, pid: str) -> str:
    pending = dict(memory.get_pref(PREF_PENDING, {}) or {})
    props = pending.pop(pid, None) or []
    memory.set_pref(PREF_PENDING, pending)
    declined = set(memory.get_pref(PREF_DECLINED, []) or [])
    declined.update(p["deadline_id"] for p in props)
    memory.set_pref(PREF_DECLINED, sorted(declined)[-300:])
    return "OK, I won't plan those deadlines automatically. Ask me any time."
