"""Today's agenda, the morning brief and the weekly review (pure functions over local data)."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Optional

from .memory import MemoryStore
from .planner import PLAN_TAG

PREF_RECENT = "proactive_recent"  # recent alerts written by the watcher
MAX_RECENT = 60


def log_recent(memory: MemoryStore, tag: str, title: str, body: str, *, now: Optional[datetime] = None,
               action_id: str = "", kind: str = "info") -> None:
    items = list(memory.get_pref(PREF_RECENT, []) or [])
    items.append({"ts": (now or datetime.now()).strftime("%Y-%m-%d %H:%M"), "tag": tag, "title": title, "body": body,
                  "action_id": action_id, "kind": kind})
    memory.set_pref(PREF_RECENT, items[-MAX_RECENT:])


def recent_since(memory: MemoryStore, since: datetime) -> list[dict[str, Any]]:
    s = since.strftime("%Y-%m-%d %H:%M")
    return [r for r in (memory.get_pref(PREF_RECENT, []) or []) if r.get("ts", "") >= s]


def _kind(ev: dict[str, Any]) -> str:
    src = (ev.get("source") or "").lower()
    if PLAN_TAG.search(ev.get("notes") or "") or src == "unimate":
        return "study"
    if src == "announcement":
        return "change"
    if src == "timetable":
        return "class"
    return "event"


def _deadlines_due(memory: MemoryStore, start: datetime, end: datetime) -> list[dict[str, Any]]:
    out = []
    for d in memory.list_deadlines():
        try:
            due = datetime.strptime(d["due_at"][:16], "%Y-%m-%d %H:%M")
        except ValueError:
            continue
        if start <= due <= end:
            out.append({**d, "_due": due})
    return sorted(out, key=lambda x: x["_due"])


def today_agenda(memory: MemoryStore, *, now: Optional[datetime] = None) -> dict[str, Any]:
    now = now or datetime.now()
    day = now.strftime("%Y-%m-%d")
    due_times = {d["due_at"][:16] for d in memory.list_deadlines()}
    # Classes and changes only: study blocks and Moodle's duplicate "... is due" events are left out.
    events = [e for e in memory.calendar_events_between(f"{day} 00:00", f"{day} 23:59")
              if _kind(e) != "study" and not ((e.get("source") or "").lower() == "calendar" and e["start_at"][:16] in due_times)]
    items = [{"time": f"{e['start_at'][-5:]}-{(e['end_at'] or '')[-5:]}".rstrip("-"), "title": e["title"],
              "location": e.get("location", ""), "kind": _kind(e), "done": (e["end_at"] or e["start_at"]) < now.strftime("%Y-%m-%d %H:%M")}
             for e in events]
    due = [{"course_code": d["course_code"].split(" ")[0], "title": d["title"], "due_at": d["due_at"],
            "hours_left": round((d["_due"] - now).total_seconds() / 3600, 1)}
           for d in _deadlines_due(memory, now, now + timedelta(hours=48))]
    news = recent_since(memory, now - timedelta(hours=24))
    return {"date": day, "weekday": now.strftime("%A"), "schedule": items, "due_48h": due, "news_24h": news}


def format_agenda(a: dict[str, Any], *, max_lines: int = 14) -> str:
    lines: list[str] = []
    icon = {"class": "•", "change": "!", "study": "✎", "event": "•"}
    for it in a["schedule"]:
        loc = f" @ {it['location']}" if it["location"] and it["location"] != "Self-Study" else ""
        lines.append(f"{icon.get(it['kind'], '•')} {it['time']} {it['title']}{loc}" + (" ✓" if it["done"] else ""))
    if not a["schedule"]:
        lines.append("No classes or events today.")
    for d in a["due_48h"]:
        lines.append(f"⏰ {d['course_code']} {d['title']} - due {d['due_at'][5:]} ({d['hours_left']:.0f}h)")
    for n in a["news_24h"][-3:]:
        lines.append(f"📣 {n['title']}")
    if len(lines) > max_lines:
        lines = lines[: max_lines - 1] + [f"... and {len(lines) - max_lines + 1} more"]
    return "\n".join(lines)


def weekly_review(memory: MemoryStore, *, now: Optional[datetime] = None) -> dict[str, Any]:
    now = now or datetime.now()
    nxt = now + timedelta(days=7)
    events = memory.calendar_events_between(now.strftime("%Y-%m-%d %H:%M"), nxt.strftime("%Y-%m-%d 23:59"))
    return {
        "due_next_week": [{"course_code": d["course_code"].split(" ")[0], "title": d["title"], "due_at": d["due_at"]}
                          for d in _deadlines_due(memory, now, nxt)],
        "classes_next_week": sum(1 for e in events if _kind(e) == "class"),
        "changes_next_week": [e["title"] + f" ({e['start_at'][5:]})" for e in events if _kind(e) == "change"],
        "study_hours_planned": round(sum(
            (datetime.strptime(e["end_at"][:16], "%Y-%m-%d %H:%M") - datetime.strptime(e["start_at"][:16], "%Y-%m-%d %H:%M")).total_seconds()
            for e in events if _kind(e) == "study" and e.get("end_at")) / 3600, 1),
        "this_week_updates": [r["title"] for r in recent_since(memory, now - timedelta(days=7))],
    }


def format_weekly(w: dict[str, Any]) -> str:
    lines = [f"Next 7 days: {len(w['due_next_week'])} deadline(s), {w['classes_next_week']} class(es), "
             f"{w['study_hours_planned']}h study planned."]
    lines += [f"⏰ {d['course_code']} {d['title']} - {d['due_at'][5:]}" for d in w["due_next_week"][:6]]
    lines += [f"! {c}" for c in w["changes_next_week"][:3]]
    if w["this_week_updates"]:
        lines.append(f"This week: {len(w['this_week_updates'])} update(s), e.g. {w['this_week_updates'][-1]}")
    return "\n".join(lines)
