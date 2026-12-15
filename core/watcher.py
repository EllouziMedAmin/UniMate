"""Proactive Moodle watcher: notices changes on its own and tells the student.

Every ``interval`` it syncs Moodle, then:
- compares assignment deadlines before/after the sync -> "new assignment" / "deadline changed" alerts;
- fingerprints announcement-forum posts and sends ONLY new or edited ones to the LLM, which
  extracts dated events (replacement class, room change, exam ...);
- adds high-confidence future events to the LOCAL calendar (one-click undo) and asks the student
  about uncertain ones. Nothing is ever written back to Moodle.

The first run is a baseline: older posts are only remembered, so the student is not flooded.
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
import uuid
from datetime import datetime, timedelta
from typing import Any, Optional

from . import planner
from .announcement_parser import ExtractedEvent, extract_events
from .briefing import format_agenda, format_weekly, log_recent, today_agenda, weekly_review
from .events import EventBus, EventType
from .llm import LLMProvider
from .memory import MemoryStore
from .moodle import MoodleService

log = logging.getLogger(__name__)

PREF_SEEN = "watcher_seen_announcements"
PREF_ACTIONS = "watcher_actions"
PREF_BASELINE = "watcher_baseline_done"
PREF_QUEUED = "proactive_queued"
PREF_LAST_BRIEF = "last_brief_date"
PREF_LAST_WEEKLY = "last_weekly_review"
TICK_S = 60.0
BASELINE_DAYS = 7
MAX_ACTIONS_KEPT = 200
_CODE_RE = re.compile(r"\b([A-Z]{2,4}\d{3})\b")


def short_code(code: str) -> str:
    m = _CODE_RE.search((code or "").upper())
    return m.group(1) if m else (code or "").split(" ")[0][:16]


def _fingerprint(*parts: Any) -> str:
    return hashlib.sha1("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:16]


def _parse_dt(s: str) -> Optional[datetime]:
    try:
        return datetime.strptime((s or "").strip()[:16], "%Y-%m-%d %H:%M")
    except ValueError:
        return None


class ProactiveWatcher:
    def __init__(
        self,
        *,
        memory: MemoryStore,
        moodle: MoodleService,
        provider: LLMProvider,
        bus: EventBus,
        interval_s: float = 1800.0,
        enabled: bool = True,
    ) -> None:
        self.memory = memory
        self.moodle = moodle
        self.provider = provider
        self.bus = bus
        self.interval_s = max(60.0, float(interval_s))
        self.enabled = enabled
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._run_lock = threading.Lock()

    # -- lifecycle -------------------------------------------------------------
    def start(self) -> None:
        if not self.enabled or (self._thread is not None and self._thread.is_alive()):
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="unimate-watcher", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

    def _loop(self) -> None:
        if self._stop.wait(timeout=20.0):  # let startup finish first
            return
        last_check = 0.0
        while not self._stop.is_set():
            now_ts = datetime.now().timestamp()
            if now_ts - last_check >= self.interval_s:
                last_check = now_ts
                try:
                    self.check_once()
                except Exception:
                    log.exception("ProactiveWatcher check failed")
            try:
                self.tick(datetime.now())
            except Exception:
                log.exception("ProactiveWatcher tick failed")
            self._stop.wait(timeout=TICK_S)

    # -- cheap local routines, every minute ----------------------------------------
    def tick(self, now: datetime) -> dict[str, bool]:
        """Morning brief (once a day, first chance after brief_time), weekly review (Sun evening),
        and flushing alerts held back during quiet hours. Local data only, no Moodle/LLM calls."""
        done = {"brief": False, "weekly": False, "flushed": False}
        if planner.in_quiet_hours(self.memory, now):
            return done
        queued = list(self.memory.get_pref(PREF_QUEUED, []) or [])
        if queued:
            self.memory.set_pref(PREF_QUEUED, [])
            for q in queued[-5:]:
                self.bus.publish(EventType.PROACTIVE_ALERT, **q)
            done["flushed"] = True
        prefs = planner.get_prefs(self.memory)
        today = now.strftime("%Y-%m-%d")
        if now.strftime("%H:%M") >= prefs["brief_time"] and self.memory.get_pref(PREF_LAST_BRIEF, "") != today:
            self.memory.set_pref(PREF_LAST_BRIEF, today)
            self.publish_brief(now)
            done["brief"] = True
        week = now.strftime("%G-W%V")
        if now.weekday() == 6 and now.hour >= 19 and self.memory.get_pref(PREF_LAST_WEEKLY, "") != week:
            self.memory.set_pref(PREF_LAST_WEEKLY, week)
            self.bus.publish(EventType.PROACTIVE_ALERT, tag="WEEK", title="Your week ahead",
                             body=format_weekly(weekly_review(self.memory, now=now)), action_id="", kind="info")
            done["weekly"] = True
        return done

    def publish_brief(self, now: Optional[datetime] = None) -> str:
        now = now or datetime.now()
        a = today_agenda(self.memory, now=now)
        body = format_agenda(a)
        self.bus.publish(EventType.PROACTIVE_ALERT, tag="TODAY", title=f"{a['weekday']} {a['date'][5:]}",
                         body=body, action_id="", kind="info")
        return body

    # -- one check -------------------------------------------------------------
    def check_once(self, *, now: Optional[datetime] = None) -> dict[str, Any]:
        """Run one full check. Returns a summary (also used by tests)."""
        if not self._run_lock.acquire(blocking=False):
            return {"skipped": "a check is already running"}
        try:
            return self._check(now or datetime.now())
        finally:
            self._run_lock.release()

    def _check(self, now: datetime) -> dict[str, Any]:
        summary: dict[str, Any] = {"deadline_alerts": 0, "new_announcements": 0, "events_added": 0,
                                   "needs_review": 0, "skipped_past": 0, "llm_calls": 0, "new_materials": 0,
                                   "plan_blocks_proposed": 0, "plan_blocks_moved": 0, "errors": []}
        if not self.moodle.is_configured:
            summary["skipped"] = "Moodle is not configured"
            return summary
        baseline = not bool(self.memory.get_pref(PREF_BASELINE, False))
        summary["baseline"] = baseline

        # 1) Deadlines: diff before/after sync
        before = self._deadline_snapshot()
        mats_before = {m["id"] for m in self.memory.list_materials()}
        # index_catalog=True only lists course files (no download) so new slides can be noticed.
        self.moodle.sync(download_files=False, index_catalog=True, sync_calendar=True)
        after = self._deadline_snapshot()
        if not baseline:
            for did, row in after.items():
                due = _parse_dt(row["due_at"])
                if due is None or due < now:
                    continue
                cc = short_code(row["course_code"])
                if did not in before:
                    if self._alert("NEW", f"New assignment: {cc}", f"{row['title']}\nDue {row['due_at']}", cc=cc, now=now):
                        summary["deadline_alerts"] += 1
                elif before[did]["due_at"] != row["due_at"]:
                    if self._alert("CHANGED", f"Deadline changed: {cc}",
                                   f"{row['title']}\n{before[did]['due_at']} -> {row['due_at']}", cc=cc, now=now):
                        summary["deadline_alerts"] += 1

        # 1b) New course files (slides etc.), grouped per course
        if not baseline:
            by_course: dict[str, list[str]] = {}
            for m in self.memory.list_materials():
                if m["id"] not in mats_before:
                    by_course.setdefault(short_code(m["course_code"]), []).append(m["title"])
            for cc, titles in by_course.items():
                shown = ", ".join(titles[:3]) + (f" +{len(titles) - 3} more" if len(titles) > 3 else "")
                if self._alert("FILES", f"New material: {cc}", f"{len(titles)} new file(s): {shown}", cc=cc, now=now):
                    summary["new_materials"] += len(titles)

        # 2) Announcements: only new/edited posts reach the LLM
        seen: dict[str, str] = dict(self.memory.get_pref(PREF_SEEN, {}) or {})
        for course in self.memory.list_courses(active_only=True):
            mid = str(course.get("moodle_id") or "")
            if not mid.isdigit():
                continue
            try:
                rows = self.moodle.list_forum_discussions(mid, limit=30)
            except Exception as exc:
                summary["errors"].append(f"{course.get('code')}: {exc}")
                continue
            for d in rows:
                if d.get("forum_type") != "news" or not d.get("discussion_id"):
                    continue
                did = d["discussion_id"]
                fp = _fingerprint(d.get("subject"), d.get("preview"), d.get("last_activity"))
                if seen.get(did) == fp:
                    continue
                posted = _parse_dt(d.get("last_activity", "")) or now
                if baseline and posted < now - timedelta(days=BASELINE_DAYS):
                    seen[did] = fp  # remember old posts silently
                    continue
                try:
                    self._process_announcement(course, d, summary, now)
                    seen[did] = fp
                except Exception as exc:
                    log.warning("Announcement %s not processed: %s", did, exc)
                    summary["errors"].append(f"announcement {did}: {exc}")
        self.memory.set_pref(PREF_SEEN, seen)
        if baseline:
            self.memory.set_pref(PREF_BASELINE, True)

        # 3) Study plan: move accepted blocks that now clash, then propose blocks for new deadlines
        for mv in planner.repair(self.memory, now=now):
            summary["plan_blocks_moved"] += 1
            to = ", ".join(t[5:] for t in mv["to"]) or "no free slot found"
            self._alert("MOVED", "Study block moved", f"{mv['title']}\n{mv['from'][5:]} clashed -> {to}", now=now)
        if not baseline:
            # Suggest only for deadlines never offered before; one card per new deadline, not every check.
            offered = set(self.memory.get_pref(planner.PREF_OFFERED, []) or [])
            fresh = {d["id"] for d in self.memory.list_deadlines()} - offered
            props = planner.propose(self.memory, now=now, deadline_ids=fresh) if fresh else []
            if props:
                summary["plan_blocks_proposed"] = len(props)
                pid = planner.new_pending(self.memory, props)
                lines = [f"{p['start_at'][5:]}-{p['end_at'][-5:]} {p['course_code']} {p['deadline_title']}" for p in props[:6]]
                more = f"\n... +{len(props) - 6} more" if len(props) > 6 else ""
                self._alert("PLAN", "Study plan suggestion", "\n".join(lines) + more, action_id=pid, kind="plan", now=now)

        if summary["events_added"] or summary["deadline_alerts"] or summary["plan_blocks_moved"]:
            self.bus.publish(EventType.MEMORY_UPDATED, table="calendar")
        return summary

    def _deadline_snapshot(self) -> dict[str, dict[str, Any]]:
        return {d["id"]: d for d in self.memory.list_deadlines(include_done=True) if str(d.get("id", "")).startswith("mdl_a_")}

    def _process_announcement(self, course: dict[str, Any], disc: dict[str, Any], summary: dict[str, Any], now: datetime) -> None:
        posts = self.moodle.get_discussion_posts(disc["discussion_id"], limit=1)
        first = posts[0] if posts else {}
        posted_at = _parse_dt(first.get("posted_at", "")) or _parse_dt(disc.get("last_activity", "")) or now
        cc = short_code(str(course.get("code") or ""))
        if planner.is_muted(self.memory, cc):
            return  # muted course: don't spend an LLM call on it
        subject = str(first.get("subject") or disc.get("subject") or "")
        summary["new_announcements"] += 1
        summary["llm_calls"] += 1
        events = extract_events(
            self.provider,
            subject=subject,
            message=str(first.get("message") or disc.get("preview") or ""),
            posted_at=posted_at,
            course_code=cc,
            course_name=str(course.get("name") or ""),
            now=now,
        )
        source = f"Moodle announcement '{subject}' ({posted_at.strftime('%Y-%m-%d %H:%M')})"
        for ev in events:
            self._apply(ev, cc, source, summary, now)

    def _apply(self, ev: ExtractedEvent, cc: str, source: str, summary: dict[str, Any], now: Optional[datetime] = None) -> None:
        when = ev.start_at + (f"-{ev.end_at[-5:]}" if ev.end_at else "")
        where = f", {ev.location}" if ev.location else ""
        if ev.status in ("past", "invalid"):
            summary["skipped_past"] += 1
            return
        if ev.status == "needs_review":
            why = "; ".join(ev.problems) or f"confidence {ev.confidence:.0%}"
            self._alert("CHECK", f"{ev.label}? {cc}",
                        f"{when}{where}\nNot added ({why}). From {source}.\n\"{ev.evidence}\"", cc=cc, now=now)
            summary["needs_review"] += 1
            return
        if ev.kind == "class_cancelled":
            day = ev.start_at[:10] if ev.start_at.endswith("00:00") else when
            self._alert("CANCELLED", f"Class cancelled: {cc}", f"{day}{where}\nFrom {source}.", cc=cc, now=now)
            summary["events_added"] += 1
            return
        notes = f"Auto-added by UniMate from {source}.\nQuote: \"{ev.evidence}\""
        if ev.kind == "deadline_change":
            row, prev = self.memory.upsert_deadline(course_code=cc, title=ev.title, due_at=ev.start_at,
                                                    notes=notes, source="announcement")
            aid = self._remember({"type": "deadline", "deadline_id": row["id"], "prev": prev})
            self._alert("DEADLINE", f"Deadline update: {cc}", f"{ev.title}\nDue {ev.start_at}\nFrom {source}.", action_id=aid, cc=cc, now=now)
            summary["events_added"] += 1
            return
        same_time = self.memory.calendar_events_between(ev.start_at, ev.start_at)
        if any(short_code(r.get("course_code", "")) == cc for r in same_time):
            return  # already in the calendar (e.g. edited announcement re-processed)
        row = self.memory.create_calendar_event(title=f"{ev.label}: {ev.title}", start_at=ev.start_at,
                                                end_at=ev.end_at, course_code=cc, location=ev.location,
                                                notes=notes, source="announcement")
        aid = self._remember({"type": "calendar", "event_id": row["id"], "title": row["title"]})
        self._alert(ev.label.upper()[:12], f"{ev.label}: {cc}", f"{when}{where}\nAdded to your calendar.", action_id=aid, cc=cc, now=now)
        summary["events_added"] += 1

    # -- undo & alerts ---------------------------------------------------------
    def _remember(self, action: dict[str, Any]) -> str:
        aid = f"pa_{uuid.uuid4().hex[:10]}"
        actions: dict[str, Any] = dict(self.memory.get_pref(PREF_ACTIONS, {}) or {})
        actions[aid] = action
        if len(actions) > MAX_ACTIONS_KEPT:
            for k in list(actions)[: len(actions) - MAX_ACTIONS_KEPT]:
                actions.pop(k, None)
        self.memory.set_pref(PREF_ACTIONS, actions)
        return aid

    def undo(self, action_id: str) -> tuple[bool, str]:
        actions: dict[str, Any] = dict(self.memory.get_pref(PREF_ACTIONS, {}) or {})
        act = actions.pop(action_id, None)
        if act is None:
            return False, "Nothing to undo."
        if act["type"] == "calendar":
            self.memory.delete_calendar_event(act["event_id"])
            msg = f"Removed '{act.get('title', '')}' from your calendar."
        else:
            self.memory.restore_deadline(act["deadline_id"], act.get("prev"))
            msg = "Deadline change undone."
        self.memory.set_pref(PREF_ACTIONS, actions)
        self.bus.publish(EventType.MEMORY_UPDATED, table="calendar")
        return True, msg

    def _alert(self, tag: str, title: str, body: str, *, action_id: str = "", kind: str = "",
               cc: str = "", now: Optional[datetime] = None) -> bool:
        """Show an alert unless the course is muted; during quiet hours it waits. Returns False if muted."""
        if cc and planner.is_muted(self.memory, cc):
            return False
        now = now or datetime.now()
        kind = kind or ("undo" if action_id else "info")
        payload = {"tag": tag, "title": title, "body": body, "action_id": action_id, "kind": kind,
                   "undoable": kind == "undo"}
        log_recent(self.memory, tag, title, body, now=now, action_id=action_id, kind=kind)
        if planner.in_quiet_hours(self.memory, now):
            q = list(self.memory.get_pref(PREF_QUEUED, []) or [])
            self.memory.set_pref(PREF_QUEUED, (q + [payload])[-20:])
        else:
            self.bus.publish(EventType.PROACTIVE_ALERT, **payload)
        return True

