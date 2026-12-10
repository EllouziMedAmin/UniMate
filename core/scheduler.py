"""Ask-only calendar lecture reminder scheduler.

Privacy rule: NEVER starts recording automatically. When a scheduled class begins,
it emits ``EventType.LECTURE_PROMPT`` so the student chooses ``Start Notes`` or
``Not in class`` (which persists dismissal for that event).
"""

from __future__ import annotations

import logging
import re
import threading
from datetime import datetime, timedelta
from typing import Any, Callable, Optional

from .events import EventBus, EventType
from .memory import MemoryStore

log = logging.getLogger(__name__)


def _parse_event_dt(raw: str) -> Optional[datetime]:
    s = (raw or "").strip().replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s[: len(fmt) + 2].strip(), fmt)
        except ValueError:
            pass
    m = re.match(r"^(\d{4}-\d{2}-\d{2})\s+(\d{2}):(\d{2})", s)
    if m:
        return datetime.strptime(f"{m.group(1)} {m.group(2)}:{m.group(3)}", "%Y-%m-%d %H:%M")
    return None


class LectureReminderScheduler:
    """Periodically checks upcoming calendar lectures and asks the user before recording."""

    PREF_KEY = "dismissed_lecture_prompts"

    def __init__(
        self,
        *,
        memory: MemoryStore,
        bus: EventBus,
        is_enabled: Callable[[], bool],
        is_recording: Callable[[], bool],
        is_sleeping: Callable[[], bool],
        poll_interval_s: float = 30.0,
        lead_minutes: int = 2,
        grace_minutes: int = 15,
    ) -> None:
        self.memory = memory
        self.bus = bus
        self._is_enabled = is_enabled
        self._is_recording = is_recording
        self._is_sleeping = is_sleeping
        self.poll_interval_s = max(5.0, float(poll_interval_s))
        self.lead_minutes = int(lead_minutes)
        self.grace_minutes = int(grace_minutes)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.RLock()
        self._prompted_session: set[str] = set()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="unimate-lecture-sched", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

    def _loop(self) -> None:
        # Short initial delay so startup greeting bubble finishes cleanly first.
        if self._stop.wait(timeout=8.0):
            return
        while not self._stop.is_set():
            try:
                self.check_now()
            except Exception:
                log.exception("LectureReminderScheduler check failed")
            self._stop.wait(timeout=self.poll_interval_s)

    def _load_dismissed(self, today_str: str) -> dict[str, list[str]]:
        raw = self.memory.get_pref(self.PREF_KEY, {})
        if not isinstance(raw, dict):
            return {today_str: []}
        # Prune older dates automatically so preferences stay tiny.
        return {k: list(v) for k, v in raw.items() if k == today_str and isinstance(v, list)}

    def dismiss_event(self, event_id: str) -> None:
        if not event_id:
            return
        today_str = datetime.now().date().isoformat()
        with self._lock:
            self._prompted_session.add(event_id)
            data = self._load_dismissed(today_str)
            bucket = data.setdefault(today_str, [])
            if event_id not in bucket:
                bucket.append(event_id)
            self.memory.set_pref(self.PREF_KEY, data)

    def is_dismissed(self, event_id: str, *, now: Optional[datetime] = None) -> bool:
        today_str = (now or datetime.now()).date().isoformat()
        with self._lock:
            if event_id in self._prompted_session:
                return True
            data = self._load_dismissed(today_str)
            return event_id in data.get(today_str, [])

    def _is_scheduled_event(self, ev: dict[str, Any]) -> bool:
        """Any imported/external calendar event (skips self-study blocks created by UniMate)."""
        return (ev.get("source") or "").lower() != "unimate"

    def check_now(self, *, now: Optional[datetime] = None) -> Optional[dict[str, Any]]:
        """Check calendar events once; returns prompted event dict if a prompt was emitted."""
        if not self._is_enabled() or self._is_recording() or self._is_sleeping():
            return None
        ref = now or datetime.now()
        events = self.memory.list_calendar_events(days_ahead=1)
        for ev in events:
            eid = ev.get("id", "")
            if not eid or self.is_dismissed(eid, now=ref):
                continue
            if not self._is_scheduled_event(ev):
                continue
            start_dt = _parse_event_dt(ev.get("start_at", ""))
            if start_dt is None:
                continue
            window_open = start_dt - timedelta(minutes=self.lead_minutes)
            window_close = start_dt + timedelta(minutes=self.grace_minutes)
            if window_open <= ref <= window_close:
                with self._lock:
                    self._prompted_session.add(eid)
                self._emit_prompt(ev)
                return ev
        return None

    def _emit_prompt(self, ev: dict[str, Any]) -> None:
        self.bus.publish(
            EventType.LECTURE_PROMPT,
            event_id=ev.get("id", ""),
            course_code=ev.get("course_code", "") or "GEN",
            title=ev.get("title", "Scheduled Lecture"),
            start_at=ev.get("start_at", ""),
            location=ev.get("location", ""),
        )
