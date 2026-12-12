"""Thread-safe decoupled EventBus separating the agent brain from UI layers."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional

log = logging.getLogger(__name__)


class EventType(str, Enum):
    RUN_STARTED = "run_started"
    STATE_CHANGED = "state_changed"
    PLAN_THOUGHT = "plan_thought"
    TOOL_STARTED = "tool_started"
    TOOL_FINISHED = "tool_finished"
    APPROVAL_REQUESTED = "approval_requested"
    APPROVAL_RESOLVED = "approval_resolved"
    ACTION_UNDONE = "action_undone"
    ASSISTANT_MESSAGE = "assistant_message"
    BUBBLE_NOTICE = "bubble_notice"
    RUN_FINISHED = "run_finished"
    RUN_ERROR = "run_error"
    MEMORY_UPDATED = "memory_updated"
    AUDIO_LEVEL = "audio_level"
    LECTURE_STARTED = "lecture_started"
    LECTURE_CHUNK = "lecture_chunk"
    LECTURE_BOOKMARKED = "lecture_bookmarked"
    LECTURE_STOPPED = "lecture_stopped"
    LECTURE_PROMPT = "lecture_prompt"
    VOICE_STATE = "voice_state"
    MODEL_SWITCHED = "model_switched"
    MOODLE_STATUS = "moodle_status"
    PROACTIVE_ALERT = "proactive_alert"
    # Day-1 shared contract (PRD/MVP plans/README.md): emitted by Tracks A/B, rendered by Track D UI.
    TOKEN_DELTA = "token_delta"            # run_id, text
    STEP_PROGRESS = "step_progress"        # run_id, node, label, iter
    RUBRIC_UPDATED = "rubric_updated"      # assign_id, rubric
    ARTIFACT_UPDATED = "artifact_updated"  # assign_id, rel_path, sha256, status
    POLICY_ADVISORY = "policy_advisory"    # run_id, assign_id, warning


@dataclass(frozen=True)
class Event:
    type: EventType
    payload: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])


EventHandler = Callable[[Event], None]


class EventBus:
    """Minimal thread-safe synchronous pub/sub bus with bounded history.

    Subscribers are invoked outside the internal lock so handlers can safely
    subscribe, unsubscribe, or publish follow-up events without deadlocking.
    """

    def __init__(self, history_size: int = 200):
        self._lock = threading.RLock()
        self._subs: dict[Optional[EventType], list[EventHandler]] = {}
        self._history: deque[Event] = deque(maxlen=max(10, history_size))

    def subscribe(self, event_type: Optional[EventType], handler: EventHandler) -> Callable[[], None]:
        """Register ``handler`` for a specific ``EventType``, or ``None`` for all events."""
        with self._lock:
            bucket = self._subs.setdefault(event_type, [])
            if handler not in bucket:
                bucket.append(handler)

        def _unsubscribe() -> None:
            with self._lock:
                items = self._subs.get(event_type)
                if items and handler in items:
                    items.remove(handler)

        return _unsubscribe

    def publish(self, event_type: EventType, **payload: Any) -> Event:
        ev = Event(type=event_type, payload=dict(payload))
        with self._lock:
            self._history.append(ev)
            targets = list(self._subs.get(event_type, ())) + list(self._subs.get(None, ()))

        for fn in targets:
            try:
                fn(ev)
            except Exception:
                log.exception("EventBus subscriber failed on %s", event_type.value)
        return ev

    def recent(self, limit: int = 50) -> list[Event]:
        with self._lock:
            if limit <= 0:
                return []
            return list(self._history)[-limit:]
