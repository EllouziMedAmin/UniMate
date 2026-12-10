"""Thread-safe bridge forwarding core EventBus events onto the Qt GUI main thread."""

from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import QObject, Qt, Signal

from core.events import Event, EventBus


class QtEventBridge(QObject):
    """Subscribes to ``EventBus`` on any worker thread and re-emits on the Qt main thread."""

    event_received = Signal(object)

    def __init__(self, bus: EventBus, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._bus = bus
        self._unsub: Optional[Callable[[], None]] = bus.subscribe(None, self._forward)

    def _forward(self, event: Event) -> None:
        # Qt queues Signal emission automatically across threads to the receiver's thread.
        try:
            self.event_received.emit(event)
        except RuntimeError:
            # Underlying C++ QObject already destroyed during shutdown.
            pass

    def connect_handler(self, slot: Callable[[Event], None]) -> None:
        self.event_received.connect(slot, Qt.AutoConnection)

    def close(self) -> None:
        if self._unsub is not None:
            self._unsub()
            self._unsub = None
