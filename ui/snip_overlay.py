"""Lightweight Qt screen region capture overlay for multimodal Screen Snip (SPEC-03/04)."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent, QMouseEvent, QPainter, QPaintEvent, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QWidget


class SnipOverlay(QWidget):
    """Full-screen frozen-desktop rubber-band selector that saves a PNG snip."""

    snipped = Signal(str)
    cancelled = Signal()

    def __init__(self, save_dir: Path | str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._save_dir = Path(save_dir)
        self._screenshot: Optional[QPixmap] = None
        self._origin: Optional[QPoint] = None
        self._current: Optional[QPoint] = None
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def start(self) -> bool:
        """Grab the screen and open the snip overlay."""
        screen = QApplication.primaryScreen()
        if screen is None:
            self.cancelled.emit()
            return False
        self._screenshot = screen.grabWindow(0)
        geom = screen.geometry()
        self.setGeometry(geom)
        self.showFullScreen()
        self.raise_()
        self.activateWindow()
        return True

    def _selection_rect(self) -> QRect:
        if self._origin is None or self._current is None:
            return QRect()
        return QRect(self._origin, self._current).normalized()

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        if self._screenshot is not None:
            painter.drawPixmap(self.rect(), self._screenshot)
        painter.fillRect(self.rect(), QColor(0, 0, 0, 110))
        sel = self._selection_rect()
        if not sel.isNull() and sel.width() > 2 and sel.height() > 2:
            if self._screenshot is not None:
                dpr = self._screenshot.devicePixelRatio() or 1.0
                src = QRect(
                    int(sel.x() * dpr),
                    int(sel.y() * dpr),
                    int(sel.width() * dpr),
                    int(sel.height() * dpr),
                )
                painter.drawPixmap(sel, self._screenshot, src)
            painter.setPen(QPen(QColor("#38bdf8"), 2))
            painter.drawRect(sel)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.RightButton:
            self.close()
            self.cancelled.emit()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._origin = event.position().toPoint()
            self._current = self._origin
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._origin is not None:
            self._current = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._origin is None:
            return
        self._current = event.position().toPoint()
        sel = self._selection_rect()
        self._origin = None
        if sel.width() < 8 or sel.height() < 8 or self._screenshot is None:
            self.close()
            self.cancelled.emit()
            return

        dpr = self._screenshot.devicePixelRatio() or 1.0
        src = QRect(
            int(sel.x() * dpr),
            int(sel.y() * dpr),
            int(sel.width() * dpr),
            int(sel.height() * dpr),
        )
        cropped = self._screenshot.copy(src)
        self._save_dir.mkdir(parents=True, exist_ok=True)
        out_path = self._save_dir / f"snip_{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
        ok = cropped.save(str(out_path), "PNG")
        self.close()
        if ok:
            self.snipped.emit(str(out_path))
        else:
            self.cancelled.emit()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.close()
            self.cancelled.emit()
            return
        super().keyPressEvent(event)
