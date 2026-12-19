"""Minimal frameless 2D desktop mascot + clean Chat & Settings overlays."""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import re
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

from PySide6.QtCore import QEvent, QPoint, QRectF, Qt, QTimer, QUrl
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QGuiApplication,
    QIcon,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizeGrip,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QSystemTrayIcon,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from core.audio import AUDIO_SOURCES, list_input_devices, list_loopback_devices, loopback_available
from core.events import Event, EventType
from core.lecture import format_mmss
from core.notifications import strip_markdown_for_plain
from core.profile import (
    ASSIST_MODES,
    CITATION_STYLES,
    MAJORS,
    PREF_GRAB,
    PREF_GTCRN,
    get_assist_mode,
    get_flag,
    get_profile,
    set_assist_mode,
    set_flag,
    update_profile,
)
from core.tts import GEMINI_TTS_VOICES, TTS_MODES, sanitize_text_for_speech, tts_cache_key
from core.voice_commands import find_gtcrn_model

from .mascot_canvas import MascotCanvas
from .qt_bridge import QtEventBridge
from .rich_text import render_markdown_latex_html, render_notification_html
from .states import MascotState, THEMES, TOOL_BADGES
from .assignments_panel import AssignmentsPage
from .dashboard_panel import DashboardPage

if TYPE_CHECKING:
    from core.runtime import AgentRuntime

APP_NAME = "UniMate"

GLASS_STYLE = """
QLabel { color: #f4f4f5; font: 9pt "Segoe UI"; background: transparent; }
QToolTip {
    color: #f4f4f5; background: #121318; border: 1px solid rgba(255,255,255,28);
    padding: 4px 8px; border-radius: 6px; font: 8.1pt "Segoe UI";
}
QLabel#title { color: #ffffff; font: 600 9.6pt "Segoe UI"; }
QLabel#muted { color: #8e8e98; font: 8.0pt "Segoe UI"; }
QLabel#section { color: #71717a; font: 700 7.2pt "Segoe UI"; letter-spacing: 0.7px; }
QLabel#badge {
    color: #e4e4e7; background: rgba(255,255,255,16); border-radius: 6px;
    padding: 1px 6px; font: 600 7.1pt "Segoe UI";
}
QLabel#badgeWarn {
    color: #fde68a; background: rgba(245,158,11,42); border-radius: 6px;
    padding: 1px 6px; font: 600 7.1pt "Segoe UI";
}
QLabel#badgeRev {
    color: #bae6fd; background: rgba(56,189,248,34); border-radius: 6px;
    padding: 1px 6px; font: 600 7.1pt "Segoe UI";
}
QLabel#badgeErr {
    color: #fecaca; background: rgba(239,68,68,52); border-radius: 6px;
    padding: 1px 6px; font: 600 7.1pt "Segoe UI";
}
QToolButton {
    color: #e4e4e7; background: rgba(255,255,255,12); border: none; border-radius: 12px;
    min-width: 24px; max-width: 24px; min-height: 24px; max-height: 24px;
    font: 9pt "Segoe UI Symbol"; padding: 0;
}
QToolButton:hover { background: rgba(255,255,255,28); color: #ffffff; }
QToolButton[active="true"] { background: #f4f4f5; color: #09090b; }
QToolButton[recording="true"] { background: #ef4444; color: #ffffff; }
QPushButton {
    color: #e4e4e7; background: rgba(255,255,255,11);
    border: 1px solid rgba(255,255,255,18); border-radius: 8px;
    padding: 5px 10px; font: 8.2pt "Segoe UI";
}
QPushButton:hover { background: rgba(255,255,255,22); color: #ffffff; }
QPushButton:disabled { color: #71717a; background: rgba(255,255,255,6); border-color: rgba(255,255,255,10); }
QPushButton:checked {
    background: #f4f4f5; color: #09090b; border: 1px solid #ffffff; font-weight: 600;
}
QPushButton#primary {
    background: #f4f4f5; color: #09090b; border: none; font: 600 8.2pt "Segoe UI";
    padding: 6px 12px; border-radius: 8px;
}
QPushButton#primary:hover { background: #ffffff; }
QPushButton#voiceBtn {
    color: #e4e4e7; background: rgba(255,255,255,12);
    border: 1px solid rgba(255,255,255,20); border-radius: 8px;
    padding: 5px 0; font: 9pt "Segoe UI Symbol";
    min-width: 30px; max-width: 30px;
}
QPushButton#voiceBtn:hover { background: rgba(255,255,255,24); color: #ffffff; }
QPushButton#voiceBtn[active="true"] { background: #ef4444; color: #ffffff; border-color: #f87171; }
QPushButton#smallBtn {
    color: #d4d4d8; background: rgba(255,255,255,9);
    border: 1px solid rgba(255,255,255,16); border-radius: 7px;
    padding: 3px 8px; font: 7.7pt "Segoe UI";
}
QPushButton#smallBtn:hover { background: rgba(255,255,255,20); color: #ffffff; }
QPushButton#smallBtn:disabled { color: #63636e; background: rgba(255,255,255,5); border-color: rgba(255,255,255,10); }
QPushButton#recStop {
    color: #fecaca; background: rgba(239,68,68,46);
    border: 1px solid rgba(248,113,113,90); border-radius: 6px;
    padding: 2px 8px; font: 600 7.4pt "Segoe UI";
}
QPushButton#recStop:hover { background: rgba(239,68,68,85); color: #ffffff; }
QPushButton#tabBtn {
    color: #a1a1aa; background: transparent; border: none; border-radius: 7px;
    padding: 4px 8px; font: 600 8.0pt "Segoe UI";
}
QPushButton#tabBtn:hover { color: #f4f4f5; }
QPushButton#tabBtn:checked { background: rgba(255,255,255,20); color: #ffffff; }
QLineEdit {
    color: #ffffff; background: rgba(255,255,255,10);
    border: 1px solid rgba(255,255,255,20); border-radius: 9px;
    padding: 6px 10px; font: 8.5pt "Segoe UI";
    selection-background-color: rgba(255,255,255,48);
}
QLineEdit:focus { border: 1px solid rgba(255,255,255,65); background: rgba(255,255,255,14); }
QComboBox {
    color: #f4f4f5; background: rgba(255,255,255,10);
    border: 1px solid rgba(255,255,255,20); border-radius: 8px;
    padding: 4px 10px; font: 8.1pt "Segoe UI";
}
QComboBox:hover { border-color: rgba(255,255,255,44); }
QComboBox:disabled { color: #63636e; background: rgba(255,255,255,5); border-color: rgba(255,255,255,10); }
QComboBox::drop-down { border: none; width: 20px; }
QComboBox QAbstractItemView {
    background: #14161c; color: #f4f4f5; border: 1px solid rgba(255,255,255,28);
    selection-background-color: rgba(255,255,255,22); selection-color: #ffffff;
    outline: 0; padding: 3px;
}
QFrame#tabBar {
    background: rgba(255,255,255,8); border: 1px solid rgba(255,255,255,14); border-radius: 9px;
}
QFrame#recBar {
    background: rgba(239,68,68,24); border: 1px solid rgba(248,113,113,66); border-radius: 9px;
}
QFrame#approvalBar {
    background: rgba(245,158,11,18); border: 1px solid rgba(245,158,11,72); border-radius: 10px;
}
QFrame#card {
    background: rgba(255,255,255,7); border: 1px solid rgba(255,255,255,14); border-radius: 10px;
}
QFrame#userMsg {
    background: rgba(255,255,255,16); border: 1px solid rgba(255,255,255,22); border-radius: 10px;
}
QFrame#botMsg {
    background: rgba(255,255,255,7); border: 1px solid rgba(255,255,255,13); border-radius: 10px;
}
QCheckBox { color: #d4d4d8; font: 8.1pt "Segoe UI"; spacing: 6px; background: transparent; }
QCheckBox::indicator {
    width: 13px; height: 13px; border-radius: 4px;
    border: 1px solid rgba(255,255,255,58); background: rgba(255,255,255,10);
}
QCheckBox::indicator:hover { border-color: rgba(255,255,255,110); }
QCheckBox::indicator:checked { background: #f4f4f5; border-color: #ffffff; }
QScrollArea { background: transparent; border: none; }
QScrollArea > QWidget > QWidget { background: transparent; }
QScrollBar:vertical { background: transparent; width: 5px; margin: 2px 0; }
QScrollBar::handle:vertical { background: rgba(255,255,255,34); border-radius: 2px; min-height: 20px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
QSlider::groove:horizontal { height: 4px; background: rgba(255,255,255,24); border-radius: 2px; }
QSlider::sub-page:horizontal { background: #f4f4f5; border-radius: 2px; }
QSlider::handle:horizontal {
    background: #ffffff; width: 13px; height: 13px; margin: -5px 0; border-radius: 6px;
}
QMenu {
    background: #121318; color: #f4f4f5; border: 1px solid rgba(255,255,255,24);
    border-radius: 10px; padding: 5px; font: 8.8pt "Segoe UI";
}
QMenu::item { padding: 5px 14px; border-radius: 6px; }
QMenu::item:selected { background: rgba(255,255,255,18); }
QMenu::separator { height: 1px; background: rgba(255,255,255,14); margin: 4px 8px; }
"""


log = logging.getLogger(__name__)

_CONVERSATION_THEMES: tuple[str, ...] = ("General", "Career & CV", "Coursework", "Research", "Study Plan")

_FILE_EXT_PAT = r"(?:pdf|docx|pptx|tex|html|htm|md|markdown|txt|csv|json|eml|py|ipynb)"
_QUOTED_PATH_RE = re.compile(rf"[`\"']([^`\"'\n]+?\.{_FILE_EXT_PAT})[`\"']", re.IGNORECASE)
_WIN_PATH_IN_TEXT_RE = re.compile(rf"([A-Za-z]:\\[^\n`\"'<>|*?]+?\.{_FILE_EXT_PAT})", re.IGNORECASE)
_REL_DATA_PATH_RE = re.compile(rf"\b((?:data|career)[/\\][^\s`\"'<>|*?]+?\.{_FILE_EXT_PAT})\b", re.IGNORECASE)


def _extract_existing_local_files(
    raw_text: str,
    *,
    extra_paths: Optional[list[str]] = None,
    root_dir: Optional[Path] = None,
    data_dir: Optional[Path] = None,
) -> list[Path]:
    """Resolve existing generated/referenced local files from turn metadata or markdown text."""
    candidates: list[str] = list(extra_paths or [])
    txt = raw_text or ""
    for pat in (_QUOTED_PATH_RE, _WIN_PATH_IN_TEXT_RE, _REL_DATA_PATH_RE):
        candidates.extend(m.group(1) for m in pat.finditer(txt))

    found: list[Path] = []
    seen: set[str] = set()
    for raw in candidates:
        clean = (raw or "").strip().strip(".,;:)")
        if not clean or clean.startswith(("http://", "https://")):
            continue
        p = Path(clean)
        trials: list[Path] = [p]
        if not p.is_absolute():
            if data_dir is not None:
                trials.append(data_dir / clean)
            if root_dir is not None:
                trials.append(root_dir / clean)
        for cand in trials:
            try:
                res = cand.resolve()
                if res.is_file():
                    key = str(res).lower()
                    if key not in seen:
                        seen.add(key)
                        found.append(res)
                    break
            except OSError:
                continue
        if len(found) >= 4:
            break
    return found


def _open_path_on_pc(path: Path) -> None:
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve())))


def _handle_chat_link(href: str) -> None:
    """Open chat links safely: web links externally, local paths only when the file really exists."""
    raw = urllib.parse.unquote(str(href or "").strip())
    if not raw:
        return
    low = raw.lower()
    if low.startswith(("http://", "https://", "mailto:")):
        QDesktopServices.openUrl(QUrl(href))
        return
    if low.startswith("file:///"):
        raw = urllib.parse.unquote(QUrl(href).toLocalFile())
    try:
        p = Path(raw)
        if p.is_file() or p.is_dir():
            _open_path_on_pc(p)
        else:
            log.info("Ignored chat link to a missing local file: %s", raw)
    except OSError:
        pass


def _reveal_path_in_folder(path: Path) -> None:
    res = path.resolve()
    if sys.platform == "win32":
        try:
            subprocess.Popen(["explorer", "/select,", str(res)])
            return
        except Exception:
            pass
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(res.parent)))


@contextlib.contextmanager
def pause_topmost_windows(widgets: Optional[list[Optional[QWidget]]] = None):
    """Temporarily lower UniMate topmost windows so native OS dialogs open cleanly on top."""
    lowered: list[QWidget] = []
    use_win32 = sys.platform == "win32" and os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen"
    targets = widgets if widgets is not None else list(QApplication.topLevelWidgets())
    if use_win32:
        user32 = ctypes.windll.user32
        for w in targets:
            try:
                if w is not None and w.isVisible() and (w.windowFlags() & Qt.WindowStaysOnTopHint):
                    user32.SetWindowPos(int(w.winId()), -2, 0, 0, 0, 0, 0x0013)
                    lowered.append(w)
            except Exception:
                pass
    try:
        yield
    finally:
        if use_win32:
            user32 = ctypes.windll.user32
            for w in lowered:
                try:
                    if w.isVisible():
                        user32.SetWindowPos(int(w.winId()), -1, 0, 0, 0, 0, 0x0013)
                except Exception:
                    pass


class _FilePreviewDialog(QDialog):
    """Non-modal dark-themed in-app document viewer positioned beside the drawer."""

    def __init__(self, file_path: Path, parent: Optional[QWidget] = None):
        super().__init__(None, Qt.Window | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        self.file_path = file_path.resolve()
        self.setWindowTitle(f"{APP_NAME} — {self.file_path.name}")
        self.resize(620, 700)
        self.setStyleSheet(GLASS_STYLE + " QDialog { background: #0d0e13; color: #f4f4f5; }")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)

        hdr = QHBoxLayout()
        hdr.setSpacing(6)
        title_lbl = QLabel(self.file_path.name, objectName="title")
        title_lbl.setWordWrap(True)
        hdr.addWidget(title_lbl, 1)

        btn_open = QPushButton("↗ Open on PC", objectName="primary")
        btn_open.setCursor(Qt.PointingHandCursor)
        btn_open.clicked.connect(lambda: _open_path_on_pc(self.file_path))
        hdr.addWidget(btn_open)

        btn_dir = QPushButton("Folder", objectName="smallBtn")
        btn_dir.setCursor(Qt.PointingHandCursor)
        btn_dir.clicked.connect(lambda: _reveal_path_in_folder(self.file_path))
        hdr.addWidget(btn_dir)

        btn_close = QPushButton("Close", objectName="smallBtn")
        btn_close.setCursor(Qt.PointingHandCursor)
        btn_close.clicked.connect(self.close)
        hdr.addWidget(btn_close)
        lay.addLayout(hdr)

        path_lbl = QLabel(str(self.file_path), objectName="muted")
        path_lbl.setWordWrap(True)
        lay.addWidget(path_lbl)

        self.body_area = QScrollArea()
        self.body_area.setWidgetResizable(True)
        lay.addWidget(self.body_area, 1)
        self._populate_preview()

    def _populate_preview(self) -> None:
        ext = self.file_path.suffix.lower()
        if ext == ".pdf":
            container = QWidget()
            cl = QVBoxLayout(container)
            cl.setContentsMargins(6, 6, 6, 6)
            cl.setSpacing(10)
            try:
                import fitz  # type: ignore[import-untyped]

                with fitz.open(str(self.file_path)) as doc:
                    total = len(doc)
                    shown = min(total, 20)
                    for idx in range(shown):
                        page = doc[idx]
                        pix = page.get_pixmap(matrix=fitz.Matrix(1.35, 1.35), alpha=False)
                        img = QImage(pix.samples, pix.width, pix.height, pix.stride, QImage.Format_RGB888).copy()
                        pm = QPixmap.fromImage(img)
                        lbl = QLabel()
                        lbl.setAlignment(Qt.AlignCenter)
                        lbl.setPixmap(pm)
                        lbl.setStyleSheet("background: #ffffff; border-radius: 4px; padding: 2px;")
                        cl.addWidget(lbl)
                    if total > shown:
                        cl.addWidget(QLabel(f"Showing first {shown} of {total} pages. Click 'Open on PC' to view all.", objectName="muted"))
                cl.addStretch(1)
                self.body_area.setWidget(container)
                return
            except Exception as exc:
                fallback = QLabel(f"Could not render PDF preview: {exc}\n\nClick 'Open on PC' to view it.", objectName="muted")
                fallback.setWordWrap(True)
                cl.addWidget(fallback)
                self.body_area.setWidget(container)
                return

        if ext in {".md", ".markdown"}:
            md_txt = self.file_path.read_text(encoding="utf-8", errors="replace")
            lbl = QLabel(render_markdown_latex_html(md_txt))
            lbl.setTextFormat(Qt.RichText)
            lbl.setWordWrap(True)
            lbl.setAlignment(Qt.AlignTop | Qt.AlignLeft)
            lbl.setTextInteractionFlags(Qt.TextBrowserInteraction)
            lbl.setOpenExternalLinks(True)
            lbl.setContentsMargins(8, 8, 8, 8)
            self.body_area.setWidget(lbl)
            return

        if ext in {".docx", ".pptx"}:
            try:
                from tools.assignment_tools import _extract_local_document_text

                extracted, _, _ = _extract_local_document_text(self.file_path, max_chars=24_000)
            except Exception as exc:
                extracted = f"Click 'Open on PC' to view this {ext.upper()} file. ({exc})"
            ed = QPlainTextEdit(extracted)
            ed.setReadOnly(True)
            ed.setStyleSheet("background: #14161d; color: #e4e4f5; border: 1px solid rgba(255,255,255,20); border-radius: 8px; padding: 8px;")
            self.body_area.setWidget(ed)
            return

        text_data = self.file_path.read_text(encoding="utf-8", errors="replace")[:30_000]
        ed = QPlainTextEdit(text_data)
        ed.setReadOnly(True)
        ed.setStyleSheet(
            "background: #14161d; color: #e4e4f5; border: 1px solid rgba(255,255,255,20); "
            "border-radius: 8px; padding: 8px; font-family: Consolas, monospace; font-size: 9pt;"
        )
        self.body_area.setWidget(ed)


def _esc_btn(text: str) -> str:
    return (text or "").replace("&", "&&")


def _paint_obsidian_panel(widget: QWidget, radius: float = 14.0, pad: int = 8):
    p = QPainter(widget)
    p.setRenderHint(QPainter.Antialiasing, True)
    card = QRectF(pad, pad - 2, max(10.0, widget.width() - 2 * pad), max(10.0, widget.height() - 2 * pad))
    p.setPen(Qt.NoPen)
    for dy, exp, alpha in ((4.0, 2.5, 22), (2.2, 1.0, 36), (1.0, 0.2, 50)):
        sr = card.adjusted(-exp, dy - exp * 0.3, exp, dy + exp * 0.5)
        r = min(radius + exp * 0.3, sr.height() * 0.5)
        p.setBrush(QColor(0, 0, 0, alpha))
        p.drawRoundedRect(sr, r, r)
    path = QPainterPath()
    path.addRoundedRect(card, radius, radius)
    p.fillPath(path, QColor(11, 12, 16, 246))
    sheen = QLinearGradient(card.left(), card.top(), card.left(), card.top() + min(28.0, card.height() * 0.35))
    sheen.setColorAt(0.0, QColor(255, 255, 255, 13))
    sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
    p.fillPath(path, sheen)
    p.setPen(QPen(QColor(255, 255, 255, 32), 1.0))
    p.drawRoundedRect(card.adjusted(0.5, 0.5, -0.5, -0.5), max(1.0, radius - 0.5), max(1.0, radius - 0.5))


def make_tray_icon() -> QIcon:
    """Render a tightly cropped, crisp multi-size mascot icon for taskbar, tray, and windows."""
    size = 256
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    canvas = MascotCanvas()
    canvas.set_state(MascotState.HAPPY, bounce=False)
    canvas.resize(size, size)
    canvas.render(pm)

    img = pm.toImage()
    min_x, min_y, max_x, max_y = size, size, 0, 0
    for y in range(size):
        for x in range(size):
            if img.pixelColor(x, y).alpha() > 40:
                if x < min_x:
                    min_x = x
                if y < min_y:
                    min_y = y
                if x > max_x:
                    max_x = x
                if y > max_y:
                    max_y = y

    if max_x > min_x and max_y > min_y:
        bw = max_x - min_x + 1
        bh = max_y - min_y + 1
        side = int(max(bw, bh) * 1.12)
        cx = (min_x + max_x) * 0.5
        cy = (min_y + max_y) * 0.5
        x0 = max(0, min(size - side, int(cx - side * 0.5)))
        y0 = max(0, min(size - side, int(cy - side * 0.5)))
        cropped = pm.copy(x0, y0, min(side, size - x0), min(side, size - y0))
    else:
        cropped = pm

    icon = QIcon()
    for sz in (16, 24, 32, 48, 64, 128, 256):
        icon.addPixmap(cropped.scaled(sz, sz, Qt.KeepAspectRatio, Qt.SmoothTransformation))
    return icon


class _HoverDock(QWidget):
    """Compact 4-button action pill appearing beside the mascot on hover."""

    def __init__(self, on_enter: Callable, on_leave: Callable, actions: dict[str, Callable]):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setStyleSheet(GLASS_STYLE)
        self._on_enter = on_enter
        self._on_leave = on_leave

        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 10)
        lay.setSpacing(5)

        self.btn_voice = QToolButton(text="◉", toolTip="Talk (Ctrl+Alt+U)")
        self.btn_voice.clicked.connect(actions["voice"])
        self.btn_notes = QToolButton(text="●", toolTip="Lecture notes (Ctrl+Alt+L)")
        self.btn_notes.clicked.connect(actions["notes"])
        self.btn_drawer = QToolButton(text="▤", toolTip="Chat")
        self.btn_drawer.clicked.connect(actions["drawer"])
        self.btn_sleep = QToolButton(text="☾", toolTip="Sleep")
        self.btn_sleep.clicked.connect(actions["sleep"])

        for b in (self.btn_voice, self.btn_notes, self.btn_drawer, self.btn_sleep):
            b.setCursor(Qt.PointingHandCursor)
            lay.addWidget(b)
        self.adjustSize()

    def set_active_flags(self, voice: bool, recording: bool, sleeping: bool, drawer_open: bool):
        self.btn_voice.setProperty("recording", "true" if voice else "false")
        self.btn_notes.setProperty("recording", "true" if recording else "false")
        self.btn_sleep.setProperty("active", "true" if sleeping else "false")
        self.btn_drawer.setProperty("active", "true" if drawer_open else "false")
        for b in (self.btn_voice, self.btn_notes, self.btn_sleep, self.btn_drawer):
            b.style().unpolish(b)
            b.style().polish(b)

    def paintEvent(self, _):
        _paint_obsidian_panel(self, radius=16.0, pad=6)

    def enterEvent(self, e):
        super().enterEvent(e)
        self._on_enter()

    def leaveEvent(self, e):
        super().leaveEvent(e)
        self._on_leave()


class _SpeechBubble(QWidget):
    """Auto-flipping floating speech bubble, confirmation card, or class reminder."""

    def __init__(
        self,
        on_approve: Callable[[str, str, dict[str, Any]], None],
        on_dismiss: Callable[[str, str, dict[str, Any]], None],
        on_open_chat: Optional[Callable[[], None]] = None,
        on_stop_tts: Optional[Callable[[], None]] = None,
        on_hover_enter: Optional[Callable[[], None]] = None,
    ):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setStyleSheet(GLASS_STYLE)
        self._on_approve = on_approve
        self._on_dismiss = on_dismiss
        self._open_chat_cb = on_open_chat
        self._on_stop_tts = on_stop_tts
        self._on_hover_enter = on_hover_enter
        self._open_chat_enabled = False
        self._truncated_open_chat = False
        self._tts_speaking = False
        self._raw_body = ""
        self._auto_hide_ms = 0
        self._hovered = False
        self._action_id = ""
        self._action_kind = "approval"
        self._action_meta: dict[str, Any] = {}

        lay = QVBoxLayout(self)
        lay.setContentsMargins(17, 12, 17, 14)
        lay.setSpacing(6)

        hdr = QHBoxLayout()
        hdr.setSpacing(6)
        self.lbl_tag = QLabel("", objectName="badge")
        self.lbl_title = QLabel("", objectName="title")
        self.lbl_title.setWordWrap(True)
        btn_x = QToolButton(text="✕", toolTip="Close")
        btn_x.setFixedSize(18, 18)
        btn_x.setStyleSheet("min-width:18px;max-width:18px;min-height:18px;max-height:18px;background:transparent;color:#71717a;font-size:8pt;")
        btn_x.clicked.connect(self.hide)
        hdr.addWidget(self.lbl_tag, 0, Qt.AlignVCenter)
        hdr.addWidget(self.lbl_title, 1, Qt.AlignVCenter)
        hdr.addWidget(btn_x, 0, Qt.AlignTop)
        lay.addLayout(hdr)

        self._body_scroll = QScrollArea()
        self._body_scroll.setWidgetResizable(True)
        self._body_scroll.setFrameShape(QFrame.NoFrame)
        self._body_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._body_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._body_scroll.setStyleSheet(
            "QScrollArea { background: transparent; border: none; }"
            " QScrollArea > QWidget > QWidget { background: transparent; }"
        )
        self._body_scroll.viewport().setStyleSheet("background: transparent;")
        self._body_scroll.viewport().installEventFilter(self)

        self.lbl_body = QLabel("")
        self.lbl_body.setTextFormat(Qt.RichText)
        self.lbl_body.setWordWrap(True)
        self.lbl_body.setTextInteractionFlags(Qt.NoTextInteraction)
        self.lbl_body.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self._body_scroll.setWidget(self.lbl_body)
        lay.addWidget(self._body_scroll)

        self.open_row = QWidget()
        or_lay = QHBoxLayout(self.open_row)
        or_lay.setContentsMargins(0, 0, 0, 0)
        or_lay.setSpacing(6)
        self.btn_open = QPushButton("Read full reply", objectName="smallBtn")
        self.btn_open.setCursor(Qt.PointingHandCursor)
        self.btn_open.clicked.connect(self._open_chat_clicked)
        or_lay.addWidget(self.btn_open)
        self.btn_stop_tts = QPushButton("⏹ Stop", objectName="recStop")
        self.btn_stop_tts.setToolTip("Stop audio playback (Ctrl+Alt+S)")
        self.btn_stop_tts.setCursor(Qt.PointingHandCursor)
        self.btn_stop_tts.clicked.connect(lambda: self._on_stop_tts and self._on_stop_tts())
        self.btn_stop_tts.hide()
        or_lay.addWidget(self.btn_stop_tts)
        or_lay.addStretch(1)
        self.open_row.hide()
        lay.addWidget(self.open_row)

        self.btn_row = QWidget()
        br = QHBoxLayout(self.btn_row)
        br.setContentsMargins(0, 2, 0, 0)
        br.setSpacing(6)
        self.btn_ok = QPushButton("Approve", objectName="primary")
        self.btn_ok.setCursor(Qt.PointingHandCursor)
        self.btn_ok.clicked.connect(self._approve_clicked)
        self.btn_no = QPushButton("Reject")
        self.btn_no.setCursor(Qt.PointingHandCursor)
        self.btn_no.clicked.connect(self._dismiss_clicked)
        br.addWidget(self.btn_ok)
        br.addWidget(self.btn_no)
        br.addStretch(1)
        self.btn_row.hide()
        lay.addWidget(self.btn_row)

        self._auto_hide = QTimer(self, singleShot=True, timeout=self.hide)

    def show_message(
        self,
        tag: str,
        title: str,
        body: str,
        *,
        auto_hide_ms: int = 4000,
        action_id: str = "",
        action_kind: str = "approval",
        action_meta: Optional[dict[str, Any]] = None,
        approve_label: str = "Approve",
        reject_label: str = "Reject",
        tag_tone: str = "",
        open_chat: bool = False,
        truncated: bool = False,
    ):
        self._auto_hide.stop()
        self._action_id = action_id
        self._action_kind = action_kind
        self._action_meta = dict(action_meta or {})
        self._raw_body = body or ""
        self._auto_hide_ms = int(auto_hide_ms)
        self._truncated_open_chat = bool(truncated)
        self._open_chat_enabled = bool(open_chat and not action_id and self._open_chat_cb is not None)

        self.lbl_tag.setText(tag)
        tone = tag_tone or ("badgeRev" if (action_id and action_kind == "lecture_prompt") else ("badgeWarn" if action_id else "badge"))
        self.lbl_tag.setObjectName(tone)
        self.lbl_tag.style().unpolish(self.lbl_tag)
        self.lbl_tag.style().polish(self.lbl_tag)
        self.lbl_tag.setVisible(bool(tag))
        self.lbl_title.setText(title)
        self.lbl_title.setVisible(bool(title))

        visible_len = len(strip_markdown_for_plain(self._raw_body))
        bubble_w = 340 if (action_id or truncated or ("\n" in self._raw_body) or visible_len > 48 or len(title) > 26) else 244

        body_html = render_notification_html(self._raw_body, max_math_w=bubble_w - 58) if self._raw_body.strip() else ""
        self.lbl_body.setMinimumSize(0, 0)
        self.lbl_body.setMaximumSize(16777215, 16777215)
        self.lbl_body.setText(body_html)
        self._body_scroll.setVisible(bool(body_html))
        self._body_scroll.viewport().setCursor(Qt.PointingHandCursor if self._open_chat_enabled else Qt.ArrowCursor)

        self._sync_open_row_visibility()
        self.btn_ok.setText(_esc_btn(approve_label or "Approve"))
        self.btn_no.setText(_esc_btn(reject_label or "Reject"))
        self.btn_row.setVisible(bool(action_id))

        content_w = bubble_w - 34
        if body_html:
            inner_w = content_w - 4
            self.lbl_body.setFixedWidth(inner_w)
            self.lbl_body.adjustSize()
            doc_h = self.lbl_body.heightForWidth(inner_w)
            if doc_h <= 0:
                doc_h = self.lbl_body.sizeHint().height()
            needed_h = max(18, doc_h + 6)
            max_body_h = 210
            if needed_h > max_body_h:
                inner_w = content_w - 12
                self.lbl_body.setFixedWidth(inner_w)
                self.lbl_body.adjustSize()
                doc_h = max(doc_h, self.lbl_body.heightForWidth(inner_w))
                self.lbl_body.setMinimumHeight(doc_h + 6)
                self._body_scroll.setFixedHeight(max_body_h)
                self._body_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            else:
                self.lbl_body.setMinimumHeight(doc_h + 4)
                self._body_scroll.setFixedHeight(needed_h)
                self._body_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            self._body_scroll.verticalScrollBar().setValue(0)

        self.setFixedWidth(bubble_w)
        self.layout().activate()
        target_h = max(44, self.sizeHint().height())
        self.setFixedHeight(target_h)
        self.show()
        self.raise_()
        if self._auto_hide_ms > 0 and not action_id and not self._hovered:
            self._auto_hide.start(self._auto_hide_ms)

    def _sync_open_row_visibility(self):
        show_open = bool(self._truncated_open_chat and self._open_chat_enabled and not self._action_id)
        show_stop = bool(self._tts_speaking and not self._action_id)
        self.btn_open.setVisible(show_open)
        self.btn_stop_tts.setVisible(show_stop)
        self.open_row.setVisible(show_open or show_stop)

    def set_tts_speaking(self, speaking: bool):
        self._tts_speaking = bool(speaking)
        self._sync_open_row_visibility()
        if self.isVisible():
            self.layout().activate()
            self.setFixedHeight(max(44, self.sizeHint().height()))

    def _open_chat_clicked(self):
        self._auto_hide.stop()
        self.hide()
        if self._open_chat_cb is not None:
            self._open_chat_cb()

    def eventFilter(self, obj, ev):
        if obj is self._body_scroll.viewport() and ev.type() == QEvent.MouseButtonRelease:
            if ev.button() == Qt.LeftButton and self._open_chat_enabled and not self._action_id:
                self._open_chat_clicked()
                return True
        return super().eventFilter(obj, ev)

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self._open_chat_enabled and not self._action_id:
            self._open_chat_clicked()
            e.accept()
            return
        super().mouseReleaseEvent(e)

    def enterEvent(self, e):
        super().enterEvent(e)
        self._hovered = True
        self._auto_hide.stop()
        if self._on_hover_enter is not None:
            self._on_hover_enter()

    def leaveEvent(self, e):
        super().leaveEvent(e)
        self._hovered = False
        if self._auto_hide_ms > 0 and not self._action_id and self.isVisible():
            self._auto_hide.start(min(self._auto_hide_ms, 2600))

    def _approve_clicked(self):
        aid, kind, meta = self._action_id, self._action_kind, dict(self._action_meta)
        self._action_id = ""
        self.hide()
        if aid:
            self._on_approve(kind, aid, meta)

    def _dismiss_clicked(self):
        aid, kind, meta = self._action_id, self._action_kind, dict(self._action_meta)
        self._action_id = ""
        self.hide()
        if aid:
            self._on_dismiss(kind, aid, meta)

    def paintEvent(self, _):
        _paint_obsidian_panel(self, radius=14.0, pad=8)


class _CompanionDrawer(QWidget):
    """Obsidian panel with the 4-tab Study Hub: Chat, Dashboard, Assignments, Settings (SPEC-04)."""

    def __init__(self, controller: "MascotWindow"):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setStyleSheet(GLASS_STYLE)
        self.ctrl = controller
        self.setAcceptDrops(True)
        self._is_running = False
        self._has_messages = False
        self._undo_buttons: dict[str, QPushButton] = {}
        self._speak_buttons: list[tuple[QPushButton, str]] = []
        self._preview_windows: list[QDialog] = []
        self._syncing_threads = False
        self._rec_started_mono: float = 0.0
        self._rec_course: str = ""
        self._syncing_audio_ui = False

        self.resize(408, 520)
        self.setMinimumSize(352, 380)
        self._stream_card: Optional[QFrame] = None
        self._stream_label: Optional[QLabel] = None
        self._stream_run = ""

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 12)
        root.setSpacing(8)

        # Clean header (title + close only)
        top = QHBoxLayout()
        top.setSpacing(6)
        top.addWidget(QLabel(APP_NAME, objectName="title"))
        top.addStretch(1)
        self.btn_stop_tts = QPushButton("⏹ Stop audio", objectName="recStop")
        self.btn_stop_tts.setToolTip("Stop speaking (Ctrl+Alt+S / Esc)")
        self.btn_stop_tts.setCursor(Qt.PointingHandCursor)
        self.btn_stop_tts.clicked.connect(self.ctrl.stop_speaking)
        self.btn_stop_tts.hide()
        top.addWidget(self.btn_stop_tts)
        btn_close = QToolButton(text="✕", toolTip="Close")
        btn_close.clicked.connect(self.hide)
        top.addWidget(btn_close)
        root.addLayout(top)

        # 4-tab switcher: Chat | Dashboard | Assignments | Settings
        tab_frame = QFrame(objectName="tabBar")
        tl = QHBoxLayout(tab_frame)
        tl.setContentsMargins(3, 3, 3, 3)
        tl.setSpacing(3)
        self.tabs: dict[str, QPushButton] = {}
        for key, label in (("chat", "Chat"), ("dashboard", "Dashboard"), ("assignments", "Assignments"), ("settings", "Settings")):
            b = QPushButton(label, objectName="tabBtn")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _c=False, k=key: self.select_tab(k))
            tl.addWidget(b, 1)
            self.tabs[key] = b
        root.addWidget(tab_frame)

        # Compact live recording strip (visible only while recording a lecture)
        self.rec_bar = QFrame(objectName="recBar")
        rl = QHBoxLayout(self.rec_bar)
        rl.setContentsMargins(9, 5, 8, 5)
        rl.setSpacing(6)
        rl.addWidget(QLabel("● REC", objectName="badgeErr"))
        self.lbl_rec_info = QLabel("00:00")
        self.lbl_rec_info.setStyleSheet("font-size: 8.0pt; color: #f4f4f5;")
        btn_bm = QPushButton("Mark", objectName="smallBtn")
        btn_bm.setToolTip("Bookmark moment (Ctrl+Alt+B)")
        btn_bm.setCursor(Qt.PointingHandCursor)
        btn_bm.clicked.connect(self.ctrl.bookmark_lecture)
        btn_stop = QPushButton("Stop", objectName="recStop")
        btn_stop.setToolTip("Stop notes (Ctrl+Alt+L)")
        btn_stop.setCursor(Qt.PointingHandCursor)
        btn_stop.clicked.connect(self.ctrl.stop_lecture)
        rl.addWidget(self.lbl_rec_info, 1)
        rl.addWidget(btn_bm)
        rl.addWidget(btn_stop)
        self.rec_bar.hide()
        root.addWidget(self.rec_bar)

        self._rec_timer = QTimer(self, interval=1000, timeout=self._update_rec_label)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_chat_page())
        self.dashboard_page = DashboardPage(lambda: self.ctrl.runtime, on_start_work=self.start_work,
                                            on_open_settings=lambda: self.select_tab("settings"))
        self.stack.addWidget(self.dashboard_page)
        self.assignments_page = AssignmentsPage(lambda: self.ctrl.runtime, on_start_work=self.start_work)
        self.stack.addWidget(self.assignments_page)
        self.today_page = self.dashboard_page  # old name, kept for callers
        self.stack.addWidget(self._build_settings_page())
        root.addWidget(self.stack, 1)

        # Tiny resize grip row
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addStretch(1)
        grip_row.addWidget(QSizeGrip(self), 0, Qt.AlignBottom | Qt.AlignRight)
        root.addLayout(grip_row)

        self.load_assist_mode()
        self.select_tab("chat")

    # -- Live recording strip ------------------------------------------------
    def show_recording_bar(self, course_code: str):
        self._rec_started_mono = time.monotonic()
        self._rec_course = (course_code or "").strip()
        self._update_rec_label()
        self.rec_bar.show()
        self._rec_timer.start()

    def hide_recording_bar(self):
        self._rec_timer.stop()
        self.rec_bar.hide()

    def _update_rec_label(self):
        el = format_mmss(time.monotonic() - self._rec_started_mono)
        prefix = f"{self._rec_course} · " if self._rec_course and self._rec_course != "GEN" else ""
        self.lbl_rec_info.setText(f"{prefix}{el}")

    # -- Chat page -----------------------------------------------------------
    def _build_chat_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 2, 0, 0)
        lay.setSpacing(6)

        # Conversation thread switcher bar (themed multi-chat history)
        thread_row = QHBoxLayout()
        thread_row.setSpacing(4)
        self.cmb_thread = QComboBox()
        self.cmb_thread.setToolTip("Switch conversation thread")
        self.cmb_thread.currentIndexChanged.connect(self._on_thread_changed)
        self.btn_new_thread = QToolButton(text="+", toolTip="New themed conversation")
        self.btn_new_thread.setCursor(Qt.PointingHandCursor)
        self.btn_new_thread.clicked.connect(self._on_new_thread)
        self.btn_del_thread = QToolButton(text="✕", toolTip="Delete current conversation")
        self.btn_del_thread.setCursor(Qt.PointingHandCursor)
        self.btn_del_thread.clicked.connect(self._on_delete_thread)
        thread_row.addWidget(self.cmb_thread, 1)
        thread_row.addWidget(self.btn_new_thread)
        thread_row.addWidget(self.btn_del_thread)
        lay.addLayout(thread_row)

        # Inline non-blocking New Conversation card (avoids Windows modal popup traps)
        self.new_thread_bar = QFrame(objectName="card")
        ntl = QVBoxLayout(self.new_thread_bar)
        ntl.setContentsMargins(8, 7, 8, 7)
        ntl.setSpacing(5)
        nt_top = QHBoxLayout()
        nt_top.setSpacing(5)
        self.cmb_new_theme = QComboBox()
        for t in _CONVERSATION_THEMES:
            self.cmb_new_theme.addItem(t, userData=t)
        self.inp_new_title = QLineEdit()
        self.inp_new_title.setPlaceholderText("Title (optional)")
        self.inp_new_title.returnPressed.connect(self._confirm_new_thread)
        nt_top.addWidget(self.cmb_new_theme, 0)
        nt_top.addWidget(self.inp_new_title, 1)
        ntl.addLayout(nt_top)
        nt_btns = QHBoxLayout()
        nt_btns.setSpacing(5)
        nt_btns.addStretch(1)
        btn_nt_cancel = QPushButton("Cancel", objectName="smallBtn")
        btn_nt_cancel.setCursor(Qt.PointingHandCursor)
        btn_nt_cancel.clicked.connect(self.new_thread_bar.hide)
        self.btn_nt_create = QPushButton("Create", objectName="primary")
        self.btn_nt_create.setCursor(Qt.PointingHandCursor)
        self.btn_nt_create.clicked.connect(self._confirm_new_thread)
        nt_btns.addWidget(btn_nt_cancel)
        nt_btns.addWidget(self.btn_nt_create)
        ntl.addLayout(nt_btns)
        self.new_thread_bar.hide()
        lay.addWidget(self.new_thread_bar)

        # Assist mode toggle (persisted to preferences.assist_mode) + live step pill
        mode_row = QHBoxLayout()
        mode_row.setSpacing(5)
        mode_row.addWidget(QLabel("Mode", objectName="muted"))
        self.cmb_assist_mode = QComboBox()
        self.cmb_assist_mode.setToolTip("How UniMate helps with assignments")
        for key, label in ASSIST_MODES.items():
            self.cmb_assist_mode.addItem(label, userData=key)
        self.cmb_assist_mode.currentIndexChanged.connect(self._on_assist_mode_changed)
        mode_row.addWidget(self.cmb_assist_mode, 1)
        self.lbl_step = QLabel("", objectName="badgeRev")
        self.lbl_step.hide()
        mode_row.addWidget(self.lbl_step)
        lay.addLayout(mode_row)

        self.chat_scroll = QScrollArea()
        self.chat_scroll.setWidgetResizable(True)
        self.chat_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        self.chat_layout = QVBoxLayout(inner)
        self.chat_layout.setContentsMargins(0, 2, 3, 2)
        self.chat_layout.setSpacing(6)
        self.chat_layout.addStretch(1)
        self.chat_scroll.setWidget(inner)
        lay.addWidget(self.chat_scroll, 1)

        # Inline pending approval card (hidden when queue is empty)
        self.approval_bar = QFrame(objectName="approvalBar")
        al = QVBoxLayout(self.approval_bar)
        al.setContentsMargins(10, 8, 10, 8)
        al.setSpacing(4)
        self.lbl_apr_title = QLabel("", objectName="title")
        self.lbl_apr_title.setWordWrap(True)
        self.lbl_apr_body = QLabel("", objectName="muted")
        self.lbl_apr_body.setWordWrap(True)
        ab_row = QHBoxLayout()
        ab_row.setSpacing(6)
        self.btn_apr_ok = QPushButton("Approve", objectName="primary")
        self.btn_apr_ok.setCursor(Qt.PointingHandCursor)
        self.btn_apr_no = QPushButton("Reject", objectName="smallBtn")
        self.btn_apr_no.setCursor(Qt.PointingHandCursor)
        ab_row.addWidget(self.btn_apr_ok)
        ab_row.addWidget(self.btn_apr_no)
        ab_row.addStretch(1)
        al.addWidget(self.lbl_apr_title)
        al.addWidget(self.lbl_apr_body)
        al.addLayout(ab_row)
        self.approval_bar.hide()
        self._current_approval_id = ""
        self.btn_apr_ok.clicked.connect(lambda: self.ctrl.approve_action(self._current_approval_id))
        self.btn_apr_no.clicked.connect(lambda: self.ctrl.dismiss_action(self._current_approval_id))
        lay.addWidget(self.approval_bar)

        # Subtle single-line status while working (hidden when idle)
        self.lbl_activity = QLabel("", objectName="muted")
        self.lbl_activity.hide()
        lay.addWidget(self.lbl_activity)

        # Composer row
        in_row = QHBoxLayout()
        in_row.setSpacing(5)
        self.input_box = QLineEdit()
        self.input_box.setPlaceholderText("Ask anything or drop a file...")
        self.input_box.returnPressed.connect(self._submit_input)
        self.btn_attach = QPushButton("📎", objectName="voiceBtn")
        self.btn_attach.setToolTip("Attach a local file (PDF, DOCX, TEX, MD...)")
        self.btn_attach.setCursor(Qt.PointingHandCursor)
        self.btn_attach.clicked.connect(self._on_attach_clicked)
        self.btn_snip = QPushButton("✂", objectName="voiceBtn")
        self.btn_snip.setToolTip("Capture screen snip")
        self.btn_snip.setCursor(Qt.PointingHandCursor)
        self.btn_snip.clicked.connect(self._on_snip_clicked)
        self.btn_voice = QPushButton("◉", objectName="voiceBtn")
        self.btn_voice.setToolTip("Talk (Ctrl+Alt+U)")
        self.btn_voice.setCursor(Qt.PointingHandCursor)
        self.btn_voice.clicked.connect(self.ctrl.toggle_voice_ask)
        self.btn_send = QPushButton("Send", objectName="primary")
        self.btn_send.setCursor(Qt.PointingHandCursor)
        self.btn_send.clicked.connect(self._on_send_or_stop)
        in_row.addWidget(self.input_box, 1)
        in_row.addWidget(self.btn_attach)
        in_row.addWidget(self.btn_snip)
        in_row.addWidget(self.btn_voice)
        in_row.addWidget(self.btn_send)
        lay.addLayout(in_row)
        return page

    def load_assist_mode(self):
        rt = self.ctrl.runtime
        mode = get_assist_mode(rt.memory) if rt is not None else "do_then_teach"
        self.cmb_assist_mode.blockSignals(True)
        self.cmb_assist_mode.setCurrentIndex(max(0, self.cmb_assist_mode.findData(mode)))
        self.cmb_assist_mode.blockSignals(False)

    def _on_assist_mode_changed(self, _idx: int):
        rt = self.ctrl.runtime
        if rt is not None:
            set_assist_mode(rt.memory, str(self.cmb_assist_mode.currentData() or "do_then_teach"))

    def set_step(self, label: str = "", iteration: Any = None):
        """STEP_PROGRESS pill: e.g. "Checking Rubric... 2"."""
        text = (label or "").strip()
        if text and iteration not in (None, "", 0):
            text = f"{text} {iteration}"
        self.lbl_step.setText(text)
        self.lbl_step.setVisible(bool(text))
        if text:
            self.set_activity(text)

    def append_stream(self, run_id: str, text: str):
        """TOKEN_DELTA: grow the active bot card instead of waiting for the full reply."""
        if not text:
            return
        if self._stream_card is None or self._stream_run != run_id:
            if not self._has_messages:
                self._clear_chat_widgets()
                self._has_messages = True
            self._stream_card = QFrame(objectName="botMsg")
            cl = QVBoxLayout(self._stream_card)
            cl.setContentsMargins(10, 7, 10, 7)
            self._stream_label = QLabel("")
            self._stream_label.setWordWrap(True)
            self._stream_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            self._stream_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            cl.addWidget(self._stream_label)
            self._stream_run = run_id
            self.chat_layout.insertWidget(self.chat_layout.count() - 1, self._stream_card)
        assert self._stream_label is not None
        self._stream_label.setText(self._stream_label.text() + text)
        QTimer.singleShot(10, self._scroll_chat_bottom)

    def _end_stream(self) -> Optional[QFrame]:
        card = self._stream_card
        self._stream_card, self._stream_label, self._stream_run = None, None, ""
        return card

    def set_voice_active(self, active: bool):
        self.btn_voice.setProperty("active", "true" if active else "false")
        self.btn_voice.style().unpolish(self.btn_voice)
        self.btn_voice.style().polish(self.btn_voice)

    def set_activity(self, text: str = ""):
        clean = (text or "").strip()
        self.lbl_activity.setText(clean)
        self.lbl_activity.setVisible(bool(clean))

    def set_running(self, running: bool, status_text: str = ""):
        self._is_running = running
        self.btn_send.setText("Stop" if running else "Send")
        self.input_box.setEnabled(not running)
        self.set_activity(status_text if running else "")

    def _clear_chat_widgets(self):
        self._undo_buttons.clear()
        self._speak_buttons.clear()
        while self.chat_layout.count() > 1:
            it = self.chat_layout.takeAt(0)
            if it.widget():
                it.widget().deleteLater()

    def _show_empty_hint(self):
        self._has_messages = False
        self._clear_chat_widgets()
        hint = QLabel("Press Ctrl+Alt+U and speak,\nor type below.", objectName="muted")
        hint.setAlignment(Qt.AlignCenter)
        hint.setContentsMargins(12, 48, 12, 12)
        self.chat_layout.insertWidget(0, hint)

    def add_chat_message(
        self,
        role: str,
        text: str,
        undo_audits: Optional[list[str]] = None,
        run_id: str = "",
        generated_files: Optional[list[str]] = None,
    ):
        if role != "user" and self._stream_card is not None and (not run_id or run_id == self._stream_run):
            # The streamed card becomes the final message (full text replaces the deltas).
            assert self._stream_label is not None
            self._stream_label.setTextFormat(Qt.RichText)
            self._stream_label.setOpenExternalLinks(False)
            self._stream_label.linkActivated.connect(_handle_chat_link)
            self._stream_label.setTextInteractionFlags(Qt.TextBrowserInteraction)
            self._stream_label.setText(render_markdown_latex_html(text))
            card = self._end_stream()
            self._attach_card_actions(card, text, undo_audits, generated_files=generated_files)
            QTimer.singleShot(10, self._scroll_chat_bottom)
            return
        if not self._has_messages:
            self._clear_chat_widgets()
            self._has_messages = True

        is_user = role == "user"
        card = QFrame(objectName="userMsg" if is_user else "botMsg")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(10, 7, 10, 7)
        cl.setSpacing(4)

        if is_user:
            body = QLabel(text)
            body.setTextFormat(Qt.PlainText)
            body.setTextInteractionFlags(Qt.TextSelectableByMouse)
        else:
            body = QLabel(render_markdown_latex_html(text))
            body.setTextFormat(Qt.RichText)
            body.setOpenExternalLinks(False)
            body.linkActivated.connect(_handle_chat_link)
        body.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        cl.addWidget(body)

        if not is_user:
            self._attach_card_actions(card, text, undo_audits, generated_files=generated_files)

        self.chat_layout.insertWidget(self.chat_layout.count() - 1, card)
        QTimer.singleShot(10, self._scroll_chat_bottom)

    def _attach_card_actions(
        self,
        card: Optional[QFrame],
        raw_text: str,
        undo_audits: Optional[list[str]],
        *,
        generated_files: Optional[list[str]] = None,
    ):
        if card is None:
            return
        audits = [a for a in (undo_audits or []) if a]
        rt = self.ctrl.runtime
        cfg = getattr(rt, "config", None) if rt is not None else None
        local_files = _extract_existing_local_files(
            raw_text,
            extra_paths=generated_files,
            root_dir=Path(cfg.root_dir) if cfg is not None and getattr(cfg, "root_dir", None) else None,
            data_dir=Path(cfg.data_dir) if cfg is not None and getattr(cfg, "data_dir", None) else None,
        )
        for fp in local_files:
            frow = QHBoxLayout()
            frow.setSpacing(4)
            flbl = QLabel(f"📄 {fp.name}", objectName="muted")
            flbl.setToolTip(str(fp))
            frow.addWidget(flbl, 1)

            btn_prev = QPushButton("Preview", objectName="smallBtn")
            btn_prev.setCursor(Qt.PointingHandCursor)
            btn_prev.setToolTip(f"Preview {fp.name} inside UniMate")
            btn_prev.clicked.connect(lambda _c=False, p=fp: self._open_file_preview(p))
            frow.addWidget(btn_prev)

            btn_open = QPushButton("Open", objectName="smallBtn")
            btn_open.setCursor(Qt.PointingHandCursor)
            btn_open.setToolTip(f"Open {fp.name} on your PC")
            btn_open.clicked.connect(lambda _c=False, p=fp: _open_path_on_pc(p))
            frow.addWidget(btn_open)

            btn_dir = QPushButton("Folder", objectName="smallBtn")
            btn_dir.setCursor(Qt.PointingHandCursor)
            btn_dir.setToolTip("Show containing folder")
            btn_dir.clicked.connect(lambda _c=False, p=fp: _reveal_path_in_folder(p))
            frow.addWidget(btn_dir)
            card.layout().addLayout(frow)

        if not raw_text.strip() and not audits:
            return
        arow = QHBoxLayout()
        arow.setSpacing(4)

        if raw_text.strip():
            btn_spk = QPushButton("🔊", objectName="smallBtn")
            btn_spk.setToolTip("Read reply aloud or stop (cached after first play)")
            btn_spk.setCursor(Qt.PointingHandCursor)

            def _on_speak(_c=False, txt=raw_text, btn=btn_spk) -> None:
                rt = self.ctrl.runtime
                if rt is None:
                    return
                is_active = (
                    (hasattr(rt, "is_speaking_text") and rt.is_speaking_text(txt))
                    or btn.text() == "⏹"
                )
                if is_active and hasattr(rt, "stop_speaking"):
                    rt.stop_speaking()
                elif hasattr(rt, "speak_text_async"):
                    rt.speak_text_async(txt)

            btn_spk.clicked.connect(_on_speak)
            arow.addWidget(btn_spk)
            self._speak_buttons.append((btn_spk, raw_text))

            btn_copy = QPushButton("Copy", objectName="smallBtn")
            btn_copy.setToolTip("Copy reply to clipboard")
            btn_copy.setCursor(Qt.PointingHandCursor)

            def _on_copy(_c=False, txt=raw_text, btn=btn_copy) -> None:
                rt = self.ctrl.runtime
                if rt is not None and hasattr(rt, "copy_text"):
                    rt.copy_text(txt)
                else:
                    QApplication.clipboard().setText(txt)
                btn.setText("Copied")
                QTimer.singleShot(1400, lambda: btn.setText("Copy"))

            btn_copy.clicked.connect(_on_copy)
            arow.addWidget(btn_copy)

            btn_paste = QPushButton("Paste", objectName="smallBtn")
            btn_paste.setToolTip("Paste reply into your last active app/form field")
            btn_paste.setCursor(Qt.PointingHandCursor)

            def _on_paste(_c=False, txt=raw_text) -> None:
                rt = self.ctrl.runtime
                if rt is not None and hasattr(rt, "paste_text_async"):
                    rt.paste_text_async(txt)

            btn_paste.clicked.connect(_on_paste)
            arow.addWidget(btn_paste)

        arow.addStretch(1)
        if audits:
            aid = audits[-1]
            btn_u = QPushButton("Undo", objectName="smallBtn")
            btn_u.setCursor(Qt.PointingHandCursor)
            btn_u.clicked.connect(lambda _c=False, i=aid: self.ctrl.undo_action(i))
            arow.addWidget(btn_u)
            self._undo_buttons[aid] = btn_u
        card.layout().addLayout(arow)

    def start_work(self, a: dict[str, Any]):
        """Dashboard / Assignments "Start Work": select it in Assignments and ask in Chat."""
        aid = str(a.get("assign_id") or a.get("moodle_assign_id") or a.get("id") or "")
        if aid:
            self.assignments_page.select_assignment(aid)
        if self._is_running:
            self.set_activity("Busy - try again when the current answer is done.")
            return
        code = str(a.get("course_code", "")).split(" ")[0]
        self.select_tab("chat")
        self.ctrl.send_prompt(f"Let's start work on {code} \"{a.get('title', '')}\" (due {a.get('due_at', '')}). "
                              "Read the brief and rubric first, then suggest a plan.")

    def set_tts_speaking(self, speaking: bool, *, active_key: str = ""):
        self.btn_stop_tts.setVisible(bool(speaking))
        rt = self.ctrl.runtime
        voice = "Kore"
        if rt is not None:
            if hasattr(rt, "get_tts_settings"):
                voice = str((rt.get_tts_settings() or {}).get("tts_voice") or "Kore")
            elif getattr(rt, "tts", None) is not None:
                voice = str(getattr(rt.tts, "default_voice", "Kore") or "Kore")
        kept: list[tuple[QPushButton, str]] = []
        for btn, txt in self._speak_buttons:
            try:
                key = tts_cache_key(sanitize_text_for_speech(txt), voice)
                is_this = bool(speaking and active_key and key == active_key)
                btn.setText("⏹" if is_this else "🔊")
                kept.append((btn, txt))
            except RuntimeError:
                continue
        self._speak_buttons = kept

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape:
            rt = self.ctrl.runtime
            if rt is not None and getattr(rt, "tts", None) is not None and rt.tts.is_speaking:
                self.ctrl.stop_speaking()
                e.accept()
                return
        super().keyPressEvent(e)

    def mark_undone(self, audit_id: str):
        btn = self._undo_buttons.get(audit_id)
        if btn is not None:
            btn.setText("Undone")
            btn.setEnabled(False)

    def _scroll_chat_bottom(self):
        bar = self.chat_scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    def load_chat_history(self, rows: list[dict[str, Any]]):
        if not rows:
            self._show_empty_hint()
            return
        self._has_messages = True
        self._clear_chat_widgets()
        for row in rows:
            meta = row.get("meta") or {}
            gen_files = list(meta.get("generated_files") or []) if isinstance(meta, dict) else []
            self.add_chat_message(row["role"], row["content"], generated_files=gen_files)

    def refresh_conversations(self):
        rt = self.ctrl.runtime
        if rt is None or not hasattr(rt, "list_conversations"):
            self.cmb_thread.setVisible(False)
            self.btn_new_thread.setVisible(False)
            self.btn_del_thread.setVisible(False)
            return
        self.cmb_thread.setVisible(True)
        self.btn_new_thread.setVisible(True)
        self.btn_del_thread.setVisible(True)
        convs = rt.list_conversations()
        active_id = rt.get_active_thread_id() if hasattr(rt, "get_active_thread_id") else "default"
        self._syncing_threads = True
        try:
            self.cmb_thread.clear()
            sel_idx = 0
            for idx, c in enumerate(convs):
                tid = str(c.get("id") or "default")
                theme = str(c.get("theme") or "General")
                title = str(c.get("title") or "General")
                label = f"[{theme}] {title}" if theme else title
                self.cmb_thread.addItem(label, userData=tid)
                if tid == active_id:
                    sel_idx = idx
            self.cmb_thread.setCurrentIndex(sel_idx)
        finally:
            self._syncing_threads = False

    def _on_thread_changed(self, idx: int):
        if self._syncing_threads or idx < 0:
            return
        rt = self.ctrl.runtime
        if rt is None or not hasattr(rt, "switch_conversation"):
            return
        tid = str(self.cmb_thread.itemData(idx) or "default")
        msgs = rt.switch_conversation(tid)
        self.load_chat_history(msgs)

    def _on_new_thread(self):
        rt = self.ctrl.runtime
        if rt is None or not hasattr(rt, "new_conversation"):
            return
        opening = not self.new_thread_bar.isVisible()
        self.new_thread_bar.setVisible(opening)
        if opening:
            self.cmb_new_theme.setCurrentIndex(0)
            self.inp_new_title.clear()
            self.inp_new_title.setFocus()

    def _confirm_new_thread(self):
        rt = self.ctrl.runtime
        if rt is None or not hasattr(rt, "new_conversation"):
            self.new_thread_bar.hide()
            return
        theme = str(self.cmb_new_theme.currentData() or "General")
        title = self.inp_new_title.text().strip() or "New conversation"
        rt.new_conversation(title=title, theme=theme)
        self.new_thread_bar.hide()
        self.refresh_conversations()
        self.load_chat_history([])
        self.input_box.setFocus()

    def _open_file_preview(self, file_path: Path) -> _FilePreviewDialog:
        dlg = _FilePreviewDialog(file_path, parent=None)
        self._preview_windows.append(dlg)
        dlg.destroyed.connect(lambda _o=None, d=dlg: self._preview_windows.remove(d) if d in self._preview_windows else None)

        # Position beside the drawer within screen bounds so neither hides behind the other.
        try:
            scr = self.screen() or QGuiApplication.primaryScreen()
            geo = scr.availableGeometry()
            dg = self.frameGeometry()
            pw, ph = dlg.width(), dlg.height()
            left_x = dg.left() - pw - 10
            right_x = dg.right() + 10
            if left_x >= geo.left() + 6:
                px = left_x
            elif right_x + pw <= geo.right() - 6:
                px = right_x
            else:
                px = max(geo.left() + 8, (geo.width() - pw) // 2 + geo.left())
            py = max(geo.top() + 8, min(geo.bottom() - ph - 8, dg.bottom() - ph))
            dlg.move(px, py)
        except Exception:
            pass

        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        return dlg

    def _on_delete_thread(self):
        rt = self.ctrl.runtime
        if rt is None or not hasattr(rt, "delete_conversation"):
            return
        tid = str(self.cmb_thread.currentData() or "default")
        next_tid = rt.delete_conversation(tid)
        self.refresh_conversations()
        msgs = rt.switch_conversation(next_tid) if hasattr(rt, "switch_conversation") else []
        self.load_chat_history(msgs)

    def _insert_attached_path(self, path_str: str):
        clean = (path_str or "").strip().strip('"')
        if not clean:
            return
        cur = self.input_box.text()
        sep = " " if (cur and not cur.endswith(" ")) else ""
        self.input_box.setText(f'{cur}{sep}"{clean}" ')
        self.input_box.setFocus()

    def _on_attach_clicked(self):
        start_dir = str(Path.home() / "Downloads") if (Path.home() / "Downloads").is_dir() else str(Path.home())
        with pause_topmost_windows([self.ctrl, self, self.ctrl.bubble, self.ctrl.dock]):
            fpath, _ = QFileDialog.getOpenFileName(
                None,
                "Attach a file for UniMate",
                start_dir,
                "Documents & Code (*.pdf *.docx *.pptx *.tex *.md *.txt *.py *.ipynb *.csv *.json *.html);;All files (*.*)",
            )
        if fpath:
            self._insert_attached_path(fpath)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and any(u.isLocalFile() for u in e.mimeData().urls()):
            e.acceptProposedAction()
            return
        super().dragEnterEvent(e)

    def dropEvent(self, e):
        urls = [u for u in e.mimeData().urls() if u.isLocalFile()]
        if urls:
            self.select_tab("chat")
            for u in urls[:3]:
                self._insert_attached_path(u.toLocalFile())
            e.acceptProposedAction()
            return
        super().dropEvent(e)

    def set_pending_approvals(self, pending: list[dict[str, Any]]):
        if not pending:
            self._current_approval_id = ""
            self.approval_bar.hide()
            return
        item = pending[0]
        extra = f" (+{len(pending) - 1} more)" if len(pending) > 1 else ""
        self._current_approval_id = item["id"]
        self.lbl_apr_title.setText(f"{item['title']}{extra}")
        self.lbl_apr_body.setText(item["summary"])
        self.btn_apr_ok.setText(_esc_btn(item.get("approve_label") or "Approve"))
        self.approval_bar.show()

    def _submit_input(self):
        if self._is_running:
            return
        text = self.input_box.text().strip()
        if not text:
            return
        self.input_box.clear()
        self.ctrl.send_prompt(text)

    def _on_send_or_stop(self):
        if self._is_running:
            self.ctrl.cancel_run()
        else:
            self._submit_input()

    def _on_snip_clicked(self):
        if self._is_running:
            return
        from ui.snip_overlay import SnipOverlay

        rt = self.ctrl.runtime
        data_dir = Path(rt.config.data_dir) if rt is not None else Path("data")
        snips_dir = data_dir / "snips"
        was_visible = self.isVisible()
        if was_visible:
            self.hide()

        def _restore() -> None:
            if was_visible:
                self.show()
                self.raise_()
                self.activateWindow()

        def _on_snipped(img_path: str) -> None:
            _restore()
            typed = self.input_box.text().strip()
            self.input_box.clear()
            question = typed or "Explain what is shown in this screen snip."
            self.ctrl.send_prompt(
                f"{question}\n\nAnalyze this screen snip using screen_snip_analyze: {img_path}"
            )

        overlay = SnipOverlay(snips_dir)
        self._active_snip = overlay
        overlay.snipped.connect(_on_snipped)
        overlay.cancelled.connect(_restore)
        QTimer.singleShot(180, overlay.start)

    # -- Settings page -------------------------------------------------------
    def _build_settings_page(self) -> QWidget:
        outer = QWidget()
        ol = QVBoxLayout(outer)
        ol.setContentsMargins(0, 2, 0, 0)
        ol.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 4, 4)
        lay.setSpacing(8)

        # Moodle
        lay.addWidget(QLabel("MOODLE", objectName="section"))
        mc = QFrame(objectName="card")
        ml = QVBoxLayout(mc)
        ml.setContentsMargins(10, 9, 10, 9)
        ml.setSpacing(6)
        self.inp_moodle_url = QLineEdit()
        self.inp_moodle_url.setPlaceholderText("Moodle URL")
        self.inp_moodle_token = QLineEdit()
        self.inp_moodle_token.setEchoMode(QLineEdit.Password)
        self.inp_moodle_token.setPlaceholderText("Moodle token")
        ml.addWidget(self.inp_moodle_url)
        ml.addWidget(self.inp_moodle_token)

        mb = QHBoxLayout()
        mb.setSpacing(4)
        self.btn_mdl_test = QPushButton("Save", objectName="smallBtn")
        self.btn_mdl_test.setCursor(Qt.PointingHandCursor)
        self.btn_mdl_test.clicked.connect(self._on_moodle_save_test)
        self.btn_mdl_sync = QPushButton("Sync", objectName="smallBtn")
        self.btn_mdl_sync.setCursor(Qt.PointingHandCursor)
        self.btn_mdl_sync.clicked.connect(lambda: self.ctrl.sync_moodle(download_files=False))
        self.btn_mdl_pdfs = QPushButton("Sync PDFs", objectName="smallBtn")
        self.btn_mdl_pdfs.setCursor(Qt.PointingHandCursor)
        self.btn_mdl_pdfs.clicked.connect(lambda: self.ctrl.sync_moodle(download_files=True))
        mb.addWidget(self.btn_mdl_test)
        mb.addWidget(self.btn_mdl_sync)
        mb.addWidget(self.btn_mdl_pdfs)
        mb.addStretch(1)
        ml.addLayout(mb)

        self.lbl_moodle_status = QLabel("Not connected.", objectName="muted")
        self.lbl_moodle_status.setWordWrap(True)
        ml.addWidget(self.lbl_moodle_status)
        lay.addWidget(mc)

        # Student profile (personalises planning, citations and study windows)
        lay.addWidget(QLabel("STUDENT PROFILE", objectName="section"))
        pc = QFrame(objectName="card")
        pl = QVBoxLayout(pc)
        pl.setContentsMargins(10, 9, 10, 9)
        pl.setSpacing(6)

        def prow(label: str, *widgets: QWidget):
            h = QHBoxLayout()
            h.setSpacing(4)
            lb = QLabel(label, objectName="muted")
            lb.setFixedWidth(86)
            h.addWidget(lb)
            for w in widgets:
                w.setMinimumWidth(40)
                h.addWidget(w, 1)
            pl.addLayout(h)

        self.cmb_major = QComboBox()
        for m in MAJORS:
            self.cmb_major.addItem(m or "Not set", userData=m)
        self.cmb_citation = QComboBox()
        for c in CITATION_STYLES:
            self.cmb_citation.addItem(c, userData=c)
        prow("Major", self.cmb_major)
        prow("Citations", self.cmb_citation)
        self.inp_study_start = QLineEdit(placeholderText="09:00")
        self.inp_study_end = QLineEdit(placeholderText="19:00")
        prow("Study hours", self.inp_study_start, self.inp_study_end)
        self.spin_block = QSpinBox()
        self.spin_block.setRange(30, 180)
        self.spin_block.setSingleStep(15)
        self.spin_block.setSuffix(" min")
        self.spin_block.setStyleSheet("QSpinBox{color:#f4f4f5;background:rgba(255,255,255,10);border:1px solid rgba(255,255,255,20);border-radius:8px;padding:3px 6px;}")
        prow("Study block", self.spin_block)
        prof_row = QHBoxLayout()
        btn_prof = QPushButton("Save profile", objectName="smallBtn")
        btn_prof.setCursor(Qt.PointingHandCursor)
        btn_prof.clicked.connect(self._save_profile)
        prof_row.addWidget(btn_prof)
        self.lbl_profile_status = QLabel("", objectName="muted")
        prof_row.addWidget(self.lbl_profile_status, 1)
        pl.addLayout(prof_row)
        lay.addWidget(pc)

        # Audio
        lay.addWidget(QLabel("AUDIO", objectName="section"))
        ac = QFrame(objectName="card")
        al = QVBoxLayout(ac)
        al.setContentsMargins(10, 9, 10, 9)
        al.setSpacing(6)
        al.addWidget(QLabel("Lecture audio source", objectName="muted"))
        self.cmb_source = QComboBox()
        for key, label in AUDIO_SOURCES:
            self.cmb_source.addItem(label, userData=key)
        self.cmb_source.currentIndexChanged.connect(self._on_audio_settings_changed)
        al.addWidget(self.cmb_source)

        self.cmb_mic = QComboBox()
        self.cmb_mic.currentIndexChanged.connect(self._on_audio_settings_changed)
        al.addWidget(self.cmb_mic)

        self.cmb_loopback = QComboBox()
        self.cmb_loopback.currentIndexChanged.connect(self._on_audio_settings_changed)
        al.addWidget(self.cmb_loopback)

        self.chk_auto_wrap = QCheckBox("Summarize lecture automatically on stop")
        self.chk_auto_wrap.toggled.connect(self._on_audio_settings_changed)
        al.addWidget(self.chk_auto_wrap)

        self.chk_reminders = QCheckBox("Ask to start notes when class begins")
        self.chk_reminders.toggled.connect(self._on_audio_settings_changed)
        al.addWidget(self.chk_reminders)

        btn_ref = QPushButton("Refresh devices", objectName="smallBtn")
        btn_ref.setCursor(Qt.PointingHandCursor)
        btn_ref.clicked.connect(self.refresh_audio_devices)
        al.addWidget(btn_ref, 0, Qt.AlignLeft)
        lay.addWidget(ac)

        # Voice commands (Ctrl+Alt+U), CPU only
        lay.addWidget(QLabel("VOICE COMMANDS", objectName="section"))
        vc = QFrame(objectName="card")
        vl = QVBoxLayout(vc)
        vl.setContentsMargins(10, 9, 10, 9)
        vl.setSpacing(6)
        self.chk_voice_selection = QCheckBox("Include highlighted text from other apps")
        self.chk_voice_selection.setToolTip("Select text anywhere, press Ctrl+Alt+U, and ask about it.")
        self.chk_voice_selection.toggled.connect(lambda on: self._set_flag(PREF_GRAB, on))
        self.chk_gtcrn_denoise = QCheckBox("Reduce background noise (GTCRN)")
        self.chk_gtcrn_denoise.toggled.connect(lambda on: self._set_flag(PREF_GTCRN, on))
        vl.addWidget(self.chk_voice_selection)
        vl.addWidget(self.chk_gtcrn_denoise)
        vl.addWidget(QLabel("Speech recognition runs on your CPU. No audio leaves this PC.", objectName="muted"))

        tts_row1 = QHBoxLayout()
        tts_row1.addWidget(QLabel("Read replies aloud", objectName="muted"))
        self.cmb_tts_mode = QComboBox()
        for k, label in TTS_MODES.items():
            self.cmb_tts_mode.addItem(label, userData=k)
        self.cmb_tts_mode.currentIndexChanged.connect(self._on_tts_settings_changed)
        tts_row1.addWidget(self.cmb_tts_mode, 1)
        vl.addLayout(tts_row1)

        tts_row2 = QHBoxLayout()
        tts_row2.addWidget(QLabel("Voice", objectName="muted"))
        self.cmb_tts_voice = QComboBox()
        for v in GEMINI_TTS_VOICES:
            self.cmb_tts_voice.addItem(v, userData=v)
        self.cmb_tts_voice.currentIndexChanged.connect(self._on_tts_settings_changed)
        tts_row2.addWidget(self.cmb_tts_voice, 1)
        vl.addLayout(tts_row2)
        lay.addWidget(vc)

        # Status of local services
        lay.addWidget(QLabel("LONG-TERM MEMORY", objectName="section"))
        mem_card = QFrame(objectName="card")
        mem_lay = QVBoxLayout(mem_card)
        mem_lay.setContentsMargins(10, 9, 10, 9)
        mem_lay.setSpacing(5)
        self.lbl_mem_summary = QLabel("No personal memories saved yet.", objectName="muted")
        self.lbl_mem_summary.setWordWrap(True)
        mem_lay.addWidget(self.lbl_mem_summary)
        self.mem_list_box = QVBoxLayout()
        self.mem_list_box.setSpacing(3)
        mem_lay.addLayout(self.mem_list_box)
        lay.addWidget(mem_card)

        lay.addWidget(QLabel("STATUS", objectName="section"))
        sc = QFrame(objectName="card")
        sl = QVBoxLayout(sc)
        sl.setContentsMargins(10, 9, 10, 9)
        self.lbl_hub_status = QLabel("", objectName="muted")
        self.lbl_hub_status.setWordWrap(True)
        sl.addWidget(self.lbl_hub_status)
        lay.addWidget(sc)

        # Appearance
        lay.addWidget(QLabel("APPEARANCE", objectName="section"))
        theme_row = QHBoxLayout()
        theme_row.setSpacing(6)
        self.theme_btns: dict[str, QPushButton] = {}
        for key, th in THEMES.items():
            b = QPushButton(th.label)
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _c=False, k=key: self.ctrl.set_theme(k))
            theme_row.addWidget(b, 1)
            self.theme_btns[key] = b
        lay.addLayout(theme_row)

        sz_row = QHBoxLayout()
        sz_row.addWidget(QLabel("Size", objectName="muted"))
        self.slider_size = QSlider(Qt.Horizontal)
        self.slider_size.setRange(64, 168)
        self.slider_size.setValue(self.ctrl.mascot_size)
        self.slider_size.valueChanged.connect(self.ctrl.set_mascot_size)
        self.lbl_size = QLabel(f"{self.ctrl.mascot_size} px", objectName="muted")
        sz_row.addWidget(self.slider_size, 1)
        sz_row.addWidget(self.lbl_size)
        lay.addLayout(sz_row)

        self.chk_cap = QCheckBox("Graduation cap")
        self.chk_cap.setChecked(self.ctrl.canvas.show_cap)
        self.chk_cap.toggled.connect(self.ctrl.set_show_cap)
        lay.addWidget(self.chk_cap)

        foot_row = QHBoxLayout()
        btn_clear = QPushButton("Clear chat", objectName="smallBtn")
        btn_clear.setCursor(Qt.PointingHandCursor)
        btn_clear.clicked.connect(self.ctrl.clear_chat_history)
        foot_row.addWidget(btn_clear)
        foot_row.addStretch(1)
        lay.addLayout(foot_row)

        shortcuts = QLabel(
            "Ctrl+Alt+U talk · Ctrl+Alt+D dictate · Ctrl+Alt+S mute · Ctrl+Alt+L notes · Ctrl+Alt+B mark",
            objectName="muted",
        )
        lay.addWidget(shortcuts)
        lay.addStretch(1)

        scroll.setWidget(page)
        ol.addWidget(scroll, 1)
        self.refresh_moodle_settings()
        self.refresh_audio_devices()
        return outer

    def refresh_hub_settings(self):
        """Load profile, voice flags and service status into Settings."""
        rt = self.ctrl.runtime
        gtcrn = find_gtcrn_model(Path(rt.config.root_dir)) if rt is not None else None
        self.chk_gtcrn_denoise.setEnabled(gtcrn is not None)
        self.chk_gtcrn_denoise.setToolTip("Uses gtcrn_simple.onnx" if gtcrn else
                                          "Put gtcrn_simple.onnx in the models folder to enable this.")
        if rt is None:
            self.lbl_hub_status.setText("Not connected to the runtime.")
            return
        mem = rt.memory
        prof = get_profile(mem)
        for w, val in ((self.cmb_major, prof["major"]), (self.cmb_citation, prof["citation_style"])):
            w.setCurrentIndex(max(0, w.findData(val)))
        if not self.inp_study_start.hasFocus():
            self.inp_study_start.setText(prof["study_window_start"])
        if not self.inp_study_end.hasFocus():
            self.inp_study_end.setText(prof["study_window_end"])
        self.spin_block.setValue(int(prof["preferred_block_minutes"]))
        for chk, key in ((self.chk_voice_selection, PREF_GRAB), (self.chk_gtcrn_denoise, PREF_GTCRN)):
            chk.blockSignals(True)
            chk.setChecked(get_flag(mem, key, True) and chk.isEnabled())
            chk.blockSignals(False)
        if hasattr(rt, "get_tts_settings"):
            tts_cfg = rt.get_tts_settings()
            for w, val in ((self.cmb_tts_mode, tts_cfg["tts_mode"]), (self.cmb_tts_voice, tts_cfg["tts_voice"])):
                w.blockSignals(True)
                w.setCurrentIndex(max(0, w.findData(val)))
                w.blockSignals(False)
        st = rt.get_moodle_status()
        speech = "loaded" if rt.speech.is_loaded else "ready to load"
        integ = rt.get_integrations_status() if hasattr(rt, "get_integrations_status") else {}
        search_label = "hybrid (FTS5 + vector)" if integ.get("vec_enabled") else "keyword (FTS5)"
        lines = [
            f"Moodle: {'connected' if st.get('configured') else 'not connected'}",
            f"Speech (Parakeet, CPU): {speech}",
            f"Noise reduction: {'available' if gtcrn else 'model not found'}",
            f"Moodle watcher: {'on' if getattr(rt, 'watcher', None) is not None and rt.watcher.enabled else 'off'}",
            f"Search: {search_label}",
        ]
        self.lbl_hub_status.setText("\n".join(lines))
        self.refresh_long_term_memories()

    def refresh_long_term_memories(self):
        while self.mem_list_box.count():
            it = self.mem_list_box.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        rt = self.ctrl.runtime
        if rt is None or not hasattr(rt, "list_long_term_memories"):
            self.lbl_mem_summary.setText("Long-term memory inactive.")
            return
        mems = rt.list_long_term_memories()
        if not mems:
            self.lbl_mem_summary.setText("No saved memories yet (tell me your name, skills, or goals anytime).")
            return
        self.lbl_mem_summary.setText(f"{len(mems)} remembered fact(s) shared across all conversations:")
        for m in mems[:12]:
            row = QWidget()
            rl = QHBoxLayout(row)
            rl.setContentsMargins(0, 0, 0, 0)
            rl.setSpacing(4)
            txt = QLabel(f"[{m.get('category', 'facts')}] {m.get('mem_key', '')}: {m.get('mem_value', '')}", objectName="muted")
            txt.setWordWrap(True)
            btn_x = QToolButton(text="×", toolTip="Forget this memory")
            btn_x.setFixedSize(16, 16)
            btn_x.setStyleSheet("min-width:16px;max-width:16px;min-height:16px;max-height:16px;font-size:8pt;")
            mid = str(m.get("id") or "")
            btn_x.clicked.connect(lambda _c=False, i=mid: (rt.delete_long_term_memory(i), self.refresh_long_term_memories()))
            rl.addWidget(txt, 1)
            rl.addWidget(btn_x, 0, Qt.AlignTop)
            self.mem_list_box.addWidget(row)

    def _save_profile(self):
        rt = self.ctrl.runtime
        if rt is None:
            return
        try:
            update_profile(rt.memory, major=self.cmb_major.currentData() or "",
                           citation_style=self.cmb_citation.currentData() or "APA",
                           study_window_start=self.inp_study_start.text(), study_window_end=self.inp_study_end.text(),
                           preferred_block_minutes=self.spin_block.value())
            self.lbl_profile_status.setText("Saved.")
        except (ValueError, TypeError) as exc:
            self.lbl_profile_status.setText(f"Not saved: {exc}")

    def _set_flag(self, key: str, on: bool):
        rt = self.ctrl.runtime
        if rt is not None:
            set_flag(rt.memory, key, on)

    def _on_tts_settings_changed(self, _idx: int = 0):
        rt = self.ctrl.runtime
        if rt is not None and hasattr(rt, "update_tts_settings"):
            rt.update_tts_settings(
                mode=str(self.cmb_tts_mode.currentData() or "voice_only"),
                voice=str(self.cmb_tts_voice.currentData() or "Kore"),
            )

    def refresh_moodle_settings(self):
        if self.ctrl.runtime is None:
            return
        st = self.ctrl.runtime.get_moodle_status()
        if st.get("moodle_url") and not self.inp_moodle_url.text().strip():
            self.inp_moodle_url.setText(st["moodle_url"])
        if st["configured"]:
            self.inp_moodle_token.setPlaceholderText("Token saved")
            who = st.get("student_name") or st.get("moodle_url")
            self.lbl_moodle_status.setText(f"{who} · {st['synced_courses']} courses · {st['open_deadlines']} deadlines")
        else:
            self.lbl_moodle_status.setText("Not connected.")

    def set_moodle_busy(self, busy: bool, message: str = ""):
        for b in (self.btn_mdl_test, self.btn_mdl_sync, self.btn_mdl_pdfs):
            b.setEnabled(not busy)
        if message:
            self.lbl_moodle_status.setText(message)

    def _on_moodle_save_test(self):
        if self.ctrl.runtime is None:
            return
        self.ctrl.runtime.save_and_test_moodle_async(
            moodle_url=self.inp_moodle_url.text().strip(),
            token=self.inp_moodle_token.text().strip(),
        )
        self.inp_moodle_token.clear()

    def refresh_audio_devices(self):
        self._syncing_audio_ui = True
        try:
            saved = self.ctrl.runtime.get_audio_settings() if self.ctrl.runtime else {
                "audio_source": "mic",
                "mic_device_name": "",
                "loopback_device_name": "",
                "auto_wrap_up": True,
                "lecture_reminders": True,
            }
            self.cmb_source.setCurrentIndex(max(0, self.cmb_source.findData(saved["audio_source"])))

            self.cmb_mic.clear()
            self.cmb_mic.addItem("Default microphone", userData="")
            for _, name in list_input_devices():
                self.cmb_mic.addItem(name, userData=name)
            m_idx = self.cmb_mic.findData(saved["mic_device_name"])
            self.cmb_mic.setCurrentIndex(m_idx if m_idx >= 0 else 0)

            self.cmb_loopback.clear()
            if loopback_available():
                self.cmb_loopback.addItem("Default speaker", userData="")
                for _, name, is_def in list_loopback_devices():
                    self.cmb_loopback.addItem(f"{name} (default)" if is_def else name, userData=name)
                l_idx = self.cmb_loopback.findData(saved["loopback_device_name"])
                self.cmb_loopback.setCurrentIndex(l_idx if l_idx >= 0 else 0)
            else:
                self.cmb_loopback.addItem("Loopback unavailable", userData="")

            self.chk_auto_wrap.setChecked(bool(saved["auto_wrap_up"]))
            self.chk_reminders.setChecked(bool(saved["lecture_reminders"]))
            self._update_audio_combo_enabled(saved["audio_source"])
        finally:
            self._syncing_audio_ui = False

    def _update_audio_combo_enabled(self, source: str):
        self.cmb_mic.setEnabled(source in ("mic", "both"))
        self.cmb_loopback.setEnabled(source in ("system", "both") and loopback_available())

    def _on_audio_settings_changed(self):
        if self._syncing_audio_ui or self.ctrl.runtime is None:
            return
        src = str(self.cmb_source.currentData() or "mic")
        self._update_audio_combo_enabled(src)
        self.ctrl.runtime.update_audio_settings(
            audio_source=src,
            mic_device_name=str(self.cmb_mic.currentData() or ""),
            loopback_device_name=str(self.cmb_loopback.currentData() or ""),
            auto_wrap_up=self.chk_auto_wrap.isChecked(),
            lecture_reminders=self.chk_reminders.isChecked(),
        )

    TAB_INDEX = {"chat": 0, "dashboard": 1, "assignments": 2, "settings": 3}

    def select_tab(self, key: str):
        key = "dashboard" if key == "today" else key
        self.stack.setCurrentIndex(self.TAB_INDEX.get(key, 3))
        if key == "dashboard":
            self.dashboard_page.refresh()
        elif key == "assignments":
            self.assignments_page.refresh()
        elif key == "settings":
            self.refresh_hub_settings()
        for k, b in self.tabs.items():
            b.blockSignals(True)
            b.setChecked(k == key)
            b.blockSignals(False)

    def sync_controls(self):
        for k, b in self.theme_btns.items():
            b.blockSignals(True)
            b.setChecked(k == self.ctrl.canvas.theme.key)
            b.blockSignals(False)
        self.slider_size.blockSignals(True)
        self.slider_size.setValue(self.ctrl.mascot_size)
        self.slider_size.blockSignals(False)
        self.lbl_size.setText(f"{self.ctrl.mascot_size} px")
        self.chk_cap.blockSignals(True)
        self.chk_cap.setChecked(self.ctrl.canvas.show_cap)
        self.chk_cap.blockSignals(False)

    def paintEvent(self, _):
        _paint_obsidian_panel(self, radius=16.0, pad=8)


class MascotWindow(QWidget):
    """Main floating 2D desktop mascot window."""

    def __init__(self, initial_size: int = 112, runtime: Optional["AgentRuntime"] = None):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Window)
        self.setWindowTitle(APP_NAME)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setMouseTracking(True)
        self.setStyleSheet(GLASS_STYLE)

        self.runtime = runtime
        self.mascot_size = int(initial_size)
        self._drag_offset: Optional[QPoint] = None
        self._press_global: Optional[QPoint] = None
        self._last_drag_x: int = 0
        self._drag_moved: bool = False
        self._hovered_mascot: bool = False
        self._hovered_dock: bool = False
        self._idle_timers: list[QTimer] = []
        self._bridge: Optional[QtEventBridge] = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.canvas = MascotCanvas(self)
        self.canvas.simulate_audio = False
        lay.addWidget(self.canvas)
        self.setFixedSize(self.mascot_size, self.mascot_size)

        self.dock = _HoverDock(
            on_enter=self._on_dock_enter,
            on_leave=self._on_dock_leave,
            actions={
                "voice": self.toggle_voice_ask,
                "notes": self.toggle_listening,
                "drawer": self.toggle_drawer,
                "sleep": self.toggle_sleep,
            },
        )
        self.bubble = _SpeechBubble(
            on_approve=self._on_bubble_accept,
            on_dismiss=self._on_bubble_reject,
            on_open_chat=lambda: self._open_drawer_tab("chat"),
            on_stop_tts=self.stop_speaking,
            on_hover_enter=lambda: (
                self.runtime.record_external_window()
                if self.runtime is not None and hasattr(self.runtime, "record_external_window")
                else None
            ),
        )
        self.drawer = _CompanionDrawer(self)

        self._last_tick = time.perf_counter()
        self._anim_timer = QTimer(self, interval=20, timeout=self._tick)
        self._anim_timer.start()
        self._hide_dock_timer = QTimer(self, singleShot=True, interval=320, timeout=self._maybe_hide_dock)

        if self.runtime is not None:
            self._bridge = QtEventBridge(self.runtime.bus, parent=self)
            self._bridge.connect_handler(self._on_agent_event)
            active_tid = self.runtime.get_active_thread_id() if hasattr(self.runtime, "get_active_thread_id") else ""
            rows = (
                self.runtime.memory.list_messages(limit=30, thread_id=active_tid)
                if active_tid
                else self.runtime.memory.list_messages(limit=24)
            )
            self.drawer.load_chat_history(rows)
            self.drawer.refresh_conversations()
            self._reload_approvals()
            if self.runtime.memory.list_approvals(status="pending"):
                self.canvas.set_state(MascotState.NEEDS_APPROVAL, bounce=False)
        else:
            self.drawer.load_chat_history([])
            self.drawer.refresh_conversations()

        self._place_bottom_right()
        self._setup_tray()
        self.drawer.sync_controls()
        icon = make_tray_icon()
        self.setWindowIcon(icon)
        self.drawer.setWindowIcon(icon)

    def _screen_geo(self):
        scr = QGuiApplication.screenAt(self.frameGeometry().center()) or self.screen() or QGuiApplication.primaryScreen()
        return scr.availableGeometry()

    def _place_bottom_right(self):
        geo = self._screen_geo()
        self.move(geo.right() - self.width() - 36, geo.bottom() - self.height() - 56)

    def _setup_tray(self):
        self.tray = None
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        self.tray = QSystemTrayIcon(make_tray_icon(), self)
        self.tray.setToolTip(APP_NAME)
        m = QMenu()
        m.addAction(f"Open {APP_NAME}", self.toggle_drawer)
        m.addAction("Talk (Ctrl+Alt+U)", self.toggle_voice_ask)
        m.addAction("Stop speaking (Ctrl+Alt+S)", self.stop_speaking)
        m.addAction("Lecture notes (Ctrl+Alt+L)", self.toggle_listening)
        m.addAction("Settings", self.open_settings)
        m.addAction("Dashboard", lambda: self._open_drawer_tab("dashboard"))
        m.addAction("Check Moodle now", lambda: self.runtime and self.runtime.check_proactive_now_async())
        m.addSeparator()
        m.addAction("Quit", self.quit_app)
        self.tray.setContextMenu(m)
        self.tray.activated.connect(lambda r: self.show() if r == QSystemTrayIcon.Trigger else None)
        self.tray.show()

    def _reset_position(self):
        self._place_bottom_right()
        self._reposition_companions()

    def _tick(self):
        now = time.perf_counter()
        dt = now - self._last_tick
        self._last_tick = now
        tts = getattr(self.runtime, "tts", None) if self.runtime is not None else None
        if tts is not None and self.canvas.speaking:
            try:
                self.canvas.speech_level = float(tts.speech_level)
            except Exception:
                self.canvas.speech_level = 0.0
        else:
            self.canvas.speech_level = 0.0
        self.canvas.step(dt)

    # -- Bubble actions ------------------------------------------------------
    def _on_bubble_accept(self, kind: str, action_id: str, meta: dict[str, Any]):
        if kind.startswith("proactive_") and self.runtime is not None:
            self.runtime.proactive_accept_async(kind[len("proactive_"):], action_id)
        elif kind == "lecture_prompt" and self.runtime is not None:
            self.runtime.accept_lecture_prompt(
                action_id,
                course_code=str(meta.get("course_code", "")),
                title=str(meta.get("title", "")),
            )
        else:
            self.approve_action(action_id)

    def _on_bubble_reject(self, kind: str, action_id: str, _meta: dict[str, Any]):
        if kind.startswith("proactive_"):
            if self.runtime is not None:
                self.runtime.proactive_reject(kind[len("proactive_"):], action_id)
            return
        if kind == "lecture_prompt" and self.runtime is not None:
            self.runtime.dismiss_lecture_prompt(action_id)
        else:
            self.dismiss_action(action_id)

    # -- EventBus handler (Qt main thread) -----------------------------------
    def _on_agent_event(self, ev: Event):
        et = ev.type
        p = ev.payload

        if et == EventType.AUDIO_LEVEL:
            mode = p.get("mode", "idle")
            self.canvas.audio_level = float(p.get("level", 0.0)) if mode in ("lecture", "voice") else 0.0
            return

        if et == EventType.VOICE_STATE:
            active = bool(p.get("active", False))
            ready = bool(p.get("ready", True))
            transcript = str(p.get("transcript", "")).strip()
            self.drawer.set_voice_active(active)
            self._sync_dock_flags()
            if active:
                title = "Listening..." if ready else "Loading voice..."
                body = "Just speak." if ready else "One moment."
                note = str(p.get("note", "")).strip()
                if note:
                    body = f"{note} {body}"
                self.drawer.set_activity(f"{title} {note}".strip())
                if note or not self.drawer.isVisible():
                    self.show_bubble("", title, body, auto_hide_ms=0)
            else:
                self.canvas.audio_level = 0.0
                if transcript:
                    self.drawer.set_activity("Thinking...")
                    if not self.drawer.isVisible():
                        short_t = (transcript[:92] + "...") if len(transcript) > 95 else transcript
                        self.show_bubble("", "You", f"\"{short_t}\"", auto_hide_ms=2600)
                else:
                    self.drawer.set_activity("")
                    self.bubble.hide()

        elif et == EventType.LECTURE_STARTED:
            self.drawer.show_recording_bar(str(p.get("course_code", "")))
            self._sync_dock_flags()

        elif et == EventType.LECTURE_BOOKMARKED:
            self.canvas.trigger_bounce(0.14)
            loc = p.get("locator", "00:00")
            self.show_bubble("", f"Marked {loc}", "", auto_hide_ms=1600)

        elif et == EventType.LECTURE_STOPPED:
            self.drawer.hide_recording_bar()
            self.canvas.audio_level = 0.0
            chunks = int(p.get("chunk_count", 0))
            body = "Summarizing notes..." if chunks > 0 else "Saved."
            self.show_bubble("", "Notes stopped", body, auto_hide_ms=2800)
            self._sync_dock_flags()

        elif et == EventType.LECTURE_PROMPT:
            eid = str(p.get("event_id", ""))
            cc = str(p.get("course_code", ""))
            ttl = str(p.get("title", "Class"))
            hhmm = str(p.get("start_at", ""))[-5:]
            self.show_bubble(
                "CLASS",
                f"{ttl} ({hhmm})" if hhmm else ttl,
                "Start taking notes?",
                auto_hide_ms=0,
                action_id=eid,
                action_kind="lecture_prompt",
                action_meta={"course_code": cc, "title": ttl},
                approve_label="Start Notes",
                reject_label="Not in class",
                tag_tone="badgeRev",
            )

        elif et == EventType.MOODLE_STATUS:
            busy = bool(p.get("busy", False))
            ok = bool(p.get("ok", True))
            msg = str(p.get("message", ""))
            self.drawer.set_moodle_busy(busy, msg)
            if not busy and ok:
                self.drawer.refresh_moodle_settings()

        elif et == EventType.RUN_STARTED:
            self._cancel_idle_timers()
            self.drawer.set_running(True, "Thinking...")
            self.drawer.add_chat_message("user", str(p.get("prompt", "")))

        elif et == EventType.STATE_CHANGED:
            try:
                st = MascotState(p.get("state", "idle"))
            except ValueError:
                st = MascotState.IDLE
            tool = str(p.get("tool", ""))
            is_rec = bool(self.runtime and self.runtime.lecture_mgr.is_recording)
            if st == MascotState.IDLE and is_rec:
                st = MascotState.LISTENING
            self.canvas.set_state(st, tool=tool if tool else None)
            self._sync_dock_flags()
            if st == MascotState.HAPPY:
                self._schedule_idle_return(MascotState.HAPPY, delay_ms=1100 if is_rec else 2600)

        elif et == EventType.TOOL_STARTED:
            badge = str(p.get("badge", ""))
            _, lbl, _ = TOOL_BADGES.get(badge, ("", "", ""))
            status = f"Checking {lbl}..." if lbl else "Working..."
            self.drawer.set_running(True, status)
            if not self.drawer.isVisible():
                self.show_bubble("", status, "", auto_hide_ms=2200)

        elif et == EventType.APPROVAL_REQUESTED:
            self._reload_approvals()

        elif et == EventType.APPROVAL_RESOLVED:
            decision = str(p.get("decision", ""))
            summary = str(p.get("summary", ""))
            self._reload_approvals()
            if decision == "approved":
                self.show_bubble("", "Done", summary, auto_hide_ms=3200)
                self.drawer.add_chat_message("assistant", summary)
            elif decision == "rejected":
                self.show_bubble("", "Cancelled", "", auto_hide_ms=1800)
            elif decision == "failed":
                self.show_bubble("", "Failed", summary, auto_hide_ms=4000)

        elif et == EventType.ACTION_UNDONE:
            self.drawer.mark_undone(str(p.get("audit_id", "")))
            self.show_bubble("", "Undone", str(p.get("summary", "")), auto_hide_ms=2400)
            if self.runtime is not None and not self.runtime.lecture_mgr.is_recording:
                self.drawer.hide_recording_bar()
                self._sync_dock_flags()

        elif et == EventType.ASSISTANT_MESSAGE:
            self.drawer.add_chat_message(
                "assistant",
                str(p.get("text", "")),
                undo_audits=list(p.get("undoable_audits") or []),
                run_id=str(p.get("run_id", "")),
                generated_files=list(p.get("generated_files") or []),
            )

        elif et == EventType.TOKEN_DELTA:
            self.drawer.append_stream(str(p.get("run_id", "")), str(p.get("text", "")))

        elif et == EventType.STEP_PROGRESS:
            self.drawer.set_step(str(p.get("label") or p.get("node") or ""), p.get("iter"))
            if not self.drawer.isVisible() and p.get("label"):
                self.show_bubble("", str(p["label"]), "", auto_hide_ms=2200)

        elif et == EventType.RUBRIC_UPDATED:
            self.drawer.assignments_page.on_rubric_updated(str(p.get("assign_id", "")), list(p.get("rubric") or []))

        elif et == EventType.ARTIFACT_UPDATED:
            self.drawer.assignments_page.on_artifact_updated(
                str(p.get("assign_id", "")), str(p.get("rel_path", "")), str(p.get("sha256", "")), str(p.get("status", "")))

        elif et == EventType.POLICY_ADVISORY:
            warning = str(p.get("warning", ""))
            self.drawer.assignments_page.on_policy_advisory(str(p.get("assign_id", "")), warning)
            if warning:
                self.drawer.add_chat_message("assistant", f"Note on AI use: {warning}")

        elif et == EventType.TTS_STATE:
            speaking = bool(p.get("speaking", False))
            key = str(p.get("key", ""))
            self.drawer.set_tts_speaking(speaking, active_key=key)
            self.bubble.set_tts_speaking(speaking)
            self.canvas.speaking = speaking
            self._reposition_companions()

        elif et == EventType.BUBBLE_NOTICE:
            aid = str(p.get("approval_id", ""))
            if not aid and self.drawer.isVisible():
                return
            self.show_bubble(
                str(p.get("tag", "")),
                str(p.get("title", "")),
                str(p.get("body", "")),
                auto_hide_ms=int(p.get("auto_hide_ms", 3800)),
                action_id=aid,
                action_kind="approval",
                approve_label=str(p.get("approve_label", "Approve")),
                open_chat=bool(p.get("open_chat", False)),
                truncated=bool(p.get("truncated", False)),
            )

        elif et == EventType.MEMORY_UPDATED:
            current = self.drawer.stack.currentWidget() if self.drawer.isVisible() else None
            if current is self.drawer.dashboard_page:
                self.drawer.dashboard_page.refresh(rebuild_brief=True)
                if p.get("status"):
                    self.drawer.dashboard_page.set_status(str(p["status"]))
            elif current is self.drawer.assignments_page:
                self.drawer.assignments_page.refresh()

        elif et == EventType.PROACTIVE_ALERT:
            if self.drawer.isVisible() and self.drawer.stack.currentWidget() is self.drawer.today_page:
                self.drawer.today_page.refresh()
            tag, title, body = str(p.get("tag", "")), str(p.get("title", "")), str(p.get("body", ""))
            kind = str(p.get("kind") or "info")
            aid = str(p.get("action_id", "")) if kind in ("undo", "plan") else ""
            labels = {"undo": ("Undo", "Keep"), "plan": ("Add plan", "Skip")}.get(kind, ("OK", "Close"))
            self.show_bubble(
                tag, title, body,
                auto_hide_ms=0 if aid else (20000 if tag in ("TODAY", "WEEK") else 12000),
                action_id=aid,
                action_kind=f"proactive_{kind}",
                approve_label=labels[0],
                reject_label=labels[1],
            )
            if self.tray is not None and self.tray.supportsMessages():
                self.tray.showMessage(f"{APP_NAME}: {title}", strip_markdown_for_plain(body), QSystemTrayIcon.Information, 10000)

        elif et == EventType.RUN_ERROR:
            self.drawer.add_chat_message("assistant", f"Error: {p.get('error', 'Something went wrong.')}")

        elif et == EventType.RUN_FINISHED:
            self.drawer.set_running(False)
            self.drawer.set_step("")
            self.drawer.refresh_conversations()
            self._reload_approvals()
            if self.runtime is not None and self.runtime.lecture_mgr.is_recording:
                self.canvas.set_state(MascotState.LISTENING, bounce=False)
                self._sync_dock_flags()

    def _reload_approvals(self):
        if self.runtime is None:
            return
        pending = self.runtime.memory.list_approvals(status="pending", limit=20)
        self.drawer.set_pending_approvals(pending)

    # -- Anchoring -----------------------------------------------------------
    def _reposition_companions(self):
        geo = self._screen_geo()
        mg = self.frameGeometry()

        if self.dock.isVisible():
            dw, dh = self.dock.width(), self.dock.height()
            dx = max(geo.left() + 6, min(geo.right() - dw - 6, mg.center().x() - dw // 2))
            dy_below = mg.bottom() - 6
            dy_above = mg.top() - dh + 6
            dy = dy_below if (dy_below + dh <= geo.bottom() - 4) else max(geo.top() + 4, dy_above)
            self.dock.move(dx, dy)

        if self.bubble.isVisible():
            bw, bh = self.bubble.width(), self.bubble.height()
            on_right_half = mg.center().x() > geo.center().x()
            bx = (mg.left() - bw + 6) if on_right_half else (mg.right() - 6)
            bx = max(geo.left() + 6, min(geo.right() - bw - 6, bx))
            by = max(geo.top() + 8, min(geo.bottom() - bh - 8, mg.center().y() - bh // 2 - 8))
            self.bubble.move(bx, by)

        if self.drawer.isVisible():
            pw, ph = self.drawer.width(), self.drawer.height()
            on_right_half = mg.center().x() > geo.center().x()
            px = (mg.left() - pw - 6) if on_right_half else (mg.right() + 6)
            px = max(geo.left() + 8, min(geo.right() - pw - 8, px))
            py = max(geo.top() + 8, min(geo.bottom() - ph - 8, mg.bottom() - ph))
            self.drawer.move(px, py)

    # -- Actions -------------------------------------------------------------
    def send_prompt(self, text: str):
        clean = (text or "").strip()
        if not clean or self.runtime is None:
            return
        cmd = clean.lower()
        if cmd in {"/stop", "/mute", "/quiet", "/shh"}:
            self.stop_speaking()
            if cmd == "/stop" and self.drawer._is_running:
                self.cancel_run()
            self.drawer.set_activity("")
            return
        if self.runtime.is_sleeping:
            self.runtime.set_sleeping(False)
        self.runtime.submit_prompt(clean)

    def stop_speaking(self):
        if self.runtime is not None and hasattr(self.runtime, "stop_speaking"):
            self.runtime.stop_speaking()

    def cancel_run(self):
        if self.runtime is not None:
            self.runtime.cancel_current()
            self.drawer.set_activity("Stopping...")

    def toggle_voice_ask(self):
        if self.runtime is not None:
            self.runtime.toggle_voice_ask()

    def toggle_listening(self):
        if self.runtime is not None:
            if self.runtime.is_sleeping:
                self.runtime.set_sleeping(False)
            self.runtime.toggle_lecture_async()

    def stop_lecture(self):
        if self.runtime is not None and self.runtime.lecture_mgr.is_recording:
            self.runtime.stop_lecture_async()

    def bookmark_lecture(self):
        if self.runtime is not None:
            self.runtime.bookmark_lecture_async()

    def sync_moodle(self, *, download_files: bool = False):
        if self.runtime is not None:
            self.runtime.sync_moodle_async(download_files=download_files)

    def approve_action(self, action_id: str):
        if self.runtime is not None and action_id:
            self.runtime.approve_async(action_id)

    def dismiss_action(self, action_id: str):
        if self.runtime is not None and action_id:
            self.runtime.reject_async(action_id)

    def undo_action(self, audit_id: str):
        if self.runtime is not None and audit_id:
            self.runtime.undo_async(audit_id)

    def clear_chat_history(self):
        if self.runtime is not None:
            tid = self.runtime.get_active_thread_id() if hasattr(self.runtime, "get_active_thread_id") else ""
            if tid:
                self.runtime.memory.clear_messages(thread_id=tid)
            else:
                self.runtime.memory.clear_messages()
        self.drawer.load_chat_history([])
        self.drawer.refresh_conversations()

    def set_theme(self, key: str):
        self.canvas.set_theme(key)
        self.drawer.sync_controls()

    def set_show_cap(self, on: bool):
        self.canvas.set_show_cap(on)
        self.drawer.sync_controls()

    def set_mascot_size(self, px: int):
        px = max(60, min(168, int(px)))
        if px == self.mascot_size:
            return
        center = self.frameGeometry().center()
        self.mascot_size = px
        self.setFixedSize(px, px)
        self.move(center.x() - px // 2, center.y() - px // 2)
        self._reposition_companions()
        self.drawer.sync_controls()

    def toggle_sleep(self):
        sleeping = self.canvas.state != MascotState.SLEEPING
        self._cancel_idle_timers()
        self.canvas.set_state(MascotState.SLEEPING if sleeping else MascotState.IDLE)
        if self.runtime is not None:
            self.runtime.set_sleeping(sleeping)
        self.bubble.hide()
        self._sync_dock_flags()

    def toggle_drawer(self):
        if self.drawer.isVisible():
            self.drawer.hide()
        else:
            self._open_drawer_tab("chat")
        self._sync_dock_flags()

    def open_settings(self):
        self._open_drawer_tab("settings")
        self._sync_dock_flags()

    def _open_drawer_tab(self, tab: str):
        if self.runtime is not None and hasattr(self.runtime, "record_external_window"):
            self.runtime.record_external_window()
        self.drawer.sync_controls()
        self.drawer.refresh_moodle_settings()
        self._reload_approvals()
        self.drawer.select_tab(tab)
        self.drawer.show()
        self.drawer.raise_()
        self.drawer.activateWindow()
        self._reposition_companions()
        if tab == "chat":
            self.drawer.input_box.setFocus()

    def show_bubble(self, tag: str, title: str, body: str, **kwargs):
        self.bubble.show_message(tag, title, body, **kwargs)
        self._reposition_companions()

    def _cancel_idle_timers(self):
        for t in self._idle_timers:
            t.stop()
        self._idle_timers.clear()

    def _schedule_idle_return(self, expected: MascotState, delay_ms: int = 2600):
        t = QTimer(self, singleShot=True, timeout=lambda: self._return_idle_if(expected))
        t.start(delay_ms)
        self._idle_timers.append(t)

    def _return_idle_if(self, expected: MascotState):
        if self.canvas.state != expected:
            return
        if self.runtime is not None and self.runtime.lecture_mgr.is_recording:
            nxt = MascotState.LISTENING
        elif self.runtime is not None and self.runtime.memory.list_approvals(status="pending"):
            nxt = MascotState.NEEDS_APPROVAL
        else:
            nxt = MascotState.IDLE
        self.canvas.set_state(nxt, bounce=False)
        self._sync_dock_flags()

    # -- Hover dock ----------------------------------------------------------
    def _sync_dock_flags(self):
        voice = bool(self.runtime and self.runtime.lecture_mgr.is_voice_active)
        rec = bool(self.runtime and self.runtime.lecture_mgr.is_recording)
        self.dock.set_active_flags(
            voice=voice,
            recording=rec,
            sleeping=(self.canvas.state == MascotState.SLEEPING),
            drawer_open=self.drawer.isVisible(),
        )

    def _show_dock(self):
        self._hide_dock_timer.stop()
        self._sync_dock_flags()
        if not self.dock.isVisible():
            self.dock.show()
            self.dock.raise_()
        self._reposition_companions()

    def _on_dock_enter(self):
        self._hovered_dock = True
        self._hide_dock_timer.stop()

    def _on_dock_leave(self):
        self._hovered_dock = False
        self._hide_dock_timer.start()

    def _maybe_hide_dock(self):
        if not self._hovered_mascot and not self._hovered_dock:
            self.dock.hide()

    # -- Mouse, wheel & context menu -----------------------------------------
    def enterEvent(self, e):
        super().enterEvent(e)
        self._hovered_mascot = True
        self.canvas.set_hovered(True)
        self._show_dock()

    def leaveEvent(self, e):
        super().leaveEvent(e)
        self._hovered_mascot = False
        self.canvas.set_hovered(False)
        self._hide_dock_timer.start()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            gp = e.globalPosition().toPoint()
            self._press_global = gp
            self._last_drag_x = gp.x()
            self._drag_moved = False
            self._drag_offset = gp - self.frameGeometry().topLeft()
            self.canvas.trigger_bounce(-0.10)

    def mouseMoveEvent(self, e):
        if self._drag_offset is not None and (e.buttons() & Qt.LeftButton):
            gp = e.globalPosition().toPoint()
            if self._press_global and (gp - self._press_global).manhattanLength() >= 5:
                self._drag_moved = True
            vx = float(gp.x() - self._last_drag_x)
            self._last_drag_x = gp.x()
            self.canvas.set_drag_velocity(vx)
            self.move(gp - self._drag_offset)
            self._reposition_companions()

    def mouseReleaseEvent(self, e):
        if self._drag_offset is not None:
            moved = self._drag_moved
            self._drag_offset = None
            self._press_global = None
            self._drag_moved = False
            if moved:
                geo = self._screen_geo()
                x, y = self.x(), self.y()
                if abs(x - (geo.left() + 14)) <= 28:
                    x = geo.left() + 14
                elif abs((x + self.width()) - (geo.right() - 14)) <= 28:
                    x = geo.right() - self.width() - 14
                y = max(geo.top() + 8, min(geo.bottom() - self.height() - 8, y))
                self.move(x, y)
                self._reposition_companions()
                self.canvas.trigger_bounce(0.14)
            elif e.button() == Qt.LeftButton:
                self.canvas.trigger_bounce(0.14)
                self.toggle_drawer()

    def wheelEvent(self, e):
        if e.modifiers() & Qt.ControlModifier:
            delta = 8 if e.angleDelta().y() > 0 else -8
            self.set_mascot_size(self.mascot_size + delta)
            e.accept()
            return
        super().wheelEvent(e)

    def contextMenuEvent(self, e):
        menu = QMenu(self)
        menu.setStyleSheet(GLASS_STYLE)
        menu.addAction(f"Open {APP_NAME}", self.toggle_drawer)
        menu.addAction("Talk (Ctrl+Alt+U)", self.toggle_voice_ask)
        if self.runtime is not None and getattr(self.runtime, "tts", None) is not None and self.runtime.tts.is_speaking:
            menu.addAction("Stop speaking (Ctrl+Alt+S)", self.stop_speaking)
        is_rec = bool(self.runtime and self.runtime.lecture_mgr.is_recording)
        menu.addAction("Stop notes (Ctrl+Alt+L)" if is_rec else "Start notes (Ctrl+Alt+L)", self.toggle_listening)
        if is_rec:
            menu.addAction("Bookmark moment (Ctrl+Alt+B)", self.bookmark_lecture)
        menu.addSeparator()
        menu.addAction("Settings", self.open_settings)
        menu.addAction("Wake up" if self.canvas.state == MascotState.SLEEPING else "Sleep", self.toggle_sleep)
        menu.addAction("Reset position", self._reset_position)
        menu.addSeparator()
        menu.addAction("Quit", self.quit_app)
        menu.exec(e.globalPos())

    def quit_app(self):
        self._cancel_idle_timers()
        self._anim_timer.stop()
        if self._bridge is not None:
            self._bridge.close()
        self.dock.close()
        self.bubble.close()
        for pw in list(getattr(self.drawer, "_preview_windows", ())):
            try:
                pw.close()
            except Exception:
                pass
        self.drawer.close()
        if self.tray:
            self.tray.hide()
        if self.runtime is not None:
            self.runtime.shutdown()
        QApplication.instance().quit()
