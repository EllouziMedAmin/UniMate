"""Frameless floating 2D desktop mascot + companion glass overlays.

Architecture (clean separation so invisible areas NEVER block clicks in other apps):
- ``MascotWindow``: compact transparent window holding ``MascotCanvas`` (draggable,
  magnetic screen-edge snap, velocity tilt, Ctrl+Scroll resize, right-click menu).
- ``_HoverDock``: tiny monochrome action pill fading in below/above the mascot on hover.
- ``_SpeechBubble``: auto-flipping frosted glass bubble (captions, tool updates, or
  interactive 1-click Approval Cards).
- ``_CompanionDrawer``: Eloquent-style obsidian drawer with 3 tabs:
    1. ``States``    - live preview every mascot state, theme, cap, size & Run Demo Flow
    2. ``Agent``     - live multi-step tool-call trace
    3. ``Approvals`` - human-in-the-loop approval cards (Calendar / Email / Moodle draft)
"""

from __future__ import annotations

import math
import time
from typing import Callable, Optional

from PySide6.QtCore import QPoint, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QColor,
    QCursor,
    QGuiApplication,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizeGrip,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QSystemTrayIcon,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .mascot_canvas import MascotCanvas
from .states import MascotState, STATE_LABELS, THEMES, TOOL_BADGES

APP_NAME = "UniMate"

GLASS_STYLE = """
QLabel { color: #f4f4f5; font: 9pt "Segoe UI"; background: transparent; }
QLabel#title { color: #ffffff; font: 600 10pt "Segoe UI"; }
QLabel#muted { color: #a1a1aa; font: 8.3pt "Segoe UI"; }
QLabel#section { color: #71717a; font: 700 7.5pt "Segoe UI"; letter-spacing: 0.8px; }
QLabel#badge {
    color: #e4e4e7; background: rgba(255,255,255,16); border-radius: 6px;
    padding: 1px 6px; font: 600 7.5pt "Segoe UI";
}
QToolButton {
    color: #e4e4e7; background: rgba(255,255,255,12); border: none; border-radius: 12px;
    min-width: 24px; max-width: 24px; min-height: 24px; max-height: 24px;
    font: 9pt "Segoe UI Symbol"; padding: 0;
}
QToolButton:hover { background: rgba(255,255,255,28); color: #ffffff; }
QToolButton[active="true"] { background: #f4f4f5; color: #09090b; }
QPushButton {
    color: #e4e4e7; background: rgba(255,255,255,11);
    border: 1px solid rgba(255,255,255,18); border-radius: 8px;
    padding: 5px 10px; font: 8.5pt "Segoe UI";
}
QPushButton:hover { background: rgba(255,255,255,22); color: #ffffff; }
QPushButton:checked {
    background: #f4f4f5; color: #09090b; border: 1px solid #ffffff; font-weight: 600;
}
QPushButton#primary {
    background: #f4f4f5; color: #09090b; border: none; font: 600 8.5pt "Segoe UI";
    padding: 6px 12px; border-radius: 8px;
}
QPushButton#primary:hover { background: #ffffff; }
QPushButton#tabBtn {
    color: #a1a1aa; background: transparent; border: none; border-radius: 7px;
    padding: 4px 10px; font: 600 8.3pt "Segoe UI";
}
QPushButton#tabBtn:hover { color: #f4f4f5; }
QPushButton#tabBtn:checked { background: rgba(255,255,255,20); color: #ffffff; border: none; }
QFrame#tabBar {
    background: rgba(255,255,255,8); border: 1px solid rgba(255,255,255,14); border-radius: 9px;
}
QFrame#card {
    background: rgba(255,255,255,7); border: 1px solid rgba(255,255,255,15); border-radius: 10px;
}
QCheckBox { color: #d4d4d8; font: 8.5pt "Segoe UI"; spacing: 6px; background: transparent; }
QScrollArea { background: transparent; border: none; }
QSlider::groove:horizontal { height: 4px; background: rgba(255,255,255,24); border-radius: 2px; }
QSlider::sub-page:horizontal { background: #f4f4f5; border-radius: 2px; }
QSlider::handle:horizontal {
    background: #ffffff; width: 13px; height: 13px; margin: -5px 0; border-radius: 6px;
}
QMenu {
    background: #121318; color: #f4f4f5; border: 1px solid rgba(255,255,255,24);
    border-radius: 10px; padding: 5px; font: 9pt "Segoe UI";
}
QMenu::item { padding: 5px 14px; border-radius: 6px; }
QMenu::item:selected { background: rgba(255,255,255,18); }
QMenu::separator { height: 1px; background: rgba(255,255,255,14); margin: 4px 8px; }
"""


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
    p.fillPath(path, QColor(11, 12, 16, 245))
    sheen = QLinearGradient(card.left(), card.top(), card.left(), card.top() + min(28.0, card.height() * 0.35))
    sheen.setColorAt(0.0, QColor(255, 255, 255, 13))
    sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
    p.fillPath(path, sheen)
    p.setPen(QPen(QColor(255, 255, 255, 32), 1.0))
    p.drawRoundedRect(card.adjusted(0.5, 0.5, -0.5, -0.5), max(1.0, radius - 0.5), max(1.0, radius - 0.5))


def make_tray_icon() -> QIcon:
    pm = QPixmap(64, 64)
    pm.fill(Qt.transparent)
    canvas = MascotCanvas()
    canvas.resize(64, 64)
    canvas.render(pm)
    return QIcon(pm)


class _HoverDock(QWidget):
    """Floating quick-action pill shown under/above the mascot when hovered."""

    def __init__(self, on_enter: Callable, on_leave: Callable, actions: dict[str, Callable]):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setStyleSheet(GLASS_STYLE)
        self._on_enter = on_enter
        self._on_leave = on_leave

        lay = QHBoxLayout(self)
        lay.setContentsMargins(13, 8, 13, 10)
        lay.setSpacing(5)

        self.btn_listen = QToolButton(text="●", toolTip="Toggle Listening (Demo)")
        self.btn_listen.clicked.connect(actions["listen"])
        self.btn_demo = QToolButton(text="▶", toolTip="Play Lecture → Moodle → Calendar Demo")
        self.btn_demo.clicked.connect(actions["demo"])
        self.btn_snip = QToolButton(text="✂", toolTip="Preview Exercise Snip state")
        self.btn_snip.clicked.connect(actions["snip"])
        self.btn_drawer = QToolButton(text="▤", toolTip="Open UniMate Studio")
        self.btn_drawer.clicked.connect(actions["drawer"])
        self.btn_sleep = QToolButton(text="☾", toolTip="Toggle Sleep / Quiet mode")
        self.btn_sleep.clicked.connect(actions["sleep"])

        for b in (self.btn_listen, self.btn_demo, self.btn_snip, self.btn_drawer, self.btn_sleep):
            b.setCursor(Qt.PointingHandCursor)
            lay.addWidget(b)
        self.adjustSize()

    def set_active_flags(self, listening: bool, sleeping: bool, drawer_open: bool):
        for btn, flag in ((self.btn_listen, listening), (self.btn_sleep, sleeping), (self.btn_drawer, drawer_open)):
            btn.setProperty("active", "true" if flag else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def paintEvent(self, _):
        _paint_obsidian_panel(self, radius=16.0, pad=6)

    def enterEvent(self, e):
        super().enterEvent(e)
        self._on_enter()

    def leaveEvent(self, e):
        super().leaveEvent(e)
        self._on_leave()


class _SpeechBubble(QWidget):
    """Auto-flipping floating speech bubble & optional 1-click Approval Card."""

    def __init__(self, on_approve: Callable[[str], None], on_dismiss: Callable[[str], None]):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setStyleSheet(GLASS_STYLE)
        self._on_approve = on_approve
        self._on_dismiss = on_dismiss
        self._action_id = ""

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 13, 18, 15)
        lay.setSpacing(6)

        hdr = QHBoxLayout()
        hdr.setSpacing(6)
        self.lbl_tag = QLabel("LIVE", objectName="badge")
        self.lbl_title = QLabel("", objectName="title")
        self.lbl_title.setWordWrap(True)
        btn_x = QToolButton(text="✕", toolTip="Dismiss")
        btn_x.setFixedSize(18, 18)
        btn_x.setStyleSheet("min-width:18px;max-width:18px;min-height:18px;max-height:18px;background:transparent;color:#71717a;font-size:8pt;")
        btn_x.clicked.connect(self._dismiss_clicked)
        hdr.addWidget(self.lbl_tag, 0, Qt.AlignVCenter)
        hdr.addWidget(self.lbl_title, 1, Qt.AlignVCenter)
        hdr.addWidget(btn_x, 0, Qt.AlignTop)
        lay.addLayout(hdr)

        self.lbl_body = QLabel("")
        self.lbl_body.setWordWrap(True)
        self.lbl_body.setMaximumWidth(250)
        lay.addWidget(self.lbl_body)

        self.btn_row = QWidget()
        br = QHBoxLayout(self.btn_row)
        br.setContentsMargins(0, 2, 0, 0)
        br.setSpacing(6)
        self.btn_ok = QPushButton("Approve", objectName="primary")
        self.btn_ok.setCursor(Qt.PointingHandCursor)
        self.btn_ok.clicked.connect(self._approve_clicked)
        self.btn_no = QPushButton("Later")
        self.btn_no.setCursor(Qt.PointingHandCursor)
        self.btn_no.clicked.connect(self._dismiss_clicked)
        br.addWidget(self.btn_ok)
        br.addWidget(self.btn_no)
        br.addStretch(1)
        self.btn_row.hide()
        lay.addWidget(self.btn_row)

        self._auto_hide = QTimer(self, singleShot=True, timeout=self.hide)

    def show_message(self, tag: str, title: str, body: str, *, auto_hide_ms: int = 4500,
                     action_id: str = "", approve_label: str = "Approve"):
        self._auto_hide.stop()
        self._action_id = action_id
        self.lbl_tag.setText(tag)
        self.lbl_tag.setVisible(bool(tag))
        self.lbl_title.setText(title)
        self.lbl_title.setVisible(bool(title))
        self.lbl_body.setText(body)
        self.lbl_body.setVisible(bool(body))
        self.btn_ok.setText(approve_label)
        self.btn_row.setVisible(bool(action_id))
        self.setFixedWidth(286 if (action_id or len(body) > 55) else 232)
        self.adjustSize()
        self.show()
        self.raise_()
        if auto_hide_ms > 0 and not action_id:
            self._auto_hide.start(auto_hide_ms)

    def _approve_clicked(self):
        aid = self._action_id
        self.hide()
        if aid:
            self._on_approve(aid)

    def _dismiss_clicked(self):
        aid = self._action_id
        self.hide()
        if aid:
            self._on_dismiss(aid)

    def paintEvent(self, _):
        _paint_obsidian_panel(self, radius=14.0, pad=8)


class _CompanionDrawer(QWidget):
    """Expandable minimalist obsidian studio panel for previewing states, trace & approvals."""

    def __init__(self, controller: "MascotWindow"):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setStyleSheet(GLASS_STYLE)
        self.ctrl = controller
        self.resize(366, 420)
        self.setMinimumSize(320, 340)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 16)
        root.setSpacing(10)

        # Header
        top = QHBoxLayout()
        top.setSpacing(6)
        title = QLabel(f"{APP_NAME}  ·  Mascot Draft", objectName="title")
        badge = QLabel("2D RIG", objectName="badge")
        btn_close = QToolButton(text="✕", toolTip="Close panel")
        btn_close.clicked.connect(self.hide)
        top.addWidget(title)
        top.addWidget(badge)
        top.addStretch(1)
        top.addWidget(btn_close)
        root.addLayout(top)

        # Segmented tabs
        tab_frame = QFrame(objectName="tabBar")
        tl = QHBoxLayout(tab_frame)
        tl.setContentsMargins(3, 3, 3, 3)
        tl.setSpacing(3)
        self.tabs: dict[str, QPushButton] = {}
        for key, label in (("states", "States & Look"), ("trace", "Agent Trace"), ("approvals", "Approvals")):
            b = QPushButton(label, objectName="tabBtn")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _c=False, k=key: self.select_tab(k))
            tl.addWidget(b, 1)
            self.tabs[key] = b
        root.addWidget(tab_frame)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_states_page())
        self.stack.addWidget(self._build_trace_page())
        self.stack.addWidget(self._build_approvals_page())
        root.addWidget(self.stack, 1)

        # Bottom grip bar
        foot = QHBoxLayout()
        foot.addWidget(QLabel("Tip: Drag mascot · Ctrl+Scroll to resize · Right-click menu", objectName="muted"), 1)
        foot.addWidget(QSizeGrip(self), 0, Qt.AlignBottom | Qt.AlignRight)
        root.addLayout(foot)

        self.select_tab("states")

    def _build_states_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 2, 0, 0)
        lay.setSpacing(9)

        btn_flow = QPushButton("▶  Run Simulated Agent Flow (Lecture → Moodle → Calendar)", objectName="primary")
        btn_flow.setCursor(Qt.PointingHandCursor)
        btn_flow.clicked.connect(self.ctrl.run_demo_flow)
        lay.addWidget(btn_flow)

        lay.addWidget(QLabel("MASCOT STATES", objectName="section"))
        grid = QGridLayout()
        grid.setSpacing(5)
        self.state_btns: dict[MascotState, QPushButton] = {}
        order = [
            MascotState.IDLE, MascotState.LISTENING, MascotState.THINKING, MascotState.WORKING,
            MascotState.NEEDS_APPROVAL, MascotState.HAPPY, MascotState.ERROR, MascotState.SLEEPING,
        ]
        for idx, st in enumerate(order):
            b = QPushButton(STATE_LABELS[st])
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _c=False, s=st: self.ctrl.preview_state(s))
            grid.addWidget(b, idx // 4, idx % 4)
            self.state_btns[st] = b
        lay.addLayout(grid)

        lay.addWidget(QLabel("ACTIVE TOOL BADGE (IN WORKING STATE)", objectName="section"))
        trow = QHBoxLayout()
        trow.setSpacing(4)
        self.tool_btns: dict[str, QPushButton] = {}
        for key in ("moodle", "calendar", "email", "notes", "snip"):
            _, label, _ = TOOL_BADGES[key]
            b = QPushButton(label)
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setStyleSheet("padding: 4px 6px; font-size: 8pt;")
            b.clicked.connect(lambda _c=False, k=key: self.ctrl.preview_tool(k))
            trow.addWidget(b)
            self.tool_btns[key] = b
        lay.addLayout(trow)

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
        sz_row.addWidget(QLabel("Size"))
        self.slider_size = QSlider(Qt.Horizontal)
        self.slider_size.setRange(64, 168)
        self.slider_size.setValue(self.ctrl.mascot_size)
        self.slider_size.valueChanged.connect(self.ctrl.set_mascot_size)
        self.lbl_size = QLabel(f"{self.ctrl.mascot_size} px", objectName="badge")
        sz_row.addWidget(self.slider_size, 1)
        sz_row.addWidget(self.lbl_size)
        lay.addLayout(sz_row)

        self.chk_cap = QCheckBox("Show scholar graduation cap")
        self.chk_cap.setChecked(self.ctrl.canvas.show_cap)
        self.chk_cap.toggled.connect(self.ctrl.set_show_cap)
        lay.addWidget(self.chk_cap)

        lay.addStretch(1)
        return page

    def _build_trace_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 2, 0, 0)
        lay.setSpacing(6)
        lay.addWidget(QLabel("LIVE TOOL-CALL TRACE (MOCK PREVIEW)", objectName="section"))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        self.trace_layout = QVBoxLayout(inner)
        self.trace_layout.setContentsMargins(0, 0, 2, 0)
        self.trace_layout.setSpacing(5)
        self.trace_layout.addStretch(1)
        scroll.setWidget(inner)
        lay.addWidget(scroll, 1)
        btn_clear = QPushButton("Clear trace")
        btn_clear.clicked.connect(self.clear_trace)
        lay.addWidget(btn_clear, 0, Qt.AlignRight)
        return page

    def _build_approvals_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 2, 0, 0)
        lay.setSpacing(7)
        lay.addWidget(QLabel("PENDING HUMAN-IN-THE-LOOP APPROVALS", objectName="section"))

        samples = [
            ("cal_block", "CALENDAR · REVERSIBLE", "Schedule Assignment 3 Study Blocks",
             "Wed 16:00-17:30 & Thu 14:00-15:30 linked to CS301 Ch. 4 slides."),
            ("email_ta", "GMAIL · CONFIRM REQUIRED", "Draft & Send Excuse Email to TA",
             "To: ta.cs301@uni.edu  |  Subject: Absence for tomorrow's 9am lab"),
            ("moodle_sub", "MOODLE · PRE-FLIGHT CHECK", "Upload Lab 3 Draft Submission",
             "File: CS301_Lab3_Final.pdf (1.4 MB) · All 4 rubric sections found."),
        ]
        self._approval_cards: dict[str, QFrame] = {}
        for aid, tag, title, desc in samples:
            card = QFrame(objectName="card")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(10, 8, 10, 8)
            cl.setSpacing(4)
            cl.addWidget(QLabel(tag, objectName="badge"), 0, Qt.AlignLeft)
            cl.addWidget(QLabel(title, objectName="title"))
            dl = QLabel(desc, objectName="muted")
            dl.setWordWrap(True)
            cl.addWidget(dl)
            brow = QHBoxLayout()
            ok = QPushButton("Approve", objectName="primary")
            ok.setCursor(Qt.PointingHandCursor)
            ok.clicked.connect(lambda _c=False, i=aid: self.ctrl.approve_action(i))
            no = QPushButton("Reject")
            no.setCursor(Qt.PointingHandCursor)
            no.clicked.connect(lambda _c=False, i=aid: self.ctrl.dismiss_action(i))
            brow.addWidget(ok)
            brow.addWidget(no)
            brow.addStretch(1)
            cl.addLayout(brow)
            lay.addWidget(card)
            self._approval_cards[aid] = card
        lay.addStretch(1)
        return page

    def add_trace(self, step_tag: str, text: str):
        card = QFrame(objectName="card")
        row = QHBoxLayout(card)
        row.setContentsMargins(8, 6, 8, 6)
        row.setSpacing(7)
        t_lbl = QLabel(step_tag, objectName="badge")
        m_lbl = QLabel(text)
        m_lbl.setWordWrap(True)
        row.addWidget(t_lbl, 0, Qt.AlignTop)
        row.addWidget(m_lbl, 1)
        self.trace_layout.insertWidget(self.trace_layout.count() - 1, card)

    def clear_trace(self):
        while self.trace_layout.count() > 1:
            it = self.trace_layout.takeAt(0)
            if it.widget():
                it.widget().deleteLater()

    def select_tab(self, key: str):
        idx = {"states": 0, "trace": 1, "approvals": 2}.get(key, 0)
        self.stack.setCurrentIndex(idx)
        for k, b in self.tabs.items():
            b.blockSignals(True)
            b.setChecked(k == key)
            b.blockSignals(False)

    def sync_controls(self):
        for st, b in self.state_btns.items():
            b.blockSignals(True)
            b.setChecked(st == self.ctrl.canvas.state)
            b.blockSignals(False)
        for tk, b in self.tool_btns.items():
            b.blockSignals(True)
            b.setChecked(tk == self.ctrl.canvas.active_tool and self.ctrl.canvas.state == MascotState.WORKING)
            b.blockSignals(False)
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

    def __init__(self, initial_size: int = 112):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Window)
        self.setWindowTitle(APP_NAME)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setMouseTracking(True)
        self.setStyleSheet(GLASS_STYLE)

        self.mascot_size = int(initial_size)
        self._drag_offset: Optional[QPoint] = None
        self._press_global: Optional[QPoint] = None
        self._last_drag_x: int = 0
        self._drag_moved: bool = False
        self._hovered_mascot: bool = False
        self._hovered_dock: bool = False
        self._demo_timers: list[QTimer] = []

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.canvas = MascotCanvas(self)
        lay.addWidget(self.canvas)
        self.setFixedSize(self.mascot_size, self.mascot_size)

        # Companion floating windows
        self.dock = _HoverDock(
            on_enter=self._on_dock_enter,
            on_leave=self._on_dock_leave,
            actions={
                "listen": self.toggle_listening,
                "demo": self.run_demo_flow,
                "snip": lambda: self.preview_tool("snip", bubble="Snip selected exercise → searching Moodle slides…"),
                "drawer": self.toggle_drawer,
                "sleep": self.toggle_sleep,
            },
        )
        self.bubble = _SpeechBubble(on_approve=self.approve_action, on_dismiss=self.dismiss_action)
        self.drawer = _CompanionDrawer(self)

        # 50 FPS animation loop (very low CPU for simple QPainter vector primitives)
        self._last_tick = time.perf_counter()
        self._anim_timer = QTimer(self, interval=20, timeout=self._tick)
        self._anim_timer.start()

        self._hide_dock_timer = QTimer(self, singleShot=True, interval=320, timeout=self._maybe_hide_dock)

        self._place_bottom_right()
        self._setup_tray()
        self.drawer.sync_controls()
        self.drawer.add_trace("READY", f"{APP_NAME} mascot initialized (local demo mode).")
        self.setWindowIcon(make_tray_icon())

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
        self.tray.setToolTip(f"{APP_NAME} (Mascot Draft)")
        m = QMenu()
        m.addAction("Open UniMate Studio", self.toggle_drawer)
        m.addAction("Run Demo Flow", self.run_demo_flow)
        m.addAction("Reset Corner Position", self._reset_position)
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
        self.canvas.step(dt)

    # -- companion window anchoring (always stays inside screen bounds!) -----
    def _reposition_companions(self):
        geo = self._screen_geo()
        mg = self.frameGeometry()

        # Hover dock: prefer below mascot; flip above if close to taskbar
        if self.dock.isVisible():
            dw, dh = self.dock.width(), self.dock.height()
            dx = max(geo.left() + 6, min(geo.right() - dw - 6, mg.center().x() - dw // 2))
            dy_below = mg.bottom() - 6
            dy_above = mg.top() - dh + 6
            dy = dy_below if (dy_below + dh <= geo.bottom() - 4) else max(geo.top() + 4, dy_above)
            self.dock.move(dx, dy)

        # Speech bubble: open toward whichever side has more space
        if self.bubble.isVisible():
            bw, bh = self.bubble.width(), self.bubble.height()
            on_right_half = mg.center().x() > geo.center().x()
            bx = (mg.left() - bw + 6) if on_right_half else (mg.right() - 6)
            bx = max(geo.left() + 6, min(geo.right() - bw - 6, bx))
            by = max(geo.top() + 8, min(geo.bottom() - bh - 8, mg.center().y() - bh // 2 - 8))
            self.bubble.move(bx, by)

        # Studio drawer: open beside mascot without covering it
        if self.drawer.isVisible():
            pw, ph = self.drawer.width(), self.drawer.height()
            on_right_half = mg.center().x() > geo.center().x()
            px = (mg.left() - pw - 6) if on_right_half else (mg.right() + 6)
            px = max(geo.left() + 8, min(geo.right() - pw - 8, px))
            py = max(geo.top() + 8, min(geo.bottom() - ph - 8, mg.bottom() - ph))
            self.drawer.move(px, py)

    # -- public state & demo actions -----------------------------------------
    def _cancel_demo_timers(self):
        for t in self._demo_timers:
            t.stop()
        self._demo_timers.clear()

    def preview_state(self, st: MascotState):
        self._cancel_demo_timers()
        self.canvas.set_state(st)
        self.drawer.sync_controls()
        self._sync_dock_flags()
        if st == MascotState.LISTENING:
            self.show_bubble("LIVE · LOCAL", "Listening to lecture…",
                             "\"Remember, Assignment 3 on Chapter 4 regression is moved to Friday.\"",
                             auto_hide_ms=5500)
        elif st == MascotState.THINKING:
            self.show_bubble("PLANNER", "Reasoning…", "Extracting deadline & matching course CS301.", auto_hide_ms=4000)
        elif st == MascotState.WORKING:
            _, lbl, _ = TOOL_BADGES.get(self.canvas.active_tool, ("M", "Moodle", "#f59e0b"))
            self.show_bubble("TOOL", f"Using {lbl}…", f"Running autonomous {lbl} lookup.", auto_hide_ms=4000)
        elif st == MascotState.NEEDS_APPROVAL:
            self.show_bubble("APPROVAL", "Assignment 3 moved to Friday",
                             "Add 2 free study blocks (Wed 16:00, Thu 14:00) & link Ch. 4 slides?",
                             action_id="cal_block", approve_label="Add to Calendar")
        elif st == MascotState.HAPPY:
            self.show_bubble("DONE", "All set!", "2 study blocks added to Google Calendar.", auto_hide_ms=3200)
        elif st == MascotState.ERROR:
            self.show_bubble("ALERT", "Moodle session expired", "Click to reconnect or switch to cached snapshot.", auto_hide_ms=4200)
        elif st == MascotState.SLEEPING:
            self.bubble.hide()
        else:
            self.bubble.hide()

    def preview_tool(self, tool_key: str, bubble: Optional[str] = None):
        self._cancel_demo_timers()
        self.canvas.set_state(MascotState.WORKING, tool=tool_key)
        self.drawer.sync_controls()
        self._sync_dock_flags()
        _, lbl, _ = TOOL_BADGES.get(tool_key, ("M", "Moodle", "#f59e0b"))
        self.show_bubble("TOOL", f"{lbl}", bubble or f"Querying {lbl} API…", auto_hide_ms=4000)
        self.drawer.add_trace(lbl.upper(), bubble or f"Invoked {lbl} tool.")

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

    def toggle_listening(self):
        if self.canvas.state == MascotState.LISTENING:
            self.preview_state(MascotState.IDLE)
        else:
            self.preview_state(MascotState.LISTENING)

    def toggle_sleep(self):
        if self.canvas.state == MascotState.SLEEPING:
            self.preview_state(MascotState.IDLE)
            self.canvas.trigger_bounce(0.14)
        else:
            self.preview_state(MascotState.SLEEPING)

    def toggle_drawer(self):
        if self.drawer.isVisible():
            self.drawer.hide()
        else:
            self.drawer.sync_controls()
            self.drawer.show()
            self.drawer.raise_()
            self._reposition_companions()
        self._sync_dock_flags()

    def show_bubble(self, tag: str, title: str, body: str, **kwargs):
        self.bubble.show_message(tag, title, body, **kwargs)
        self._reposition_companions()

    def approve_action(self, action_id: str):
        labels = {
            "cal_block": "Added 2 CS301 study blocks to Calendar.",
            "email_ta": "Sent absence email to ta.cs301@uni.edu.",
            "moodle_sub": "Uploaded CS301_Lab3_Final.pdf as Moodle draft.",
        }
        msg = labels.get(action_id, "Action approved and executed.")
        self.drawer.add_trace("APPROVED", msg)
        self.canvas.set_state(MascotState.HAPPY)
        self.drawer.sync_controls()
        self.show_bubble("DONE", "Approved!", msg, auto_hide_ms=3400)
        t = QTimer(self, singleShot=True, timeout=lambda: self._return_idle_if(MascotState.HAPPY))
        t.start(3000)
        self._demo_timers.append(t)

    def dismiss_action(self, action_id: str):
        self.drawer.add_trace("DISMISSED", f"User deferred '{action_id}'.")
        self.canvas.set_state(MascotState.IDLE)
        self.drawer.sync_controls()

    def _return_idle_if(self, expected: MascotState):
        if self.canvas.state == expected:
            self.canvas.set_state(MascotState.IDLE, bounce=False)
            self.drawer.sync_controls()
            self._sync_dock_flags()

    def run_demo_flow(self):
        """Play a choreographed 10-second preview of the Lecture → Moodle → Calendar loop."""
        self._cancel_demo_timers()
        self.drawer.clear_trace()
        steps = [
            (0, lambda: (
                self.canvas.set_state(MascotState.LISTENING),
                self.drawer.add_trace("1 · ASR", "Local lecture capture: \"Assignment 3 moved to Friday; review Ch. 4 slide 12.\""),
                self.show_bubble("LECTURE · LOCAL", "Listening…",
                                 "\"Assignment 3 is moved to Friday, review Ch. 4 slide 12.\"", auto_hide_ms=2600),
            )),
            (2500, lambda: (
                self.canvas.set_state(MascotState.THINKING),
                self.drawer.add_trace("2 · PLAN", "Detected deadline change → planning Moodle + Calendar lookup."),
                self.show_bubble("PLANNER", "Deadline detected", "Cross-checking Moodle & Calendar…", auto_hide_ms=2100),
            )),
            (4400, lambda: (
                self.canvas.set_state(MascotState.WORKING, tool="moodle"),
                self.drawer.add_trace("3 · MOODLE", "Matched CS301 Assignment 3 · downloaded Chapter_4_Slides.pdf."),
                self.show_bubble("MOODLE", "Found CS301 Assignment 3", "Indexed Chapter 4 slides (Slide 12 linked).", auto_hide_ms=2200),
            )),
            (6500, lambda: (
                self.canvas.set_state(MascotState.WORKING, tool="calendar"),
                self.drawer.add_trace("4 · CALENDAR", "Found 2 open slots: Wed 16:00-17:30 & Thu 14:00-15:30."),
                self.show_bubble("CALENDAR", "Checking free slots…", "Found Wed 16:00 & Thu 14:00 open.", auto_hide_ms=2000),
            )),
            (8400, lambda: (
                self.canvas.set_state(MascotState.NEEDS_APPROVAL),
                self.drawer.add_trace("5 · GATE", "Waiting for 1-click user approval before writing Calendar."),
                self.show_bubble("APPROVAL", "Assignment 3 moved to Friday",
                                 "Schedule Wed 16:00 & Thu 14:00 study blocks with Ch. 4 slides attached?",
                                 action_id="cal_block", approve_label="Approve & Add"),
            )),
        ]
        for delay_ms, fn in steps:
            def _run(f=fn):
                f()
                self.drawer.sync_controls()
                self._sync_dock_flags()
            t = QTimer(self, singleShot=True, timeout=_run)
            t.start(delay_ms)
            self._demo_timers.append(t)

    # -- hover dock coordination ---------------------------------------------
    def _sync_dock_flags(self):
        self.dock.set_active_flags(
            listening=(self.canvas.state == MascotState.LISTENING),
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

    # -- Qt mouse, wheel & context menu events -------------------------------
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
                # Soft magnetic snap if dropped close to left/right screen edge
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

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.canvas.set_state(MascotState.HAPPY)
            self.drawer.sync_controls()
            t = QTimer(self, singleShot=True, timeout=lambda: self._return_idle_if(MascotState.HAPPY))
            t.start(1600)
            self._demo_timers.append(t)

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
        menu.addAction("Open UniMate Studio", self.toggle_drawer)
        menu.addAction("▶  Run Agent Demo Flow", self.run_demo_flow)
        menu.addSeparator()

        st_menu = menu.addMenu("State")
        for st in MascotState:
            act = st_menu.addAction(STATE_LABELS[st])
            act.setCheckable(True)
            act.setChecked(self.canvas.state == st)
            act.triggered.connect(lambda _c=False, s=st: self.preview_state(s))

        th_menu = menu.addMenu("Theme")
        grp = QActionGroup(self)
        for key, th in THEMES.items():
            act = th_menu.addAction(th.label)
            act.setCheckable(True)
            act.setChecked(self.canvas.theme.key == key)
            act.triggered.connect(lambda _c=False, k=key: self.set_theme(k))
            grp.addAction(act)

        sz_menu = menu.addMenu("Size")
        for label, px in (("Mini (72 px)", 72), ("Small (92 px)", 92), ("Default (112 px)", 112), ("Stage Demo (148 px)", 148)):
            act = sz_menu.addAction(label)
            act.setCheckable(True)
            act.setChecked(abs(self.mascot_size - px) <= 6)
            act.triggered.connect(lambda _c=False, v=px: self.set_mascot_size(v))

        act_cap = menu.addAction("Scholar graduation cap")
        act_cap.setCheckable(True)
        act_cap.setChecked(self.canvas.show_cap)
        act_cap.toggled.connect(self.set_show_cap)

        menu.addSeparator()
        menu.addAction("Wake up" if self.canvas.state == MascotState.SLEEPING else "Sleep mode", self.toggle_sleep)
        menu.addAction("Reset corner position", self._reset_position)
        menu.addSeparator()
        menu.addAction("Quit", self.quit_app)
        menu.exec(e.globalPos())

    def quit_app(self):
        self._cancel_demo_timers()
        self._anim_timer.stop()
        self.dock.close()
        self.bubble.close()
        self.drawer.close()
        if self.tray:
            self.tray.hide()
        QApplication.instance().quit()
