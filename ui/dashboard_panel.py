"""The Dashboard ("Today") tab (SPEC-04 HP-4): cached daily briefing, urgency-grouped deadlines with
Start Work / Schedule Block, study-block nudges, today, Moodle updates, next 7 days, course pulse,
the weekly timetable and planning/alert preferences.

Reads local data directly (fast SQLite) and sends slow work (Moodle check, image import, planning)
to the runtime's background helpers. Styled by the drawer's GLASS_STYLE object names.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Callable, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core import planner
from core.briefing import PREF_RECENT, URGENCY, _kind, daily_briefing, unplanned_soon, urgency_buckets
from core.timetable import DAYS, Timetable, make_slot
from core.watcher import PREF_ACTIONS

if TYPE_CHECKING:
    from core.runtime import AgentRuntime

KIND_BADGE = {"class": ("CLASS", "badge"), "change": ("CHANGE", "badgeWarn"), "study": ("STUDY", "badgeRev"),
              "event": ("EVENT", "badge"), "due": ("DUE", "badgeErr")}


def _clear(layout: QLayout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        w = item.widget()
        if w is not None:
            w.deleteLater()
        elif item.layout() is not None:
            _clear(item.layout())


def _btn(text: str, slot: Callable[[], Any], *, primary: bool = False, tip: str = "") -> QPushButton:
    b = QPushButton(text, objectName="primary" if primary else "smallBtn")
    b.setCursor(Qt.PointingHandCursor)
    if tip:
        b.setToolTip(tip)
    b.clicked.connect(lambda _c=False: slot())
    return b


def _label(text: str, name: str = "", *, wrap: bool = True) -> QLabel:
    lb = QLabel(text, objectName=name) if name else QLabel(text)
    lb.setWordWrap(wrap)
    return lb


class DashboardPage(QWidget):
    def __init__(self, get_runtime: Callable[[], Optional["AgentRuntime"]], *,
                 on_start_work: Optional[Callable[[dict[str, Any]], None]] = None,
                 on_open_settings: Optional[Callable[[], None]] = None):
        super().__init__()
        self._rt = get_runtime
        self._on_start_work = on_start_work
        self._on_open_settings = on_open_settings
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 2, 0, 0)
        outer.setSpacing(6)

        # Header: date + actions
        hdr = QHBoxLayout()
        hdr.setSpacing(4)
        self.lbl_date = QLabel("", objectName="title")
        hdr.addWidget(self.lbl_date, 1)
        hdr.addWidget(_btn("Check Moodle", self._check_moodle, tip="Look for new announcements, deadlines and files now (read-only)"))
        hdr.addWidget(_btn("Plan study", self._plan_now, tip="Suggest study blocks for upcoming deadlines"))
        for i in range(hdr.count()):
            w = hdr.itemAt(i).widget()
            if isinstance(w, QPushButton):
                w.setMinimumWidth(0)
        outer.addLayout(hdr)
        self.lbl_status = _label("", "muted")
        self.lbl_status.hide()
        outer.addWidget(self.lbl_status)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        inner.setMinimumWidth(0)
        self.body = QVBoxLayout(inner)
        self.body.setContentsMargins(0, 0, 4, 4)
        self.body.setSpacing(6)
        scroll.setWidget(inner)
        outer.addWidget(scroll, 1)

        # Dynamic part (rebuilt on refresh) + static editors below it
        self.dyn = QVBoxLayout()
        self.dyn.setSpacing(6)
        self.body.addLayout(self.dyn)
        self._build_timetable_editor()
        self._build_prefs_editor()
        self.body.addStretch(1)

    # -- helpers -----------------------------------------------------------------
    @property
    def memory(self):
        rt = self._rt()
        return rt.memory if rt is not None else None

    def set_status(self, text: str) -> None:
        self.lbl_status.setText(text)
        self.lbl_status.setVisible(bool(text))

    def _section(self, title: str, layout: Optional[QVBoxLayout] = None) -> None:
        (layout or self.dyn).addWidget(QLabel(title, objectName="section"))

    def _row(self, left: str, text: str, *, badge: tuple[str, str] = ("", ""), sub: str = "",
             buttons: tuple[QPushButton, ...] = (), dim: bool = False, layout: Optional[QVBoxLayout] = None,
             buttons_below: bool = False) -> None:
        card = QFrame(objectName="card")
        hl = QHBoxLayout(card)
        hl.setContentsMargins(9, 6, 7, 6)
        hl.setSpacing(7)
        if left:
            lt = QLabel(left, objectName="muted")
            lt.setFixedWidth(66)
            lt.setAlignment(Qt.AlignTop | Qt.AlignLeft)
            hl.addWidget(lt, 0, Qt.AlignTop)
        col = QVBoxLayout()
        col.setSpacing(1)
        top = QHBoxLayout()
        top.setSpacing(5)
        if badge[0]:
            top.addWidget(QLabel(badge[0], objectName=badge[1]), 0, Qt.AlignTop)
        main = _label(text)
        main.setMinimumWidth(0)
        if dim:
            main.setStyleSheet("color:#71717a;")
        top.addWidget(main, 1)
        col.addLayout(top)
        if sub:
            sl = _label(sub, "muted")
            sl.setMinimumWidth(0)
            col.addWidget(sl)
        hl.addLayout(col, 1)
        if buttons_below and buttons:
            br = QHBoxLayout()
            br.setSpacing(4)
            for b in buttons:
                br.addWidget(b)
            br.addStretch(1)
            col.addSpacing(3)
            col.addLayout(br)
        else:
            for b in buttons:
                hl.addWidget(b, 0, Qt.AlignVCenter)
        (layout or self.dyn).addWidget(card)

    # -- refresh -----------------------------------------------------------------
    def refresh(self, *, rebuild_brief: bool = False) -> None:
        mem = self.memory
        _clear(self.dyn)
        now = datetime.now()
        self.lbl_date.setText(now.strftime("%A, %d %b"))
        if mem is None:
            self.dyn.addWidget(_label("Not available in this mode.", "muted"))
            return
        if not mem.list_courses() and not mem.list_deadlines() and not Timetable(mem).slots():
            self._fill_empty()
        else:
            self._fill_brief(mem, now, rebuild_brief)
            self._fill_pending_plan(mem)
            self._fill_nudge(mem, now)
            self._fill_deadlines(mem, now)
            self._fill_today(mem, now)
            self._fill_updates(mem, now)
            self._fill_week(mem, now)
            self._fill_pulse(mem, now)
        self._fill_timetable(mem)
        self._load_prefs(mem)

    def _fill_empty(self) -> None:
        card = QFrame(objectName="card")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(12, 14, 12, 14)
        cl.setSpacing(8)
        msg = _label("No synced courses yet.\nConnect Moodle in Settings to sync courses & deadlines,\nor add your classes to the timetable below.")
        msg.setAlignment(Qt.AlignCenter)
        cl.addWidget(msg)
        if self._on_open_settings is not None:
            row = QHBoxLayout()
            row.addStretch(1)
            row.addWidget(_btn("Open Settings", self._on_open_settings, primary=True))
            row.addStretch(1)
            cl.addLayout(row)
        self.dyn.addWidget(card)

    def _fill_brief(self, mem, now: datetime, rebuild: bool) -> None:
        brief = daily_briefing(mem, now=now, refresh=rebuild)
        self._section("DAILY BRIEFING")
        card = QFrame(objectName="card")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(10, 8, 10, 8)
        cl.setSpacing(3)
        cl.addWidget(_label(brief.get("summary_md", "")))
        cl.addWidget(_label(f"Updated {brief.get('generated_at', '')[-5:]}", "muted"))
        self.dyn.addWidget(card)

    def _fill_nudge(self, mem, now: datetime) -> None:
        for d in unplanned_soon(mem, now=now)[:3]:
            days = max(0.0, (d["_due"] - now).total_seconds() / 86400)
            self._row("", f"No study time planned for {d['course_code'].split(' ')[0]} {d['title']}",
                      badge=("NUDGE", "badgeWarn"), sub=f"Due in {days:.0f} day(s), {d['due_at'][5:]}",
                      buttons=(_btn("Schedule Block", lambda d=d: self._schedule(d)),), buttons_below=True)

    def _fill_deadlines(self, mem, now: datetime) -> None:
        buckets = urgency_buckets(mem, now=now)
        self._section("DEADLINES")
        if not any(buckets.values()):
            self._row("", "Nothing due in the next 14 days.", dim=True)
            return
        for key, title, _lim in URGENCY:
            rows = buckets[key]
            if not rows:
                continue
            tone = {"<24h": "badgeErr", "<72h": "badgeWarn"}.get(key, "badge")
            self.dyn.addWidget(_label(f"{title} ({len(rows)})", "muted"))
            for d in rows[:8]:
                hrs = d["hours_left"]
                left = f"{hrs:.0f}h left" if hrs < 48 else f"{hrs / 24:.0f} days"
                status = (d.get("submission_status") or "").replace("_", " ")
                sub = d["_due"].strftime("%a %d %b %H:%M") + (f" · {status}" if status else "")
                self._row(left, f"{d['course_code'].split(' ')[0]}  {d['title']}", badge=("DUE", tone), sub=sub,
                          buttons=(_btn("Start Work", lambda d=d: self._start_work(d), tip="Open it in Chat and Assignments"),
                                   _btn("Schedule Block", lambda d=d: self._schedule(d), tip="Suggest study time before it is due")),
                          buttons_below=True)

    def _fill_pulse(self, mem, now: datetime) -> None:
        horizon = (now + timedelta(days=14)).strftime("%Y-%m-%d %H:%M")
        nows = now.strftime("%Y-%m-%d %H:%M")
        rows = []
        for c in mem.list_courses(active_only=True):
            due = [d for d in mem.list_deadlines(c["code"]) if nows <= d["due_at"][:16] <= horizon]
            nxt = f"next: {due[0]['title']} ({due[0]['due_at'][5:10]})" if due else "nothing due in 14 days"
            rows.append((c["code"].split(" ")[0], f"{len(due)} due · {nxt}"))
        if not rows:
            return
        self._section("COURSE PULSE")
        for code, text in rows:
            self._row(code, text)

    def _start_work(self, d: dict[str, Any]) -> None:
        if self._on_start_work is not None:
            self._on_start_work({k: v for k, v in d.items() if not k.startswith("_")})

    def _schedule(self, d: dict[str, Any]) -> None:
        mem = self.memory
        if mem is None:
            return
        props = planner.propose(mem, deadline_ids={d["id"]}, include_declined=True)
        if props:
            planner.new_pending(mem, props)
            self.set_status(f"Suggested {len(props)} study block(s) for {d['title']}. Review them under Study plan.")
        else:
            self.set_status(f"No new block for {d['title']}: already planned, or no free time before it is due.")
        self.refresh()

    @staticmethod
    def _is_study(ev: dict[str, Any]) -> bool:
        return (ev.get("source") or "").lower() == "unimate" or bool(planner.PLAN_TAG.search(ev.get("notes") or ""))

    @staticmethod
    def _due_times(mem) -> set[str]:
        return {d["due_at"][:16] for d in mem.list_deadlines()}

    def _is_due_copy(self, ev: dict[str, Any], due_times: set[str]) -> bool:
        """Moodle's own calendar repeats each deadline as an "... is due" event; the deadline row already shows it."""
        return (ev.get("source") or "").lower() == "calendar" and ev["start_at"][:16] in due_times

    def _fill_pending_plan(self, mem) -> None:
        pending = dict(mem.get_pref(planner.PREF_PENDING, {}) or {})
        now = datetime.now()
        blocks = [e for e in mem.calendar_events_between(now.strftime("%Y-%m-%d %H:%M"), (now + timedelta(days=60)).strftime("%Y-%m-%d 23:59"))
                  if self._is_study(e)]
        if not pending and not blocks:
            return
        self._section("STUDY PLAN")
        if blocks:
            hrs = sum((datetime.strptime(e["end_at"][:16], "%Y-%m-%d %H:%M") - datetime.strptime(e["start_at"][:16], "%Y-%m-%d %H:%M")).total_seconds()
                      for e in blocks if e.get("end_at")) / 3600
            self._row("", f"{len(blocks)} study block(s), {hrs:.0f}h, in your calendar",
                      sub="Kept out of the lists below.", buttons=(_btn("Remove all", self._clear_plan, tip="Delete every upcoming study block UniMate added"),))
        if not pending:
            return
        pid, props = list(pending.items())[-1]
        box = QFrame(objectName="approvalBar")
        bl = QVBoxLayout(box)
        bl.setContentsMargins(10, 8, 10, 8)
        bl.setSpacing(3)
        for p in props[:8]:
            bl.addWidget(_label(f"{p['start_at'][5:]}-{p['end_at'][-5:]}  {p['course_code']} {p['deadline_title']}"))
        if len(props) > 8:
            bl.addWidget(_label(f"+{len(props) - 8} more", "muted"))
        bl.addWidget(_label(props[0]["reason"] if len(props) == 1 else "Spread over free time before each deadline.", "muted"))
        br = QHBoxLayout()
        br.addWidget(_btn("Add plan", lambda: self._plan_decide(pid, True), primary=True))
        br.addWidget(_btn("Skip", lambda: self._plan_decide(pid, False)))
        br.addStretch(1)
        bl.addLayout(br)
        self.dyn.addWidget(box)

    def _fill_today(self, mem, now: datetime) -> None:
        self._section("TODAY")
        day = now.strftime("%Y-%m-%d")
        due_times = self._due_times(mem)
        rows = []
        for e in mem.calendar_events_between(f"{day} 00:00", f"{day} 23:59"):
            if self._is_study(e) or self._is_due_copy(e, due_times):
                continue
            kind = _kind(e)
            done = (e["end_at"] or e["start_at"]) < now.strftime("%Y-%m-%d %H:%M")
            t = f"{e['start_at'][-5:]}-{(e['end_at'] or '')[-5:]}".rstrip("-")
            rows.append((e["start_at"][-5:], t, e["title"], KIND_BADGE.get(kind, ("", "")), e.get("location", ""), done))
        for d in mem.list_deadlines():
            if d["due_at"][:10] == day:
                rows.append((d["due_at"][11:16], d["due_at"][11:16], f"{d['course_code'].split(' ')[0]}  {d['title']}",
                             KIND_BADGE["due"], "Deadline", d["due_at"][:16] < now.strftime("%Y-%m-%d %H:%M")))
        if not rows:
            self._row("", "No classes or deadlines today.", dim=True)
        for _k, t, title, badge, sub, done in sorted(rows, key=lambda r: r[0]):
            self._row(t, title, badge=badge, sub=sub, dim=done)

    def _fill_updates(self, mem, now: datetime) -> None:
        since = (now - timedelta(days=7)).strftime("%Y-%m-%d %H:%M")
        items = [r for r in (mem.get_pref(PREF_RECENT, []) or []) if r.get("ts", "") >= since and r.get("tag") not in ("TODAY", "WEEK", "PLAN")]
        self._section("UPDATES FROM MOODLE")
        if not items:
            self._row("", "No new announcements, deadlines or files in the last 7 days.", dim=True)
            return
        undoable = dict(mem.get_pref(PREF_ACTIONS, {}) or {})
        for r in reversed(items[-8:]):
            btns: tuple[QPushButton, ...] = ()
            aid = r.get("action_id", "")
            if r.get("kind") == "undo" and aid in undoable:
                btns = (_btn("Undo", lambda a=aid: self._undo(a), tip="Remove what UniMate added"),)
            tone = "badgeWarn" if r.get("tag") in ("CHECK", "CANCELLED", "CHANGED", "MOVED") else "badge"
            self._row(r["ts"][5:].replace(" ", "\n"), r["title"], badge=(r.get("tag", "")[:12], tone),
                      sub=r.get("body", "")[:220], buttons=btns)

    def _fill_week(self, mem, now: datetime) -> None:
        start = (now + timedelta(days=1)).date()
        end = start + timedelta(days=6)
        events = mem.calendar_events_between(f"{start.isoformat()} 00:00", f"{end.isoformat()} 23:59")
        by_day: dict[str, list[str]] = {}
        due_times = self._due_times(mem)
        for e in events:
            if self._is_study(e) or self._is_due_copy(e, due_times):
                continue
            src = (e.get("source") or "").lower()
            mark = {"timetable": "", "announcement": "! "}.get(src, "")
            by_day.setdefault(e["start_at"][:10], []).append(f"{mark}{e['start_at'][-5:]} {e['title']}")
        for d in mem.list_deadlines():
            if start.isoformat() <= d["due_at"][:10] <= end.isoformat():
                by_day.setdefault(d["due_at"][:10], []).append(f"⏰ {d['due_at'][11:16]} {d['course_code'].split(' ')[0]} {d['title']}")
        self._section("NEXT 7 DAYS")
        for k in by_day:
            by_day[k] = list(dict.fromkeys(by_day[k]))  # same item synced twice -> show once
        for i in range(7):
            day = start + timedelta(days=i)
            lines = sorted(by_day.get(day.isoformat(), []), key=lambda s: s.lstrip("!✎⏰ ")[:5])
            self._row(day.strftime("%a %d"), "\n".join(lines) if lines else "Free", dim=not lines)

    def _clear_plan(self) -> None:
        if self.memory is None:
            return
        n = planner.clear_future_blocks(self.memory)
        self.memory.set_pref(planner.PREF_PENDING, {})
        self.set_status(f"Removed {n} study block(s). Classes and deadlines are unchanged.")
        self.refresh()

    # -- timetable editor ------------------------------------------------------------
    def _build_timetable_editor(self) -> None:
        self._section("WEEKLY TIMETABLE", self.body)
        self.tt_list = QVBoxLayout()
        self.tt_list.setSpacing(4)
        self.body.addLayout(self.tt_list)
        card = QFrame(objectName="card")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(9, 8, 9, 8)
        cl.setSpacing(5)
        r1 = QHBoxLayout()
        r1.setSpacing(4)
        self.tt_code = QLineEdit(placeholderText="Course e.g. SWE402")
        self.tt_day = QComboBox()
        self.tt_day.addItems(DAYS)
        r1.addWidget(self.tt_code, 1)
        r1.addWidget(self.tt_day)
        r2 = QHBoxLayout()
        r2.setSpacing(4)
        self.tt_start = QLineEdit(placeholderText="08:00")
        self.tt_end = QLineEdit(placeholderText="10:00")
        self.tt_loc = QLineEdit(placeholderText="Room")
        for w, stretch in ((self.tt_start, 1), (self.tt_end, 1), (self.tt_loc, 2)):
            w.setMinimumWidth(40)
            r2.addWidget(w, stretch)
        self.tt_code.setMinimumWidth(60)
        r3 = QHBoxLayout()
        r3.addWidget(_btn("Add class", self._tt_add, primary=True))
        r3.addWidget(_btn("Import file / photo", self._tt_import, tip="A calendar file, or a picture of your school timetable (read by Gemini)"))
        r3.addStretch(1)
        cl.addLayout(r1)
        cl.addLayout(r2)
        cl.addLayout(r3)
        self.body.addWidget(card)

    def _fill_timetable(self, mem) -> None:
        _clear(self.tt_list)
        slots = Timetable(mem).slots()
        if not slots:
            self.tt_list.addWidget(_label("No classes yet. Add them below, or import a file. Classes block study planning and trigger the \"start notes?\" prompt.", "muted"))
        for s in slots:
            loc = f" · {s['location']}" if s.get("location") else ""
            self._row(f"{DAYS[s['weekday']]} {s['start']}", f"{s['course_code']}  until {s['end']}{loc}",
                      buttons=(_btn("✕", lambda i=s["id"]: self._tt_remove(i), tip="Remove"),), layout=self.tt_list)

    def _tt_add(self) -> None:
        mem = self.memory
        if mem is None:
            return
        try:
            slot = make_slot(self.tt_code.text(), self.tt_day.currentIndex(), self.tt_start.text(), self.tt_end.text(), self.tt_loc.text())
        except ValueError as exc:
            self.set_status(f"Not added: {exc}.")
            return
        Timetable(mem).add([slot])
        self.tt_code.clear()
        self.tt_loc.clear()
        self.set_status(f"Added {slot['course_code']} every {DAYS[slot['weekday']]} {slot['start']}-{slot['end']}.")
        self.refresh()

    def _tt_remove(self, slot_id: str) -> None:
        if self.memory is not None:
            Timetable(self.memory).remove(slot_id)
            self.refresh()

    def _tt_import(self) -> None:
        rt = self._rt()
        if rt is None:
            return
        from ui.companion_window import pause_topmost_windows

        with pause_topmost_windows():
            path, _ = QFileDialog.getOpenFileName(None, "Import timetable", "", "Timetable (*.ics *.png *.jpg *.jpeg *.webp)")
        if path:
            self.set_status("Reading timetable...")
            rt.import_timetable_async(path)

    # -- preferences editor -------------------------------------------------------------
    def _build_prefs_editor(self) -> None:
        self._section("PLANNING & ALERTS", self.body)
        card = QFrame(objectName="card")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(9, 8, 9, 8)
        cl.setSpacing(5)

        def row(label: str, *widgets: QWidget) -> None:
            h = QHBoxLayout()
            h.setSpacing(4)
            lb = QLabel(label, objectName="muted")
            lb.setFixedWidth(92)
            h.addWidget(lb)
            for w in widgets:
                w.setMinimumWidth(40)
                h.addWidget(w, 1)
            cl.addLayout(h)

        cl.addWidget(_label("Study hours and block length are in Settings > Student profile.", "muted"))
        self.p_max = QSpinBox()
        self.p_max.setRange(1, 8)
        self.p_max.setSuffix(" h / day")
        self.p_weekend = QCheckBox("Weekends")
        row("Study load", self.p_max, self.p_weekend)
        self.p_quiet_start, self.p_quiet_end = QLineEdit(), QLineEdit()
        row("Quiet hours", self.p_quiet_start, self.p_quiet_end)
        self.p_brief = QLineEdit()
        row("Morning brief at", self.p_brief)
        self.p_muted = QLineEdit(placeholderText="e.g. MPU3123, ENG110")
        row("Mute courses", self.p_muted)
        for sb in (self.p_max,):
            sb.setStyleSheet("QSpinBox{color:#f4f4f5;background:rgba(255,255,255,10);border:1px solid rgba(255,255,255,20);border-radius:8px;padding:3px 6px;}")
        br = QHBoxLayout()
        br.addWidget(_btn("Save preferences", self._save_prefs, primary=True))
        br.addStretch(1)
        cl.addLayout(br)
        self.body.addWidget(card)

    def _load_prefs(self, mem) -> None:
        p = planner.get_prefs(mem)
        for w, k in ((self.p_quiet_start, "quiet_start"), (self.p_quiet_end, "quiet_end"), (self.p_brief, "brief_time")):
            if not w.hasFocus():
                w.setText(p[k])
        self.p_max.setValue(int(p["max_hours_per_day"]))
        self.p_weekend.setChecked(bool(p["weekend_study"]))
        if not self.p_muted.hasFocus():
            self.p_muted.setText(", ".join(p["muted_courses"]))

    def _save_prefs(self) -> None:
        mem = self.memory
        if mem is None:
            return
        values = {"max_hours_per_day": self.p_max.value(),
                  "weekend_study": self.p_weekend.isChecked(), "quiet_start": self.p_quiet_start.text(),
                  "quiet_end": self.p_quiet_end.text(), "brief_time": self.p_brief.text(), "muted_courses": self.p_muted.text()}
        errors = []
        for k, v in values.items():
            try:
                planner.set_pref_value(mem, k, v)
            except (ValueError, TypeError) as exc:
                errors.append(f"{k}: {exc}")
        self.set_status("Saved." if not errors else "Some values were not saved: " + "; ".join(errors))
        self.refresh()

    # -- actions ------------------------------------------------------------------------
    def _check_moodle(self) -> None:
        rt = self._rt()
        if rt is not None:
            self.set_status("Checking Moodle (read-only)...")
            rt.check_proactive_now_async()

    def _plan_now(self) -> None:
        rt = self._rt()
        if rt is not None:
            self.set_status("Planning...")
            rt.plan_now_async()

    def _plan_decide(self, pid: str, accept: bool) -> None:
        rt = self._rt()
        if rt is None:
            return
        if accept:
            rt.proactive_accept_async("plan", pid)
            self.set_status("Adding study blocks...")
        else:
            rt.proactive_reject("plan", pid)
            self.set_status("Skipped.")
            self.refresh()

    def _undo(self, action_id: str) -> None:
        rt = self._rt()
        if rt is not None:
            rt.proactive_accept_async("undo", action_id)
