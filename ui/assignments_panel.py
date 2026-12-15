"""The Assignments tab (SPEC-04 HP-5): pick an assignment, see its AI-policy banner, live rubric
checklist, workspace files and voice-calibration report.

Data comes from ``core.hub_data`` (read-only) plus live updates from the shared events
RUBRIC_UPDATED / ARTIFACT_UPDATED / POLICY_ADVISORY emitted by Tracks A and B.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QComboBox, QFrame, QHBoxLayout, QLabel, QScrollArea, QVBoxLayout, QWidget

from core.hub_data import assignment_detail, list_assignments

from .dashboard_panel import _btn, _clear, _label

if TYPE_CHECKING:
    from core.runtime import AgentRuntime

STATUS_BADGE = {"passed": ("PASSED", "badgeRev"), "failed": ("FAILED", "badgeErr"),
                "needs_local_run": ("RUN LOCALLY", "badgeWarn"), "pending": ("PENDING", "badge")}


class AssignmentsPage(QWidget):
    def __init__(self, get_runtime: Callable[[], Optional["AgentRuntime"]], *,
                 on_start_work: Optional[Callable[[dict[str, Any]], None]] = None):
        super().__init__()
        self._rt = get_runtime
        self._on_start_work = on_start_work
        self._items: list[dict[str, Any]] = []
        self._selected = ""
        self._live: dict[str, dict[str, Any]] = {}  # assign_id -> latest event data

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 2, 0, 0)
        outer.setSpacing(6)
        top = QHBoxLayout()
        top.setSpacing(4)
        self.cmb = QComboBox()
        self.cmb.setMinimumWidth(60)
        self.cmb.currentIndexChanged.connect(self._on_pick)
        self.btn_start = _btn("Start in Chat", self._start, primary=True, tip="Ask UniMate to work on this assignment")
        top.addWidget(self.cmb, 1)
        top.addWidget(self.btn_start)
        outer.addLayout(top)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        self.body = QVBoxLayout(inner)
        self.body.setContentsMargins(0, 0, 4, 4)
        self.body.setSpacing(6)
        self.dyn = QVBoxLayout()
        self.dyn.setSpacing(6)
        self.body.addLayout(self.dyn)
        self.body.addStretch(1)
        scroll.setWidget(inner)
        outer.addWidget(scroll, 1)

    # -- data ---------------------------------------------------------------------------
    @property
    def memory(self):
        rt = self._rt()
        return rt.memory if rt is not None else None

    def _data_dir(self) -> Optional[Path]:
        rt = self._rt()
        cfg = getattr(rt, "config", None)
        return Path(cfg.data_dir) if cfg is not None and getattr(cfg, "data_dir", None) else None

    def current(self) -> Optional[dict[str, Any]]:
        return next((a for a in self._items if a["assign_id"] == self._selected), None)

    def select_assignment(self, assign_id: str) -> None:
        self._selected = str(assign_id)
        self.refresh()

    # -- live events --------------------------------------------------------------------
    def on_rubric_updated(self, assign_id: str, rubric: list[dict[str, Any]]) -> None:
        self._live.setdefault(str(assign_id), {})["rubric"] = list(rubric or [])
        self._refresh_if(assign_id)

    def on_artifact_updated(self, assign_id: str, rel_path: str, sha256: str = "", status: str = "") -> None:
        arts = self._live.setdefault(str(assign_id), {}).setdefault("artifacts", {})
        arts[rel_path] = {"rel_path": rel_path, "sha256": sha256, "status": status}
        self._refresh_if(assign_id)

    def on_policy_advisory(self, assign_id: str, warning: str) -> None:
        self._live.setdefault(str(assign_id), {})["policy_warning"] = str(warning or "")
        if assign_id and not self._selected:
            self._selected = str(assign_id)
        self._refresh_if(assign_id)

    def _refresh_if(self, assign_id: str) -> None:
        if self.isVisible() and (not assign_id or str(assign_id) == self._selected):
            self.refresh()

    # -- render -------------------------------------------------------------------------
    def refresh(self) -> None:
        mem = self.memory
        _clear(self.dyn)
        if mem is None:
            self.dyn.addWidget(_label("Not available in this mode.", "muted"))
            return
        self._items = list_assignments(mem)
        self.cmb.blockSignals(True)
        self.cmb.clear()
        for a in self._items:
            self.cmb.addItem(f"{a['course_code'].split(' ')[0]} · {a['title']} · {a['due_at'][5:10]}", userData=a["assign_id"])
        if self._items and self._selected not in {a["assign_id"] for a in self._items}:
            self._selected = self._items[0]["assign_id"]
        idx = self.cmb.findData(self._selected)
        self.cmb.setCurrentIndex(idx)
        self.cmb.blockSignals(False)
        a = self.current()
        self.btn_start.setEnabled(a is not None)
        if a is None:
            self._empty()
            return
        det = assignment_detail(mem, a, data_dir=self._data_dir())
        live = self._live.get(a["assign_id"], {})
        rubric = live.get("rubric", det["rubric"])
        warning = live.get("policy_warning", det["policy_warning"])
        arts = {r["rel_path"]: r for r in det["artifacts"]}
        arts.update(live.get("artifacts", {}))

        if warning:
            box = QFrame(objectName="approvalBar")
            bl = QVBoxLayout(box)
            bl.setContentsMargins(10, 8, 10, 8)
            hl = QHBoxLayout()
            hl.addWidget(QLabel("AI POLICY", objectName="badgeWarn"), 0, Qt.AlignTop)
            hl.addWidget(_label(warning), 1)
            bl.addLayout(hl)
            bl.addWidget(_label("UniMate will still help. Check your course rules before you submit.", "muted"))
            self.dyn.addWidget(box)

        status = (det["submission_status"] or "").replace("_", " ")
        self.dyn.addWidget(_label(f"Due {a['due_at']}" + (f" · {status}" if status else ""), "muted"))

        self.dyn.addWidget(QLabel("RUBRIC", objectName="section"))
        if not rubric:
            self._card("No rubric yet. Click Start in Chat and UniMate will pull it from the brief.", dim=True)
        done = sum(1 for r in rubric if r.get("status") == "passed")
        if rubric:
            self.dyn.addWidget(_label(f"{done}/{len(rubric)} checks passed", "muted"))
        for r in rubric:
            st = str(r.get("status") or "pending")
            pts = f" · {r['points']} pts" if r.get("points") not in (None, "") else ""
            tgt = f" · {r['target_file']}" if r.get("target_file") else ""
            self._card(str(r.get("criterion") or r.get("id") or "Item"), badge=STATUS_BADGE.get(st, (st.upper(), "badge")),
                       sub=(str(r.get("check_type") or "") + pts + tgt).strip(" ·"))

        self.dyn.addWidget(QLabel("FILES", objectName="section"))
        if not arts:
            self._card("No files yet.", dim=True)
        for rel, r in sorted(arts.items()):
            sha = str(r.get("sha256") or "")[:8]
            self._card(rel, badge=((str(r.get("status") or "draft")).upper(), "badge"), sub=f"sha {sha}" if sha else "")
        if det["workspace_dir"]:
            row = QHBoxLayout()
            row.addWidget(_btn("Open folder", lambda p=det["workspace_dir"]: QDesktopServices.openUrl(QUrl.fromLocalFile(p))))
            row.addStretch(1)
            self.dyn.addLayout(row)

        rep = det["style_report"]
        if rep:
            self.dyn.addWidget(QLabel("VOICE CALIBRATION", objectName="section"))
            ok = rep.get("locked_spans_preserved")
            badge = ("SPANS OK", "badgeRev") if ok else ("CHECK", "badgeWarn") if ok is not None else ("", "")
            parts = []
            if "cliche_count" in rep:
                parts.append(f"{rep['cliche_count']} AI cliché(s)")
            if "burstiness_std" in rep:
                parts.append(f"sentence variety {float(rep['burstiness_std']):.1f}")
            self._card(" · ".join(parts) or "Report ready", badge=badge)

    def _empty(self) -> None:
        self.dyn.addSpacing(30)
        msg = _label("Select or ask UniMate to start an assignment.\nAssignments appear here after a Moodle sync.", "muted")
        msg.setAlignment(Qt.AlignCenter)
        self.dyn.addWidget(msg)

    def _card(self, text: str, *, badge: tuple[str, str] = ("", ""), sub: str = "", dim: bool = False) -> None:
        card = QFrame(objectName="card")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(9, 6, 9, 6)
        cl.setSpacing(1)
        top = QHBoxLayout()
        top.setSpacing(5)
        if badge[0]:
            top.addWidget(QLabel(badge[0], objectName=badge[1]), 0, Qt.AlignTop)
        main = _label(text)
        if dim:
            main.setStyleSheet("color:#71717a;")
        top.addWidget(main, 1)
        cl.addLayout(top)
        if sub:
            cl.addWidget(_label(sub, "muted"))
        self.dyn.addWidget(card)

    # -- actions ------------------------------------------------------------------------
    def _on_pick(self, idx: int) -> None:
        if idx >= 0:
            self._selected = str(self.cmb.itemData(idx) or "")
            self.refresh()

    def _start(self) -> None:
        a = self.current()
        if a is not None and self._on_start_work is not None:
            self._on_start_work(a)
