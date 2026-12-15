"""SPEC-04 UI checks: 4-tab hub, Dashboard, Assignments, streaming chat, assist mode, student profile.

Runs headless (offscreen Qt) on a temp database. Run with pytest, or directly: python tests/test_ui_dashboard.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QCoreApplication, QEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QFrame, QLabel  # noqa: E402

from core import planner  # noqa: E402
from core.briefing import daily_briefing, urgency_buckets  # noqa: E402
from core.memory import MemoryStore  # noqa: E402
from core.profile import get_assist_mode, get_profile  # noqa: E402
from core.tools import ToolRegistry  # noqa: E402
from tools.workspace_tools import build_workspace_tools  # noqa: E402

APP = QApplication.instance() or QApplication([])


class _FakeRuntime:
    def __init__(self, mem: MemoryStore, tdir: Path) -> None:
        self.memory = mem
        self.config = SimpleNamespace(root_dir=ROOT, data_dir=tdir)
        self.registry = ToolRegistry()
        self.provider = SimpleNamespace(provider_id="test", model_name="fake")
        self.speech = SimpleNamespace(is_loaded=False)
        self.watcher = SimpleNamespace(enabled=True)
        self.lecture_mgr = SimpleNamespace(is_recording=False)

    def get_moodle_status(self):
        return {"configured": False}


def _window(mem: MemoryStore, tdir: Path):
    from ui.companion_window import MascotWindow

    win = MascotWindow(initial_size=112, runtime=None)
    win.runtime = _FakeRuntime(mem, tdir)
    sent: list[str] = []
    win.send_prompt = lambda text: sent.append(text)  # type: ignore[method-assign]
    win.drawer.show()
    return win, sent


def _texts(widget) -> str:
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)  # drop widgets replaced by a refresh
    return "\n".join(lb.text() for lb in widget.findChildren(QLabel))


def _seed(mem: MemoryStore, now: datetime) -> None:
    mem.upsert_moodle_course(moodle_id="101", code="SWE402 (2026/09)", name="Data Mining")
    for title, delta in (("Lab 5", timedelta(hours=5)), ("Quiz 3", timedelta(hours=50)), ("Project report", timedelta(days=6))):
        mem.upsert_deadline(course_code="SWE402", title=title, due_at=(now + delta).strftime("%Y-%m-%d %H:%M"), source="moodle")


def test_tabs_and_empty_state() -> None:
    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "t.db")
        try:
            win, _ = _window(mem, Path(td))
            d = win.drawer
            assert list(d.tabs) == ["chat", "dashboard", "assignments", "settings"]
            d.select_tab("dashboard")
            assert d.stack.currentWidget() is d.dashboard_page
            txt = _texts(d.dashboard_page)
            assert "Connect Moodle in Settings" in txt, txt
            assert not mem.list_deadlines() and not mem.list_courses(), "fresh DB must stay empty (no demo data)"
            d.select_tab("assignments")
            assert "Select or ask UniMate to start an assignment" in _texts(d.assignments_page)
            d.select_tab("today")  # old key still works
            assert d.stack.currentWidget() is d.dashboard_page
            assert hasattr(d, "btn_snip")
            d.select_tab("settings")
            settings_txt = _texts(d.stack.currentWidget())
            assert "AI model:" not in settings_txt
            assert "Tools:" not in settings_txt
            win.close()
        finally:
            mem.close()


def test_dashboard_urgency_brief_and_actions() -> None:
    now = datetime.now()
    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "t.db")
        try:
            _seed(mem, now)
            b = urgency_buckets(mem, now=now)
            assert [x["title"] for x in b["<24h"]] == ["Lab 5"]
            assert [x["title"] for x in b["<72h"]] == ["Quiz 3"]
            assert [x["title"] for x in b[">3d"]] == ["Project report"]

            first = daily_briefing(mem, now=now)
            mem.upsert_deadline(course_code="SWE402", title="Surprise quiz", due_at=(now + timedelta(hours=3)).strftime("%Y-%m-%d %H:%M"))
            assert daily_briefing(mem, now=now + timedelta(minutes=5)) == first, "tab switches reuse the cached brief"
            assert "Surprise quiz" in daily_briefing(mem, now=now, refresh=True)["summary_md"]

            win, sent = _window(mem, Path(td))
            d = win.drawer
            d.select_tab("dashboard")
            txt = _texts(d.dashboard_page)
            for part in ("DAILY BRIEFING", "Due in 24 hours (2)", "Due in 3 days (1)", "Later (1)", "COURSE PULSE"):
                assert part in txt, (part, txt)

            lab = next(x for x in urgency_buckets(mem, now=datetime.now())[">3d"] if x["title"] == "Project report")
            d.dashboard_page._schedule(lab)
            pending = mem.get_pref(planner.PREF_PENDING, {})
            assert pending and all(p["deadline_id"] == lab["id"] for props in pending.values() for p in props)
            assert "STUDY PLAN" in _texts(d.dashboard_page)

            d.dashboard_page._start_work(lab)
            assert sent and "Project report" in sent[-1]
            assert d.stack.currentWidget() is d.stack.widget(0), "Start Work opens Chat"
            assert d.assignments_page._selected == lab["id"]
            win.close()
        finally:
            mem.close()


def test_assignments_tab_reads_rubric_and_live_events() -> None:
    now = datetime.now()
    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "t.db")
        try:
            _seed(mem, now)
            dl = next(x for x in mem.list_deadlines() if x["title"] == "Project report")
            rubric = [{"id": "r1", "criterion": "Code runs", "points": 10, "check_type": "exit_code", "status": "passed"},
                      {"id": "r2", "criterion": "Report has 3 plots", "points": 5, "status": "needs_local_run"}]
            with mem._lock, mem._conn:
                mem._conn.execute("INSERT INTO submissions(id, course_code, assignment_title, filename, rubric_json, created_at) "
                                  "VALUES (?,?,?,?,?,?)", (dl["id"], "SWE402", "Project report", "report.pdf", json.dumps(rubric), "2026-12-12"))
                mem._conn.execute("CREATE TABLE IF NOT EXISTS workspace_artifacts (id TEXT, thread_id TEXT, assign_id TEXT, course_code TEXT, rel_path TEXT, "
                                  "abs_path TEXT, sha256 TEXT, produced_by TEXT, status TEXT, updated_at TEXT)")
                mem._conn.execute("INSERT INTO workspace_artifacts VALUES ('a1','','%s','SWE402','src/main.py','/x','abcdef1234','agent','draft','2026-12-12')" % dl["id"])
            win, sent = _window(mem, Path(td))
            d = win.drawer
            d.select_tab("assignments")
            page = d.assignments_page
            page.select_assignment(dl["id"])
            txt = _texts(page)
            for part in ("1/2 checks passed", "Code runs", "PASSED", "RUN LOCALLY", "src/main.py", "sha abcdef12"):
                assert part in txt, (part, txt)

            page.on_rubric_updated(dl["id"], [{"criterion": "Code runs", "status": "failed"}])
            page.on_policy_advisory(dl["id"], "The brief says AI tools are not allowed.")
            page.on_artifact_updated(dl["id"], "report.docx", "99887766aa", "final")
            txt = _texts(page)
            for part in ("FAILED", "AI POLICY", "AI tools are not allowed", "report.docx"):
                assert part in txt, (part, txt)

            page._start()
            assert sent and "Project report" in sent[-1]
            win.close()
        finally:
            mem.close()


def test_chat_streaming_step_pill_and_assist_mode() -> None:
    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "t.db")
        try:
            win, _ = _window(mem, Path(td))
            d = win.drawer
            d.load_assist_mode()
            assert d.cmb_assist_mode.currentData() == "do_then_teach"
            d.cmb_assist_mode.setCurrentIndex(d.cmb_assist_mode.findData("socratic"))
            assert get_assist_mode(mem) == "socratic"

            d.append_stream("r1", "Hel")
            d.append_stream("r1", "lo")
            assert d._stream_label is not None and d._stream_label.text() == "Hello"
            d.add_chat_message("assistant", "Hello world", undo_audits=["aud1"], run_id="r1")
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            assert len(d.findChildren(QFrame, "botMsg")) == 1, "the streamed card becomes the final message"
            assert "Hello world" in _texts(d) and "aud1" in d._undo_buttons

            d.set_step("Checking Rubric...", 2)
            assert d.lbl_step.text() == "Checking Rubric... 2" and not d.lbl_step.isHidden()
            d.set_step("")
            assert d.lbl_step.isHidden()
            win.close()
        finally:
            mem.close()


def test_student_profile_drives_planner_and_free_slots() -> None:
    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "t.db")
        try:
            win, _ = _window(mem, Path(td))
            d = win.drawer
            d.select_tab("settings")
            assert get_profile(mem)["study_window_end"] == "19:00"
            d.cmb_major.setCurrentIndex(d.cmb_major.findData("DSC"))
            d.inp_study_start.setText("13:00")
            d.inp_study_end.setText("16:00")
            d.spin_block.setValue(45)
            d._save_profile()
            prof = get_profile(mem)
            assert (prof["major"], prof["study_window_start"], prof["study_window_end"], prof["preferred_block_minutes"]) == ("DSC", "13:00", "16:00", 45)
            p = planner.get_prefs(mem)
            assert (p["study_start"], p["study_end"], p["block_minutes"]) == ("13:00", "16:00", 45)
            d.inp_study_end.setText("12:00")
            d._save_profile()
            assert "Not saved" in d.lbl_profile_status.text()

            reg = ToolRegistry()
            reg.register_many(build_workspace_tools(mem))
            res = reg.get("calendar_find_free_slots").handler({"days_ahead": 2, "duration_minutes": 60, "max_slots": 8})
            assert res.ok and res.data["free_slots"]
            assert all("13:00" <= s["start_at"][-5:] and s["end_at"][-5:] <= "16:00" for s in res.data["free_slots"]), res.data
            win.close()
        finally:
            mem.close()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"[PASS] {name}")
    print("All SPEC-04 UI checks passed.")
