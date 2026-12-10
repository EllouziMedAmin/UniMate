"""Verification suite for Phase 2A: Parakeet lecture manager, Eloquent-style audio settings,
ask-only calendar scheduler (never auto-starts!), Anki flashcard CSV + Undo, hotkeys & Settings UI.
"""

from __future__ import annotations

import csv
import ctypes
import os
import sys
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if sys.platform == "win32":
    _sys32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
    for _dll in ("icudt.dll", "icuuc.dll", "icuin.dll"):
        _p = os.path.join(_sys32, _dll)
        if os.path.exists(_p):
            try:
                ctypes.WinDLL(_p)
            except OSError:
                pass
    os.environ.setdefault("QT_LOGGING_RULES", "qt.gui.icc.warning=false")

from core.audio import SAMPLE_RATE, WINDOW, StreamResampler, loopback_available, to_mono
from core.config import UniMateConfig
from core.events import EventBus, EventType
from core.hotkeys import parse_hotkey
from core.llm import LLMProvider, LLMResponse
from core.memory import MemoryStore
from core.runtime import create_runtime
from core.scheduler import LectureReminderScheduler
from core.speech import discover_model_paths


class _NoopProvider(LLMProvider):
    provider_id = "test-stub"
    model_name = "noop"
    def generate(self, system_prompt, messages, registry, *, allow_tools=True):
        return LLMResponse(text="ok")


def _tmp_cfg(tmp_dir: Path) -> UniMateConfig:
    return UniMateConfig(
        root_dir=ROOT,
        data_dir=tmp_dir,
        db_path=tmp_dir / "test_p2.db",
        provider="unconfigured",
    )


def test_audio_resampler_and_models() -> None:
    for sr in (16000, 44100, 48000):
        rs = StreamResampler(sr, SAMPLE_RATE, WINDOW)
        x = np.sin(2.0 * np.pi * 440.0 * np.arange(sr, dtype=np.float32) / sr)
        frames = rs.push(x)
        expected = sr // sr * (SAMPLE_RATE // WINDOW)
        assert abs(len(frames) - expected) <= 1, f"sr={sr}: got {len(frames)}"
        assert all(len(f) == WINDOW and f.dtype == np.float32 for f in frames)

    stereo = np.array([[1.0, -1.0], [0.5, 0.5]], dtype=np.float32)
    mono = to_mono(stereo, 2)
    assert np.allclose(mono, [0.0, 0.5])

    asr_dir, vad_file = discover_model_paths(ROOT)
    assert asr_dir is not None and asr_dir.exists(), "Local Parakeet model not found"
    assert vad_file is not None and vad_file.is_file(), "Local Silero VAD not found"
    assert loopback_available() is True, "PyAudioWPatch loopback expected on Windows"
    print(f"[PASS] test_audio_resampler_and_models (parakeet={asr_dir})")


def test_hotkeys_parser() -> None:
    for combo in ("ctrl+alt+l", "ctrl+alt+b", "ctrl+alt+u", "ctrl+shift+f5"):
        parsed = parse_hotkey(combo)
        assert parsed is not None and parsed[0] > 0 and parsed[1] > 0
    assert parse_hotkey("") is None
    assert parse_hotkey("plainkey") is None
    print("[PASS] test_hotkeys_parser")


def test_lecture_lifecycle_fts5_and_flashcards_undo() -> None:
    with tempfile.TemporaryDirectory() as td:
        rt = create_runtime(_tmp_cfg(Path(td)), provider=_NoopProvider())

        # Audio settings persist across reads
        s = rt.update_audio_settings(audio_source="both", auto_wrap_up=False, lecture_reminders=True)
        assert s["audio_source"] == "both" and s["auto_wrap_up"] is False

        # Start manual lecture (open_audio=False to test pipeline cleanly without mic)
        info = rt.lecture_mgr.start_lecture(course_code="DS201", title="Data Science Week 5", open_audio=False)
        assert rt.lecture_mgr.is_recording is True
        assert info["audio_source"] == "both"

        # Live chunk ingestion -> indexed immediately in SQLite FTS5
        rt.lecture_mgr.ingest_chunk("Aujourd'hui nous étudions la validation croisée et le compromis biais-variance.", speaker="Lecture", elapsed_s=12)
        rt.lecture_mgr.ingest_chunk("Le projet final est décalé à vendredi prochain minuit.", speaker="Lecture", elapsed_s=75)
        bm = rt.lecture_mgr.add_bookmark("Revoir biais-variance")
        assert bm["locator"]

        hits = rt.memory.search_chunks("validation croisée", course_code="DS201")
        assert len(hits) == 1 and hits[0]["locator"] == "00:12"

        # Stop & export timestamped Markdown
        done = rt.lecture_mgr.stop_lecture(wrap_up=False)
        assert rt.lecture_mgr.is_recording is False
        assert done["chunk_count"] == 2
        md_file = Path(done["md_path"])
        assert md_file.is_file()
        md_txt = md_file.read_text(encoding="utf-8")
        assert "validation croisée" in md_txt and "Revoir biais-variance" in md_txt

        # Verify lecture_list & lecture_get_transcript tools
        lst = rt.policy.execute_or_queue("lecture_list", {"course_code": "DS201"}, run_id="t", step=1)
        assert lst.status == "executed" and len(lst.llm_payload["data"]["lectures"]) == 1
        tr = rt.policy.execute_or_queue("lecture_get_transcript", {"lecture_id": done["lecture_id"]}, run_id="t", step=2)
        assert tr.status == "executed" and "vendredi prochain" in tr.llm_payload["data"]["transcript_md"]

        # Verify flashcards_save creates Anki CSV & supports exact Undo
        fc = rt.policy.execute_or_queue(
            "flashcards_save",
            {
                "course_code": "DS201",
                "deck_title": "Cross-Validation Deck",
                "lecture_id": done["lecture_id"],
                "cards": [
                    {"front": "What is k-fold CV?", "back": "Splitting data into k folds to estimate generalization.", "tag": "cv"},
                    {"front": "Bias vs Variance?", "back": "Underfitting error vs sensitivity to training sample noise.", "tag": "theory"},
                ],
            },
            run_id="t",
            step=3,
        )
        assert fc.status == "executed" and fc.undoable
        csv_path = Path(fc.llm_payload["data"]["csv_path"])
        assert csv_path.is_file()
        with open(csv_path, encoding="utf-8") as f:
            rows = list(csv.reader(f))
        assert rows[0] == ["Front", "Back", "Tags"] and len(rows) == 3
        assert len(rt.memory.list_flashcards(course_code="DS201")) == 2

        ok_u, _ = rt.policy.undo(fc.audit_id)
        assert ok_u and not csv_path.exists()
        assert len(rt.memory.list_flashcards(course_code="DS201")) == 0
        rt.shutdown()
    print("[PASS] test_lecture_lifecycle_fts5_and_flashcards_undo")


def test_scheduler_ask_only_never_auto_starts() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "sched.db"
        mem = MemoryStore(db)
        bus = EventBus()
        now = datetime.now().replace(second=0, microsecond=0)
        start_str = (now + timedelta(minutes=1)).strftime("%Y-%m-%d %H:%M")
        end_str = (now + timedelta(minutes=90)).strftime("%Y-%m-%d %H:%M")

        # Non-English event title with NO English 'lecture' keyword -> still prompts!
        ev = mem.create_calendar_event(
            title="Algèbre Linéaire",
            course_code="MATH204",
            start_at=start_str,
            end_at=end_str,
            location="Amphi C",
            source="calendar",
        )
        # UniMate self-study block -> skipped!
        mem.create_calendar_event(
            title="Solo Prep",
            course_code="CS301",
            start_at=start_str,
            end_at=end_str,
            source="unimate",
        )

        prompts: list[dict] = []
        bus.subscribe(EventType.LECTURE_PROMPT, lambda e: prompts.append(e.payload))
        state = {"enabled": True, "recording": False, "sleeping": True}

        sched = LectureReminderScheduler(
            memory=mem,
            bus=bus,
            is_enabled=lambda: state["enabled"],
            is_recording=lambda: state["recording"],
            is_sleeping=lambda: state["sleeping"],
        )

        # While sleeping -> silent!
        assert sched.check_now(now=now) is None
        assert len(prompts) == 0

        # Wake up -> prompts once, NEVER auto-starts recording!
        state["sleeping"] = False
        hit = sched.check_now(now=now)
        assert hit is not None and hit["id"] == ev["id"]
        assert len(prompts) == 1
        assert state["recording"] is False

        # Re-checking same session does NOT re-nag
        assert sched.check_now(now=now) is None

        # Dismissing ("Not in class") persists even across a fresh scheduler instance!
        sched.dismiss_event(ev["id"])
        sched2 = LectureReminderScheduler(
            memory=mem,
            bus=bus,
            is_enabled=lambda: True,
            is_recording=lambda: False,
            is_sleeping=lambda: False,
        )
        assert sched2.check_now(now=now) is None
        mem.close()
    print("[PASS] test_scheduler_ask_only_never_auto_starts")


def test_settings_ui_and_prompt_bubble() -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from ui.companion_window import MascotWindow

    app = QApplication.instance() or QApplication(sys.argv)
    with tempfile.TemporaryDirectory() as td:
        rt = create_runtime(_tmp_cfg(Path(td)), provider=_NoopProvider())
        win = MascotWindow(initial_size=112, runtime=rt)
        for w in (win, win.dock, win.bubble, win.drawer):
            w.setAttribute(Qt.WA_DontShowOnScreen, True)

        idx_sys = win.drawer.cmb_source.findData("system")
        win.drawer.cmb_source.setCurrentIndex(idx_sys)
        app.processEvents()
        assert rt.get_audio_settings()["audio_source"] == "system"
        assert not win.drawer.cmb_mic.isEnabled()
        assert win.drawer.cmb_loopback.isEnabled()

        idx_both = win.drawer.cmb_source.findData("both")
        win.drawer.cmb_source.setCurrentIndex(idx_both)
        app.processEvents()
        assert win.drawer.cmb_mic.isEnabled() and win.drawer.cmb_loopback.isEnabled()

        # Ask-only prompt event emitted -> clicking "Not in class" NEVER starts recording
        now = datetime.now().replace(second=0, microsecond=0)
        ev = rt.memory.create_calendar_event(
            title="Algèbre Linéaire",
            course_code="MATH204",
            start_at=(now + timedelta(minutes=1)).strftime("%Y-%m-%d %H:%M"),
            end_at=(now + timedelta(minutes=90)).strftime("%Y-%m-%d %H:%M"),
            source="calendar",
        )
        rt.scheduler.check_now(now=now)
        app.processEvents()
        assert win.bubble.btn_ok.text() == "Start Notes"
        assert win.bubble.btn_no.text() == "Not in class"
        assert rt.lecture_mgr.is_recording is False

        win.bubble._dismiss_clicked()
        app.processEvents()
        assert rt.lecture_mgr.is_recording is False
        assert rt.scheduler.is_dismissed(ev["id"]) is True

        # During system-audio lecture capture, mic stays available for voice ask; during mic capture it is guarded
        rt.lecture_mgr.start_lecture(course_code="DS", title="Online", audio_source="system", open_audio=False)
        assert rt.lecture_mgr._active.audio_source == "system"
        rt.lecture_mgr.stop_lecture(wrap_up=False)

        win.quit_app()
        app.processEvents()
    print("[PASS] test_settings_ui_and_prompt_bubble")


def main() -> int:
    test_audio_resampler_and_models()
    test_hotkeys_parser()
    test_lecture_lifecycle_fts5_and_flashcards_undo()
    test_scheduler_ask_only_never_auto_starts()
    test_settings_ui_and_prompt_bubble()
    print("ALL PHASE 2A LECTURE CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
