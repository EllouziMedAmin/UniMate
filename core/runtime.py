"""Background execution runtime coordinating Memory, Tools, Policy, Moodle, Parakeet & Scheduler."""

from __future__ import annotations

import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

from tools import (
    build_lecture_tools,
    build_moodle_messaging_tools,
    build_moodle_study_tools,
    build_moodle_tools,
    build_proactive_tools,
    build_workspace_tools,
)

from .agent import AgentLoop, AgentRunResult
from .config import UniMateConfig, load_config
from .events import EventBus, EventType
from .hotkeys import GlobalHotkeyManager
from .lecture import LectureSessionManager
from .llm import LLMProvider, build_llm_provider
from .memory import MemoryStore
from .moodle import MoodleService
from .policy import ExecutionOutcome, PolicyEngine
from .profile import PREF_GRAB, PREF_GTCRN, get_flag
from .scheduler import LectureReminderScheduler
from .speech import ParakeetEngine
from . import planner
from .tools import RiskTier, ToolRegistry
from .voice_commands import EloquentCpuPipeline, capture_selection_detail, format_voice_prompt
from .watcher import ProactiveWatcher

log = logging.getLogger(__name__)


class AgentRuntime:
    """Single-worker background facade so Qt UI calls never block the main event loop."""

    def __init__(
        self,
        *,
        config: UniMateConfig,
        memory: MemoryStore,
        registry: ToolRegistry,
        bus: EventBus,
        policy: PolicyEngine,
        provider: LLMProvider,
        speech: ParakeetEngine,
        lecture_mgr: LectureSessionManager,
        moodle: MoodleService,
        scheduler: LectureReminderScheduler,
        hotkeys: Optional[GlobalHotkeyManager] = None,
        watcher: Optional[ProactiveWatcher] = None,
    ) -> None:
        self.config = config
        self.watcher = watcher
        self.memory = memory
        self.registry = registry
        self.bus = bus
        self.policy = policy
        self.provider = provider
        self.speech = speech
        self.lecture_mgr = lecture_mgr
        self.moodle = moodle
        self.scheduler = scheduler
        self.hotkeys = hotkeys
        self._sleeping = False
        self.hotkey_status: dict[str, bool] = {}
        # CPU-only voice commands: optional GTCRN denoise before Parakeet (SPEC-04)
        self.voice = EloquentCpuPipeline(speech, root_dir=Path(config.root_dir),
                                         enabled=lambda: get_flag(memory, PREF_GTCRN, True))
        lecture_mgr.voice_audio_filter = self.voice.denoise

        self.agent = AgentLoop(
            config=config,
            provider=provider,
            registry=registry,
            policy=policy,
            memory=memory,
            bus=bus,
        )
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="unimate-agent")
        self._cancel_event = threading.Event()
        self._closed = False

    def set_sleeping(self, sleeping: bool) -> None:
        self._sleeping = bool(sleeping)

    @property
    def is_sleeping(self) -> bool:
        return self._sleeping

    # -- Agent prompts & safety gate -----------------------------------------
    def submit_prompt(self, text: str) -> Future[AgentRunResult]:
        self._cancel_event.clear()
        return self._pool.submit(self.agent.run, text, cancel_event=self._cancel_event)

    def cancel_current(self) -> None:
        self._cancel_event.set()

    def approve_async(self, approval_id: str) -> Future[ExecutionOutcome]:
        return self._pool.submit(self.policy.approve, approval_id)

    def reject_async(self, approval_id: str, reason: str = "Rejected by user.") -> Future[tuple[bool, str]]:
        return self._pool.submit(self.policy.reject, approval_id, reason)

    def undo_async(self, audit_id: str) -> Future[tuple[bool, str]]:
        return self._pool.submit(self.policy.undo, audit_id)

    def set_confirm_calendar(self, enabled: bool) -> None:
        self.policy.set_tier_override(
            "calendar_create_study_block",
            RiskTier.CONFIRM if enabled else RiskTier.REVERSIBLE,
        )
        self.memory.set_pref("confirm_calendar", bool(enabled))

    # -- Moodle controls -----------------------------------------------------
    def get_moodle_status(self) -> dict[str, Any]:
        return self.moodle.status_summary()

    def save_and_test_moodle_async(self, *, moodle_url: str, token: str, username: str = "") -> None:
        self.moodle.save_connection_config(moodle_url=moodle_url, token=token, username=username)

        def _go() -> None:
            self.bus.publish(EventType.MOODLE_STATUS, busy=True, ok=True, message="Connecting...")
            try:
                info = self.moodle.test_connection()
                msg = f"Connected as {info['student_name']}."
                self.bus.publish(EventType.MOODLE_STATUS, busy=False, ok=True, message=msg)
            except Exception as exc:
                self.bus.publish(EventType.MOODLE_STATUS, busy=False, ok=False, message=str(exc))

        threading.Thread(target=_go, name="unimate-moodle-test", daemon=True).start()

    def sync_moodle_async(self, *, download_files: bool = False) -> None:
        def _go() -> None:
            label = "Syncing courses & PDFs..." if download_files else "Syncing Moodle..."
            self.bus.publish(EventType.MOODLE_STATUS, busy=True, ok=True, message=label)
            self.bus.publish(EventType.STATE_CHANGED, state="working", tool="moodle", reason=label)
            try:
                res = self.moodle.sync(download_files=download_files, index_catalog=True, sync_calendar=True)
                msg = f"Synced {res['active_courses']} course(s), {res['synced_assignments']} assignment(s), {res['cataloged']} file(s)."
                if download_files:
                    msg = f"Synced {res['active_courses']} course(s), downloaded {res['downloaded']} file(s)."
                self.bus.publish(EventType.MOODLE_STATUS, busy=False, ok=True, message=msg)
                self.bus.publish(EventType.STATE_CHANGED, state="happy", tool="moodle", reason=msg)
                self.bus.publish(EventType.MEMORY_UPDATED, table="moodle")
            except Exception as exc:
                self.bus.publish(EventType.MOODLE_STATUS, busy=False, ok=False, message=f"Sync failed: {exc}")
                self.bus.publish(EventType.STATE_CHANGED, state="error", tool="moodle", reason="Sync failed")

        threading.Thread(target=_go, name="unimate-moodle-sync", daemon=True).start()

    # -- Parakeet voice command & lecture note-taker controls ----------------
    def get_audio_settings(self) -> dict[str, Any]:
        return self.lecture_mgr.get_settings()

    def update_audio_settings(self, **kwargs: Any) -> dict[str, Any]:
        return self.lecture_mgr.update_settings(**kwargs)

    def start_lecture_async(
        self,
        *,
        course_code: str = "",
        title: str = "",
        audio_source: Optional[str] = None,
    ) -> None:
        def _go() -> None:
            try:
                self.lecture_mgr.start_lecture(course_code=course_code, title=title, audio_source=audio_source)
            except Exception as exc:
                self.bus.publish(EventType.RUN_ERROR, run_id="lecture", error=str(exc))

        threading.Thread(target=_go, name="unimate-lec-start", daemon=True).start()

    def stop_lecture_async(self, *, wrap_up: Optional[bool] = None) -> None:
        def _go() -> None:
            try:
                info = self.lecture_mgr.stop_lecture(wrap_up=wrap_up)
            except Exception as exc:
                self.bus.publish(EventType.RUN_ERROR, run_id="lecture", error=str(exc))
                return

            if info.get("should_wrap_up"):
                prompt = (
                    f"Lecture recording stopped: '{info['title']}' ({info['course_code']}, "
                    f"lecture_id={info['lecture_id']}, {info['chunk_count']} segments). "
                    "Read the transcript with lecture_get_transcript and decide what actions to take "
                    "based strictly on what was actually discussed."
                )
                self.submit_prompt(prompt)

        threading.Thread(target=_go, name="unimate-lec-stop", daemon=True).start()

    def toggle_lecture_async(self) -> None:
        if self.lecture_mgr.is_recording:
            self.stop_lecture_async()
        else:
            self.start_lecture_async()

    def bookmark_lecture_async(self, note: str = "Bookmarked moment") -> None:
        if not self.lecture_mgr.is_recording:
            return
        try:
            self.lecture_mgr.add_bookmark(note=note)
        except Exception as exc:
            self.bus.publish(EventType.RUN_ERROR, run_id="bookmark", error=str(exc))

    def toggle_voice_ask(self) -> None:
        if self.lecture_mgr.is_voice_active:
            self.lecture_mgr.stop_voice_command()
            return
        if self._sleeping:
            self._sleeping = False
        grab: dict[str, str] = {"text": ""}
        grab_thread: Optional[threading.Thread] = None
        if get_flag(self.memory, PREF_GRAB, True):
            # Grab the highlighted text in parallel so the mic starts at once ("" if nothing selected).
            def _grab() -> None:
                text, _reason, _title = capture_selection_detail()
                grab["text"] = text
                if text and self.lecture_mgr.is_voice_active:
                    self.bus.publish(EventType.VOICE_STATE, active=True, ready=self.speech.is_loaded, status="",
                                     transcript="", note=f"Using the text you selected ({len(text)} characters).")

            grab_thread = threading.Thread(target=_grab, name="unimate-grab-selection", daemon=True)

        def _on_transcript(txt: str) -> None:
            if grab_thread is not None:
                grab_thread.join(timeout=3.0)
            self.submit_prompt(format_voice_prompt(txt, grab["text"]))

        started = self.lecture_mgr.start_voice_command(on_transcript=_on_transcript)
        if started and grab_thread is not None:
            grab_thread.start()
        if not started and self.lecture_mgr.is_recording:
            self.bus.publish(
                EventType.BUBBLE_NOTICE,
                tag="",
                title="Recording notes",
                body="Press Ctrl+Alt+L to stop notes, or type in Chat.",
                auto_hide_ms=2800,
                approval_id="",
                approve_label="",
            )

    # -- Ask-only calendar lecture prompt responses --------------------------
    def accept_lecture_prompt(self, event_id: str, course_code: str = "", title: str = "") -> None:
        self.scheduler.dismiss_event(event_id)
        if not self.lecture_mgr.is_recording:
            self.start_lecture_async(course_code=course_code, title=title)

    def dismiss_lecture_prompt(self, event_id: str) -> None:
        self.scheduler.dismiss_event(event_id)

    # -- Proactive watcher -----------------------------------------------------
    def check_proactive_now_async(self) -> None:
        """Run one watcher check now (e.g. from the menu) without blocking the UI."""
        if self.watcher is None:
            return

        def _go() -> None:
            try:
                s = self.watcher.check_once()
            except Exception as exc:
                self.bus.publish(EventType.MEMORY_UPDATED, table="calendar", status=f"Moodle check failed: {str(exc)[:140]}")
                self.bus.publish(EventType.BUBBLE_NOTICE, tag="MOODLE", title="Check failed", body=str(exc)[:160])
                return
            if s.get("skipped"):
                body = str(s["skipped"])
            else:
                body = (f"{s['new_announcements']} new announcement(s), {s['events_added']} update(s), "
                        f"{s['new_materials']} new file(s), {s['needs_review']} to check.")
            self.bus.publish(EventType.MEMORY_UPDATED, table="calendar", status=f"Moodle checked: {body}")
            self.bus.publish(EventType.BUBBLE_NOTICE, tag="MOODLE", title="Moodle checked", body=body)

        threading.Thread(target=_go, name="unimate-watch-now", daemon=True).start()

    def proactive_accept_async(self, kind: str, action_id: str) -> None:
        """Left button of a proactive bubble: "Undo" for auto-added items, "Add plan" for plan suggestions."""
        if self.watcher is None:
            return

        def _go() -> None:
            if kind == "plan":
                ok, msg = planner.accept_pending(self.memory, action_id)
                title = "Plan added" if ok else "Plan"
            else:
                ok, msg = self.watcher.undo(action_id)
                title = "Undone" if ok else "Undo"
            self.bus.publish(EventType.MEMORY_UPDATED, table="calendar", status=msg)
            self.bus.publish(EventType.BUBBLE_NOTICE, tag="", title=title, body=msg)

        threading.Thread(target=_go, name="unimate-proactive-accept", daemon=True).start()

    def proactive_reject(self, kind: str, action_id: str) -> None:
        """Right button: "Keep" (nothing to do) or "Skip" a plan (don't auto-plan those deadlines again)."""
        if kind == "plan":
            planner.decline_pending(self.memory, action_id)

    def plan_now_async(self) -> None:
        """"Plan study" button: propose blocks for all upcoming deadlines (even previously skipped ones)."""

        def _go() -> None:
            props = planner.propose(self.memory, include_declined=True)
            if props:
                planner.new_pending(self.memory, props)
                msg = f"{len(props)} study block(s) suggested. Review them at the top."
            else:
                msg = "Nothing to plan: no open deadlines in the next 14 days, or they are already covered."
            self.bus.publish(EventType.MEMORY_UPDATED, table="calendar", status=msg)

        threading.Thread(target=_go, name="unimate-plan-now", daemon=True).start()

    def import_timetable_async(self, path: str) -> None:
        """Import an .ics file or a timetable screenshot (Gemini) and merge it into the timetable."""

        def _go() -> None:
            from pathlib import Path as _P

            from .timetable import Timetable, parse_ics, parse_image
            p = _P(path)
            try:
                if p.suffix.lower() == ".ics":
                    slots = parse_ics(p.read_text(encoding="utf-8", errors="replace"))
                else:
                    slots = parse_image(p, api_key=self.config.key_for_provider("gemini"))
                if slots:
                    Timetable(self.memory).add(slots)
                msg = f"Imported {len(slots)} weekly class(es) from {p.name}." if slots else f"No weekly classes found in {p.name}."
            except Exception as exc:
                msg = f"Import failed: {str(exc)[:160]}"
            self.bus.publish(EventType.MEMORY_UPDATED, table="calendar", status=msg)

        threading.Thread(target=_go, name="unimate-tt-import", daemon=True).start()

    def show_today_async(self) -> None:
        if self.watcher is not None:
            threading.Thread(target=self.watcher.publish_brief, name="unimate-today", daemon=True).start()

    # -- Lifecycle -----------------------------------------------------------
    def start_background_services(self) -> None:
        self.scheduler.start()
        if self.watcher is not None:
            self.watcher.start()
        if self.hotkeys is not None:
            self.hotkey_status = self.hotkeys.start()
        self.lecture_mgr.prewarm_speech_async()

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._cancel_event.set()
        if self.hotkeys is not None:
            self.hotkeys.stop()
        self.scheduler.stop()
        if self.watcher is not None:
            self.watcher.stop()
        self.lecture_mgr.shutdown()
        self._pool.shutdown(wait=False, cancel_futures=True)
        self.memory.close()


def create_runtime(
    config: Optional[UniMateConfig] = None,
    *,
    provider: Optional[LLMProvider] = None,
    enable_background_services: bool = False,
) -> AgentRuntime:
    cfg = config or load_config()
    memory = MemoryStore(cfg.db_path)
    moodle = MoodleService(config=cfg, memory=memory)

    overrides = dict(cfg.tool_tier_overrides)
    saved_cal_pref = memory.get_pref("confirm_calendar", None)
    if saved_cal_pref is not None:
        overrides["calendar_create_study_block"] = "confirm" if saved_cal_pref else "reversible"

    bus = EventBus()
    speech = ParakeetEngine(cfg.root_dir, models_dir=cfg.models_dir, threads=cfg.stt_threads)
    notes_dir = Path(cfg.data_dir) / "notes"
    flashcards_dir = Path(cfg.data_dir) / "flashcards"
    lecture_mgr = LectureSessionManager(memory=memory, bus=bus, speech=speech, notes_dir=notes_dir)

    registry = ToolRegistry()
    registry.register_many(build_moodle_tools(memory, moodle))
    registry.register_many(build_moodle_messaging_tools(moodle, send_self_only=cfg.moodle_send_self_only))
    registry.register_many(build_moodle_study_tools(moodle))
    registry.register_many(build_proactive_tools(memory, gemini_api_key=cfg.key_for_provider("gemini")))
    registry.register_many(build_workspace_tools(memory))
    registry.register_many(build_lecture_tools(memory, lecture_mgr, flashcards_dir=flashcards_dir))

    policy = PolicyEngine(memory, registry, bus, tier_overrides=overrides)
    llm = provider or build_llm_provider(
        cfg,
        on_switch=lambda fm, tm, reason, cd: log.info("[llm] fallback %s -> %s (%s, %ds)", fm, tm, reason, int(cd)),
    )

    rt_holder: dict[str, AgentRuntime] = {}
    scheduler = LectureReminderScheduler(
        memory=memory,
        bus=bus,
        is_enabled=lambda: bool(lecture_mgr.get_settings().get("lecture_reminders", True)),
        is_recording=lambda: lecture_mgr.is_recording,
        is_sleeping=lambda: bool(rt_holder.get("rt") and rt_holder["rt"].is_sleeping),
    )

    hotkeys = GlobalHotkeyManager({
        "lecture": (cfg.hotkey_lecture, lambda: rt_holder["rt"].toggle_lecture_async() if "rt" in rt_holder else None),
        "bookmark": (cfg.hotkey_bookmark, lambda: rt_holder["rt"].bookmark_lecture_async() if "rt" in rt_holder else None),
        "voice": (cfg.hotkey_voice, lambda: rt_holder["rt"].toggle_voice_ask() if "rt" in rt_holder else None),
    })

    rt = AgentRuntime(
        config=cfg,
        memory=memory,
        registry=registry,
        bus=bus,
        policy=policy,
        provider=llm,
        speech=speech,
        lecture_mgr=lecture_mgr,
        moodle=moodle,
        scheduler=scheduler,
        hotkeys=hotkeys,
        watcher=ProactiveWatcher(
            memory=memory,
            moodle=moodle,
            provider=llm,
            bus=bus,
            interval_s=cfg.watch_interval_min * 60,
            enabled=cfg.watch_enabled,
        ),
    )
    rt_holder["rt"] = rt
    if enable_background_services:
        rt.start_background_services()
    return rt
