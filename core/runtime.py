"""Background execution runtime coordinating Memory, Tools, Policy, Moodle, Parakeet & Scheduler."""

from __future__ import annotations

import logging
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

from tools import (
    build_assignment_tools,
    build_capture_tools,
    build_lecture_tools,
    build_moodle_messaging_tools,
    build_moodle_study_tools,
    build_moodle_tools,
    build_proactive_tools,
    build_web_tools,
    build_workspace_tools,
)

from .agent import AgentRunResult
from .config import UniMateConfig, load_config
from .desktop_io import copy_text_to_clipboard, get_foreground_window_info, paste_text_to_window
from .events import EventBus, EventType
from .graph import GraphTurnResult, UniMateSupervisor
from .graph_hitl import build_fallback_outcome
from .graph_state import AssistMode
from .hotkeys import GlobalHotkeyManager
from .lecture import LectureSessionManager
from .llm import LLMProvider, build_llm_provider
from .mcp_client import MCPManager
from .memory import MemoryStore
from .moodle import MoodleService
from .notifications import build_turn_notification, format_notification_preview
from .policy import ExecutionOutcome, PolicyEngine
from .profile import PREF_GRAB, PREF_GTCRN, get_flag
from .retrieval import hybrid_search_mode
from .scheduler import LectureReminderScheduler
from .speech import ParakeetEngine
from . import planner
from .tools import RiskTier, ToolRegistry
from .tts import GEMINI_TTS_VOICES, TTS_MODES, GeminiTTSEngine, sanitize_text_for_speech, tts_cache_key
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
        checkpoint_db_path: Optional[Path | str] = None,
        supervisor: Optional[UniMateSupervisor] = None,
        mcp_manager: Optional[MCPManager] = None,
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
        self.mcp_manager = mcp_manager
        self._sleeping = False
        self.hotkey_status: dict[str, bool] = {}
        self._last_external_hwnd: int = 0
        self._last_external_title: str = ""
        self._last_prompt_was_voice: bool = False
        self._pending_voice_flag: bool = False
        tts_cache_dir = None if str(memory.db_path) == ":memory:" else (Path(config.data_dir) / "tts_cache")
        self.tts = GeminiTTSEngine(
            api_key=config.key_for_provider("gemini"),
            default_voice=str(memory.get_pref("tts_voice", config.tts_voice) or config.tts_voice),
            cache_dir=tts_cache_dir,
            on_playback_event=lambda speaking, kind, key: bus.publish(
                EventType.TTS_STATE, speaking=speaking, kind=kind, key=key
            ),
        )
        # CPU-only voice commands: optional GTCRN denoise before Parakeet (SPEC-04)
        self.voice = EloquentCpuPipeline(speech, root_dir=Path(config.root_dir),
                                         enabled=lambda: get_flag(memory, PREF_GTCRN, True))
        lecture_mgr.voice_audio_filter = self.voice.denoise

        if supervisor is not None:
            self.supervisor = supervisor
        else:
            resolved_ckpt = (
                checkpoint_db_path
                if checkpoint_db_path is not None
                else (":memory:" if str(memory.db_path) == ":memory:" else Path(config.data_dir) / "unimate_checkpoints.db")
            )
            self.supervisor = UniMateSupervisor(
                config=config,
                memory=memory,
                registry=registry,
                policy=policy,
                bus=bus,
                provider=provider,
                checkpoint_db_path=resolved_ckpt,
            )
        self.policy.bind_resume_callbacks(
            can_resume=self._can_resume_approval,
            on_approve=self._approve_sync,
            on_reject=self._reject_sync,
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
    def _can_resume_approval(self, thread_id: str, approval_id: str) -> bool:
        return bool(thread_id) and self.supervisor.has_pending_interrupt(thread_id, approval_id=approval_id)

    def _publish_turn_completion(self, turn: GraphTurnResult) -> list[dict[str, Any]]:
        pending_approvals: list[dict[str, Any]] = []
        if turn.pending_approval_id:
            row = self.memory.get_approval(turn.pending_approval_id)
            if row is not None:
                pending_approvals.append(row)

        if turn.status == "error":
            self.memory.add_message(
                role="assistant",
                content=turn.reply,
                run_id=turn.run_id,
                meta={"error": True, "thread_id": turn.thread_id},
            )
            self.bus.publish(EventType.STATE_CHANGED, state="error", tool="", reason="Error")
            err_body, _ = format_notification_preview(turn.error or turn.reply, max_chars=180, max_lines=3)
            self.bus.publish(
                EventType.BUBBLE_NOTICE,
                tag="",
                title="Couldn't complete that",
                body=err_body or "Something went wrong.",
                auto_hide_ms=4500,
                approval_id="",
                approve_label="",
            )
            self.bus.publish(
                EventType.RUN_FINISHED,
                run_id=turn.run_id,
                status="error",
                steps=turn.tool_steps,
                duration_ms=turn.duration_ms,
            )
            return pending_approvals

        generated_files: list[str] = []
        for art in (turn.artifacts or {}).values():
            if isinstance(art, dict) and (not art.get("run_id") or art.get("run_id") == turn.run_id):
                p_str = str(art.get("path") or art.get("abs_path") or "").strip()
                if p_str and Path(p_str).is_file() and p_str not in generated_files:
                    generated_files.append(p_str)

        self.memory.add_message(
            role="assistant",
            content=turn.reply,
            run_id=turn.run_id,
            thread_id=turn.thread_id,
            meta={
                "status": turn.status,
                "steps": turn.tool_steps,
                "provider": turn.provider,
                "model": turn.model,
                "thread_id": turn.thread_id,
                "route": turn.route,
                "pending_approvals": [a["id"] for a in pending_approvals],
                "generated_files": generated_files,
            },
        )
        self.bus.publish(
            EventType.ASSISTANT_MESSAGE,
            run_id=turn.run_id,
            text=turn.reply,
            provider=turn.provider,
            model=turn.model,
            steps=turn.tool_steps,
            thread_id=turn.thread_id,
            pending_approvals=[a["id"] for a in pending_approvals],
            undoable_audits=list(turn.undoable_audits),
            generated_files=generated_files,
        )

        if pending_approvals:
            first = pending_approvals[0]
            self.bus.publish(
                EventType.STATE_CHANGED,
                state="needs_approval",
                tool=first["badge_key"],
                reason=first["title"],
            )
            self.bus.publish(
                EventType.BUBBLE_NOTICE,
                tag="APPROVAL",
                title=first["title"],
                body=first["summary"],
                auto_hide_ms=0,
                approval_id=first["id"],
                approve_label=first["approve_label"],
            )
        elif turn.status in ("completed", "max_steps"):
            note = build_turn_notification(turn.reply)
            self.bus.publish(EventType.STATE_CHANGED, state="happy", tool="", reason="Done")
            self.bus.publish(
                EventType.BUBBLE_NOTICE,
                tag="",
                title=note["title"],
                body=note["body"],
                auto_hide_ms=7000 if note["truncated"] else 5000,
                approval_id="",
                approve_label="",
                open_chat=True,
                truncated=note["truncated"],
            )
            if self.should_auto_speak():
                self.speak_text_async(turn.reply)
        else:
            self.bus.publish(EventType.STATE_CHANGED, state="idle", tool="", reason="Cancelled")

        self.bus.publish(
            EventType.RUN_FINISHED,
            run_id=turn.run_id,
            status=turn.status,
            steps=turn.tool_steps,
            duration_ms=turn.duration_ms,
        )
        return pending_approvals

    def _run_prompt_sync(
        self,
        text: str,
        *,
        thread_id: str = "default",
        assist_mode: Optional[AssistMode] = None,
    ) -> AgentRunResult:
        prompt = (text or "").strip()
        tid = (thread_id or self.get_active_thread_id() or "default").strip() or "default"
        run_id = f"run_{uuid.uuid4().hex[:8]}"

        if not prompt:
            return AgentRunResult(
                run_id=run_id,
                status="error",
                reply="Enter a question or task for UniMate.",
                steps=0,
                duration_ms=0,
                provider=self.provider.provider_id,
                model=self.provider.model_name,
                error="Empty prompt.",
                thread_id=tid,
            )

        self.memory.add_message(role="user", content=prompt, run_id=run_id, thread_id=tid, meta={"thread_id": tid})
        self.bus.publish(
            EventType.RUN_STARTED,
            run_id=run_id,
            prompt=prompt,
            provider=self.provider.provider_id,
            model=self.provider.model_name,
            thread_id=tid,
        )
        self.bus.publish(EventType.STATE_CHANGED, state="thinking", tool="", reason="Thinking...")
        if self.should_auto_speak():
            active_voice = str(self.memory.get_pref("tts_voice", self.config.tts_voice) or self.config.tts_voice)
            self.tts.play_thinking_filler_async(voice=active_voice)

        turn = self.supervisor.run_turn(
            prompt,
            thread_id=tid,
            assist_mode=assist_mode,
            run_id=run_id,
            cancel_event=self._cancel_event,
        )
        pending_approvals = self._publish_turn_completion(turn)
        return AgentRunResult(
            run_id=turn.run_id,
            status=turn.status,
            reply=turn.reply,
            steps=turn.tool_steps,
            duration_ms=turn.duration_ms,
            provider=turn.provider,
            model=turn.model,
            pending_approvals=pending_approvals,
            undoable_audits=list(turn.undoable_audits),
            error=turn.error,
            thread_id=turn.thread_id,
            route=turn.route,
            assist_mode=turn.assist_mode,
            policy_warning=turn.policy_warning,
            critique_iter=turn.critique_iter,
            artifacts=dict(turn.artifacts),
        )

    def _approve_sync(
        self,
        approval_id: str,
        *,
        edited_args: Optional[dict[str, Any]] = None,
    ) -> ExecutionOutcome:
        row = self.memory.get_approval(approval_id)
        if row is None or row["status"] != "pending":
            return self.policy.execute_approved(approval_id, edited_args=edited_args)
        tid = str(row.get("thread_id") or "").strip()
        if tid and self.supervisor.has_pending_interrupt(tid, approval_id=approval_id):
            turn = self.supervisor.resume_approval(
                approval_id,
                thread_id=tid,
                action="approve",
                edited_args=edited_args,
                run_id=str(row.get("run_id") or ""),
                cancel_event=self._cancel_event,
            )
            self._publish_turn_completion(turn)
            if isinstance(turn.approval_outcome, ExecutionOutcome):
                return turn.approval_outcome
            updated = self.memory.get_approval(approval_id)
            ok = bool(updated and updated.get("status") == "approved")
            return build_fallback_outcome(turn.reply, approval_row=updated or row, ok=ok)
        return self.policy.execute_approved(approval_id, edited_args=edited_args)

    def _reject_sync(
        self,
        approval_id: str,
        reason: str = "Rejected by user.",
    ) -> tuple[bool, str]:
        row = self.memory.get_approval(approval_id)
        if row is None or row["status"] != "pending":
            return self.policy.reject_local(approval_id, reason=reason)
        tid = str(row.get("thread_id") or "").strip()
        if tid and self.supervisor.has_pending_interrupt(tid, approval_id=approval_id):
            turn = self.supervisor.resume_approval(
                approval_id,
                thread_id=tid,
                action="reject",
                reason=reason,
                run_id=str(row.get("run_id") or ""),
                cancel_event=self._cancel_event,
            )
            self._publish_turn_completion(turn)
            updated = self.memory.get_approval(approval_id)
            ok = bool(updated and updated.get("status") == "rejected")
            msg = f"Rejected: {row['title']}" if ok else (turn.error or turn.reply)
            return ok, msg
        return self.policy.reject_local(approval_id, reason=reason)

    def get_active_thread_id(self) -> str:
        tid = str(self.memory.get_pref("active_thread_id", "default") or "default").strip() or "default"
        return tid

    def list_conversations(self) -> list[dict[str, Any]]:
        return self.memory.list_conversations(limit=50)

    def new_conversation(self, *, title: str = "New conversation", theme: str = "General") -> dict[str, Any]:
        conv = self.memory.create_conversation(title=title, theme=theme)
        self.memory.set_pref("active_thread_id", conv["id"])
        return conv

    def switch_conversation(self, thread_id: str) -> list[dict[str, Any]]:
        tid = (thread_id or "default").strip() or "default"
        self.memory.ensure_conversation(tid)
        self.memory.set_pref("active_thread_id", tid)
        return self.memory.list_messages(limit=40, thread_id=tid)

    def delete_conversation(self, thread_id: str) -> str:
        tid = (thread_id or "").strip()
        if tid:
            self.memory.delete_conversation(tid)
        convs = self.memory.list_conversations(limit=10)
        next_tid = str(convs[0]["id"]) if convs else "default"
        self.memory.ensure_conversation(next_tid)
        self.memory.set_pref("active_thread_id", next_tid)
        return next_tid

    def list_long_term_memories(self) -> list[dict[str, Any]]:
        return self.memory.list_user_memories(limit=60)

    def delete_long_term_memory(self, mem_id: str) -> bool:
        return self.memory.delete_user_memory(mem_id) is not None

    def submit_prompt(
        self,
        text: str,
        *,
        thread_id: Optional[str] = None,
        assist_mode: Optional[AssistMode] = None,
        from_voice: bool = False,
    ) -> Future[AgentRunResult]:
        resolved_tid = (thread_id or self.get_active_thread_id() or "default").strip() or "default"
        cmd = (text or "").strip().lower()
        if cmd in {"/stop", "/mute", "/quiet", "/shh"}:
            self.stop_speaking()
            if cmd == "/stop":
                self._cancel_event.set()
            fut: Future[AgentRunResult] = Future()
            fut.set_result(
                AgentRunResult(
                    run_id="tts_stop",
                    status="completed",
                    reply="Stopped audio.",
                    steps=0,
                    duration_ms=0,
                    provider=self.provider.provider_id,
                    model=self.provider.model_name,
                    thread_id=resolved_tid,
                )
            )
            return fut

        self._cancel_event.clear()
        self._last_prompt_was_voice = bool(from_voice or getattr(self, "_pending_voice_flag", False))
        self._pending_voice_flag = False
        return self._pool.submit(
            self._run_prompt_sync,
            text,
            thread_id=resolved_tid,
            assist_mode=assist_mode,
        )

    def cancel_current(self) -> None:
        self._cancel_event.set()
        self.stop_speaking()

    def approve_async(
        self,
        approval_id: str,
        *,
        edited_args: Optional[dict[str, Any]] = None,
    ) -> Future[ExecutionOutcome]:
        return self._pool.submit(self._approve_sync, approval_id, edited_args=edited_args)

    def reject_async(
        self,
        approval_id: str,
        reason: str = "Rejected by user.",
    ) -> Future[tuple[bool, str]]:
        return self._pool.submit(self._reject_sync, approval_id, reason=reason)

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

    def record_external_window(self) -> int:
        hwnd, title, is_self = get_foreground_window_info()
        if hwnd and not is_self:
            self._last_external_hwnd = hwnd
            self._last_external_title = title
        return self._last_external_hwnd

    @property
    def last_external_hwnd(self) -> int:
        return self._last_external_hwnd

    def copy_text(self, text: str) -> bool:
        return copy_text_to_clipboard(text)

    def paste_text_async(self, text: str) -> None:
        target = self._last_external_hwnd

        def _go() -> None:
            ok, info = paste_text_to_window(text, target_hwnd=target, restore_clipboard=True)
            if ok:
                self.bus.publish(
                    EventType.BUBBLE_NOTICE,
                    tag="",
                    title="Pasted",
                    body=f"Pasted into {info}.",
                    auto_hide_ms=2200,
                    approval_id="",
                    approve_label="",
                )
            else:
                self.bus.publish(
                    EventType.BUBBLE_NOTICE,
                    tag="",
                    title="Couldn't paste",
                    body=info,
                    auto_hide_ms=3200,
                    approval_id="",
                    approve_label="",
                )

        threading.Thread(target=_go, name="unimate-paste", daemon=True).start()

    # -- Gemini TTS controls -------------------------------------------------
    def get_tts_settings(self) -> dict[str, Any]:
        mode = str(self.memory.get_pref("tts_mode", "voice_only") or "voice_only")
        if mode not in TTS_MODES:
            mode = "voice_only"
        voice = str(self.memory.get_pref("tts_voice", self.config.tts_voice) or self.config.tts_voice)
        if voice not in GEMINI_TTS_VOICES:
            voice = "Kore"
        return {"tts_mode": mode, "tts_voice": voice, "speaking": self.tts.is_speaking}

    def should_auto_speak(self) -> bool:
        mode = str(self.memory.get_pref("tts_mode", "voice_only") or "voice_only")
        return mode == "always" or (mode == "voice_only" and self._last_prompt_was_voice)

    def is_speaking_text(self, text: str) -> bool:
        if not self.tts.is_speaking:
            return False
        voice = str(self.memory.get_pref("tts_voice", self.config.tts_voice) or self.config.tts_voice)
        spoken = sanitize_text_for_speech(text)
        return bool(spoken) and tts_cache_key(spoken, voice) == self.tts.current_cache_key

    def update_tts_settings(self, *, mode: Optional[str] = None, voice: Optional[str] = None) -> dict[str, Any]:
        if mode is not None and mode in TTS_MODES:
            self.memory.set_pref("tts_mode", mode)
        if voice is not None and voice in GEMINI_TTS_VOICES:
            self.memory.set_pref("tts_voice", voice)
            self.tts.default_voice = voice
        settings = self.get_tts_settings()
        if settings["tts_mode"] != "off" and self.config.key_for_provider("gemini"):
            self.tts.prewarm_fillers_async(settings["tts_voice"])
        return settings

    def speak_text_async(self, text: str) -> bool:
        voice = str(self.memory.get_pref("tts_voice", self.config.tts_voice) or self.config.tts_voice)
        return self.tts.speak_async(text, voice=voice)

    def stop_speaking(self) -> None:
        self.tts.stop()

    def toggle_voice_ask(self) -> None:
        if hasattr(self, "stop_speaking"):
            self.stop_speaking()
        if self.lecture_mgr.is_voice_active:
            self.lecture_mgr.stop_voice_command()
            return
        if self._sleeping:
            self._sleeping = False
        if hasattr(self, "record_external_window"):
            self.record_external_window()
        grab: dict[str, str] = {"text": ""}
        grab_thread: Optional[threading.Thread] = None
        if get_flag(self.memory, PREF_GRAB, True):
            # Grab the highlighted text in parallel so the mic starts at once ("" if nothing selected).
            def _grab() -> None:
                text, reason, _title = capture_selection_detail()
                grab["text"] = text
                if text and self.lecture_mgr.is_voice_active:
                    self.bus.publish(
                        EventType.VOICE_STATE,
                        active=True,
                        ready=self.speech.is_loaded,
                        status="",
                        transcript="",
                        note=f"Using the text you selected ({len(text)} characters).",
                    )
                elif not text and reason == "unimate_focused" and self.lecture_mgr.is_voice_active:
                    self.bus.publish(
                        EventType.VOICE_STATE,
                        active=True,
                        ready=self.speech.is_loaded,
                        status="",
                        transcript="",
                        note="Listening (focus the other window first to include selected text).",
                    )

            grab_thread = threading.Thread(target=_grab, name="unimate-grab-selection", daemon=True)

        def _on_transcript(txt: str) -> None:
            if grab_thread is not None:
                grab_thread.join(timeout=3.0)
            self._pending_voice_flag = True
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

    def toggle_dictate(self) -> None:
        """Pure speech-to-cursor dictation (Ctrl+Alt+D): transcribes with Parakeet and pastes directly."""
        self.stop_speaking()
        if self.lecture_mgr.is_voice_active:
            self.lecture_mgr.stop_voice_command()
            return
        if self._sleeping:
            self._sleeping = False

        fg_hwnd, fg_title, is_self = get_foreground_window_info()
        target_hwnd = fg_hwnd if (fg_hwnd and not is_self) else self._last_external_hwnd
        target_label = fg_title if (fg_hwnd and not is_self) else (self._last_external_title or "active window")
        if fg_hwnd and not is_self:
            self._last_external_hwnd = fg_hwnd
            self._last_external_title = fg_title

        def _on_dictated(txt: str) -> None:
            clean = (txt or "").strip()
            if not clean:
                return
            ok, info = paste_text_to_window(clean, target_hwnd=target_hwnd, restore_clipboard=True)
            if ok:
                self.bus.publish(
                    EventType.BUBBLE_NOTICE,
                    tag="",
                    title="Dictated",
                    body=f"Pasted into {info}: {clean[:90]}",
                    auto_hide_ms=2400,
                    approval_id="",
                    approve_label="",
                )
            else:
                self.bus.publish(
                    EventType.BUBBLE_NOTICE,
                    tag="",
                    title="Couldn't paste dictation",
                    body=info,
                    auto_hide_ms=3400,
                    approval_id="",
                    approve_label="",
                )

        note = f"Dictating into {target_label[:48]}..." if target_hwnd else "Click an input box first to paste dictation."
        started = self.lecture_mgr.start_voice_command(on_transcript=_on_dictated, note=note)
        if not started and self.lecture_mgr.is_recording:
            self.bus.publish(
                EventType.BUBBLE_NOTICE,
                tag="",
                title="Recording notes",
                body="Press Ctrl+Alt+L to stop notes before dictating.",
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

    # -- Integrations status (Track D Settings -> Integrations Card) ---------
    def get_integrations_status(self) -> dict[str, Any]:
        return {
            "hybrid_search_mode": hybrid_search_mode(self.memory),
            "vec_enabled": bool(self.memory.vec_enabled),
            "mcp_servers": self.mcp_manager.status_summary() if self.mcp_manager is not None else {},
        }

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
        settings = self.get_tts_settings()
        if settings["tts_mode"] != "off" and self.config.key_for_provider("gemini"):
            self.tts.prewarm_fillers_async(settings["tts_voice"])

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._cancel_event.set()
        self.stop_speaking()
        if self.hotkeys is not None:
            self.hotkeys.stop()
        if self.mcp_manager is not None:
            self.mcp_manager.close()
        self.scheduler.stop()
        if self.watcher is not None:
            self.watcher.stop()
        self.lecture_mgr.shutdown()
        on_worker = threading.current_thread().name.startswith("unimate-agent")
        self._pool.shutdown(wait=not on_worker, cancel_futures=True)
        self.supervisor.close()
        self.memory.close()


def create_runtime(
    config: Optional[UniMateConfig] = None,
    *,
    provider: Optional[LLMProvider] = None,
    enable_background_services: bool = False,
    checkpoint_db_path: Optional[Path | str] = None,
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

    llm = provider or build_llm_provider(
        cfg,
        on_switch=lambda fm, tm, reason, cd: log.info("[llm] fallback %s -> %s (%s, %ds)", fm, tm, reason, int(cd)),
    )

    registry = ToolRegistry()
    registry.register_many(build_moodle_tools(memory, moodle))
    registry.register_many(build_moodle_messaging_tools(moodle, send_self_only=cfg.moodle_send_self_only))
    registry.register_many(build_moodle_study_tools(moodle))
    registry.register_many(build_proactive_tools(memory, gemini_api_key=cfg.key_for_provider("gemini")))
    registry.register_many(build_workspace_tools(memory))
    registry.register_many(build_assignment_tools(memory, data_dir=cfg.data_dir, bus=bus, provider=llm))
    registry.register_many(build_lecture_tools(memory, lecture_mgr, flashcards_dir=flashcards_dir))
    registry.register_many(build_web_tools(config=cfg))
    rt_holder: dict[str, AgentRuntime] = {}
    registry.register_many(
        build_capture_tools(
            memory,
            llm,
            config=cfg,
            moodle=moodle,
            get_target_hwnd=lambda: rt_holder["rt"].last_external_hwnd if "rt" in rt_holder else 0,
        )
    )

    mcp_manager = MCPManager()
    mcp_cfg_path = Path(cfg.data_dir) / "mcp_servers.json"
    if mcp_cfg_path.is_file():
        try:
            mcp_manager.load_config(mcp_cfg_path)
            mcp_manager.start()
            registry.register_many(mcp_manager.build_tool_specs())
        except Exception as exc:
            log.warning("MCPManager initialization skipped: %s", exc)

    policy = PolicyEngine(memory, registry, bus, tier_overrides=overrides)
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
        "dictate": (cfg.hotkey_dictate, lambda: rt_holder["rt"].toggle_dictate() if "rt" in rt_holder else None),
        "stop_tts": (cfg.hotkey_stop_tts, lambda: rt_holder["rt"].stop_speaking() if "rt" in rt_holder else None),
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
        checkpoint_db_path=checkpoint_db_path,
        mcp_manager=mcp_manager,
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
