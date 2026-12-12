"""Agentic lecture note-taking session manager (Parakeet TDT 0.6B v3 INT8 + Eloquent audio sources)."""

from __future__ import annotations

import logging
import queue
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from .audio import (
    AUDIO_SOURCE_LABELS,
    SAMPLE_RATE,
    VALID_AUDIO_SOURCES,
    WINDOW,
    LoopbackCapture,
    MicCapture,
    resolve_mic_device,
)
from .events import EventBus, EventType
from .memory import MemoryStore
from .speech import ParakeetEngine

log = logging.getLogger(__name__)


def format_mmss(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    mm, ss = divmod(sec, 60)
    hh, mm = divmod(mm, 60)
    return f"{hh:02d}:{mm:02d}:{ss:02d}" if hh > 0 else f"{mm:02d}:{ss:02d}"


def _slugify(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", (text or "lecture").strip()).strip("_").lower()
    return slug[:36] or "lecture"


class _StreamPipe:
    """Per-source Silero VAD buffer converting 512-sample 16 kHz frames into speech segments."""

    def __init__(self, vad, tag: str) -> None:
        self.vad = vad
        self.tag = tag
        self._has_speech = False
        self.last_push_ts = time.monotonic()

    def push(self, frame: np.ndarray) -> list[np.ndarray]:
        self.last_push_ts = time.monotonic()
        self.vad.accept_waveform(frame)
        if self.vad.is_speech_detected():
            self._has_speech = True
        out: list[np.ndarray] = []
        while not self.vad.empty():
            seg = np.asarray(self.vad.front.samples, dtype=np.float32).copy()
            self.vad.pop()
            if len(seg) > 0:
                out.append(seg)
            self._has_speech = False
        return out

    def inject_silence_if_idle(self, idle_s: float = 0.85) -> list[np.ndarray]:
        """Flush trailing speech when Windows WASAPI loopback pauses during silent playback."""
        if not self._has_speech:
            return []
        if (time.monotonic() - self.last_push_ts) < idle_s:
            return []
        zeros = np.zeros(WINDOW, dtype=np.float32)
        out: list[np.ndarray] = []
        for _ in range(25):  # ~0.8 s of silence -> crosses min_silence_duration
            out.extend(self.push(zeros))
            if out:
                break
        return out

    def flush(self) -> list[np.ndarray]:
        self.vad.flush()
        out: list[np.ndarray] = []
        while not self.vad.empty():
            seg = np.asarray(self.vad.front.samples, dtype=np.float32).copy()
            self.vad.pop()
            if len(seg) > 0:
                out.append(seg)
        self._has_speech = False
        return out


@dataclass
class _ActiveLecture:
    lecture_id: str
    course_code: str
    title: str
    audio_source: str
    started_at: str
    started_mono: float
    segments: list[dict[str, str]] = field(default_factory=list)
    bookmarks: list[dict[str, str]] = field(default_factory=list)


class LectureSessionManager:
    """Controls manual/prompted local Parakeet lecture capture & push-to-talk voice ask."""

    def __init__(
        self,
        *,
        memory: MemoryStore,
        bus: EventBus,
        speech: ParakeetEngine,
        notes_dir: Path,
    ) -> None:
        self.memory = memory
        self.bus = bus
        self.speech = speech
        self.notes_dir = Path(notes_dir)
        self.notes_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._active: Optional[_ActiveLecture] = None
        self._stop_ev = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._captures: list[Any] = []

        # Short push-to-talk voice ask state
        self._voice_active = False
        self._voice_stop_ev = threading.Event()
        self._voice_thread: Optional[threading.Thread] = None
        self._voice_frames: list[np.ndarray] = []
        # Optional audio filter for voice commands (e.g. GTCRN denoise), set by the runtime.
        self.voice_audio_filter: Optional[Callable[[np.ndarray], np.ndarray]] = None

    # -- Persisted audio & note-taker settings (Eloquent-style) --------------
    def get_settings(self) -> dict[str, Any]:
        src = str(self.memory.get_pref("audio_source", "mic") or "mic").lower()
        if src not in VALID_AUDIO_SOURCES:
            src = "mic"
        return {
            "audio_source": src,
            "audio_source_label": AUDIO_SOURCE_LABELS[src],
            "mic_device_name": str(self.memory.get_pref("mic_device_name", "") or ""),
            "loopback_device_name": str(self.memory.get_pref("loopback_device_name", "") or ""),
            "auto_wrap_up": bool(self.memory.get_pref("auto_wrap_up", True)),
            "lecture_reminders": bool(self.memory.get_pref("lecture_reminders", True)),
        }

    def update_settings(
        self,
        *,
        audio_source: Optional[str] = None,
        mic_device_name: Optional[str] = None,
        loopback_device_name: Optional[str] = None,
        auto_wrap_up: Optional[bool] = None,
        lecture_reminders: Optional[bool] = None,
    ) -> dict[str, Any]:
        if audio_source is not None:
            clean = audio_source.strip().lower()
            if clean not in VALID_AUDIO_SOURCES:
                raise ValueError(f"Invalid audio_source '{audio_source}'. Choose: mic, system, or both.")
            self.memory.set_pref("audio_source", clean)
        if mic_device_name is not None:
            self.memory.set_pref("mic_device_name", mic_device_name.strip())
        if loopback_device_name is not None:
            self.memory.set_pref("loopback_device_name", loopback_device_name.strip())
        if auto_wrap_up is not None:
            self.memory.set_pref("auto_wrap_up", bool(auto_wrap_up))
        if lecture_reminders is not None:
            self.memory.set_pref("lecture_reminders", bool(lecture_reminders))
        return self.get_settings()

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._active is not None

    @property
    def is_voice_active(self) -> bool:
        with self._lock:
            return self._voice_active

    def status(self) -> dict[str, Any]:
        with self._lock:
            if self._active is None:
                return {"recording": False, "settings": self.get_settings()}
            act = self._active
            elapsed_s = max(0, int(time.monotonic() - act.started_mono))
            return {
                "recording": True,
                "lecture_id": act.lecture_id,
                "course_code": act.course_code,
                "title": act.title,
                "audio_source": act.audio_source,
                "elapsed_s": elapsed_s,
                "elapsed_mmss": format_mmss(elapsed_s),
                "chunk_count": len(act.segments),
                "bookmark_count": len(act.bookmarks),
                "bookmarks": list(act.bookmarks),
            }

    def infer_current_course(self) -> tuple[str, str]:
        """Match an active/imminent calendar event to pre-fill course code & title."""
        now = datetime.now()
        for ev in self.memory.list_calendar_events(days_ahead=1):
            try:
                st = datetime.strptime(ev["start_at"][:16].replace("T", " "), "%Y-%m-%d %H:%M")
                en = datetime.strptime(ev["end_at"][:16].replace("T", " "), "%Y-%m-%d %H:%M")
            except Exception:
                continue
            if (st - timedelta(minutes=25)) <= now <= (en + timedelta(minutes=10)):
                cc = (ev.get("course_code") or "GEN").upper()
                return cc, ev.get("title") or f"{cc} Lecture"
        return "GEN", f"Lecture {now.strftime('%b %d %H:%M')}"

    # -- Lecture Lifecycle ---------------------------------------------------
    def start_lecture(
        self,
        *,
        course_code: str = "",
        title: str = "",
        audio_source: Optional[str] = None,
        open_audio: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            if self._active is not None:
                raise RuntimeError(f"Lecture already recording: '{self._active.title}' ({self._active.course_code}).")
            if self._voice_active:
                self._voice_stop_ev.set()

            cfg = self.get_settings()
            src = (audio_source or cfg["audio_source"]).strip().lower()
            if src not in VALID_AUDIO_SOURCES:
                raise ValueError(f"Invalid audio_source '{src}'. Use mic, system, or both.")

            inferred_cc, inferred_title = self.infer_current_course()
            cc = (course_code or inferred_cc or "GEN").strip().upper()
            ttl = (title or (f"{cc} Lecture {datetime.now().strftime('%b %d')}" if course_code else inferred_title)).strip()

            row = self.memory.create_lecture(course_code=cc, title=ttl, audio_source=src)
            act = _ActiveLecture(
                lecture_id=row["id"],
                course_code=cc,
                title=ttl,
                audio_source=src,
                started_at=row["started_at"],
                started_mono=time.monotonic(),
            )
            self._active = act
            self._stop_ev.clear()

        self.bus.publish(
            EventType.LECTURE_STARTED,
            lecture_id=act.lecture_id,
            course_code=act.course_code,
            title=act.title,
            audio_source=act.audio_source,
            audio_source_label=AUDIO_SOURCE_LABELS[act.audio_source],
        )
        self.bus.publish(EventType.STATE_CHANGED, state="listening", tool="notes", reason=f"Recording {act.course_code}")

        if open_audio:
            self._worker = threading.Thread(
                target=self._audio_worker,
                args=(act.lecture_id, src, cfg["mic_device_name"], cfg["loopback_device_name"]),
                name="unimate-lecture-asr",
                daemon=True,
            )
            self._worker.start()

        return {
            "lecture_id": act.lecture_id,
            "course_code": act.course_code,
            "title": act.title,
            "audio_source": act.audio_source,
            "audio_source_label": AUDIO_SOURCE_LABELS[act.audio_source],
        }

    def _audio_worker(self, lecture_id: str, audio_source: str, mic_name: str, loopback_name: str) -> None:
        audio_q: queue.Queue[tuple[str, np.ndarray]] = queue.Queue(maxsize=1200)
        captures: list[Any] = []
        loopback_cap: Optional[LoopbackCapture] = None
        pipes: dict[str, _StreamPipe] = {}

        def _status(msg: str) -> None:
            self.bus.publish(
                EventType.BUBBLE_NOTICE,
                tag="",
                title="Starting...",
                body="Preparing local speech engine...",
                auto_hide_ms=4000,
                approval_id="",
                approve_label="",
            )

        try:
            self.speech.ensure_loaded(on_status=_status)
            if self._stop_ev.is_set():
                return

            if audio_source in ("mic", "both"):
                mic_idx = resolve_mic_device(mic_name)
                mc = MicCapture(mic_idx, audio_q, tag="mic")
                mc.start()
                captures.append(mc)
                pipes["mic"] = _StreamPipe(self.speech.build_vad(), "mic")

            if audio_source in ("system", "both"):
                lc = LoopbackCapture(loopback_name, audio_q, tag="system")
                lc.start()
                captures.append(lc)
                loopback_cap = lc
                pipes["system"] = _StreamPipe(self.speech.build_vad(), "system")

            with self._lock:
                self._captures = captures

            self.bus.publish(
                EventType.BUBBLE_NOTICE,
                tag="",
                title="Taking notes",
                body="Ctrl+Alt+B to mark · Ctrl+Alt+L to stop",
                auto_hide_ms=3000,
                approval_id="",
                approve_label="",
            )

            last_rms_ts = 0.0
            peak_rms = 0.0
            while not self._stop_ev.is_set():
                try:
                    tag, frame = audio_q.get(timeout=0.12)
                except queue.Empty:
                    if loopback_cap is not None and "system" in pipes:
                        for seg in pipes["system"].inject_silence_if_idle(0.85):
                            self._decode_and_ingest(lecture_id, "system", seg, audio_source)
                    now_m = time.monotonic()
                    if now_m - last_rms_ts >= 0.12:
                        last_rms_ts = now_m
                        self.bus.publish(EventType.AUDIO_LEVEL, level=0.0, mode="lecture")
                    continue

                rms = float(np.sqrt(np.mean(frame * frame))) if len(frame) else 0.0
                if rms > peak_rms:
                    peak_rms = rms
                now_m = time.monotonic()
                if now_m - last_rms_ts >= 0.065:
                    last_rms_ts = now_m
                    self.bus.publish(EventType.AUDIO_LEVEL, level=peak_rms, mode="lecture")
                    peak_rms = 0.0

                pipe = pipes.get(tag)
                if pipe is not None:
                    for seg in pipe.push(frame):
                        self._decode_and_ingest(lecture_id, tag, seg, audio_source)

                if loopback_cap is not None and "system" in pipes and tag != "system":
                    for seg in pipes["system"].inject_silence_if_idle(0.85):
                        self._decode_and_ingest(lecture_id, "system", seg, audio_source)

            # Drain queued frames & flush trailing speech on stop
            while True:
                try:
                    tag, frame = audio_q.get_nowait()
                except queue.Empty:
                    break
                pipe = pipes.get(tag)
                if pipe is not None:
                    for seg in pipe.push(frame):
                        self._decode_and_ingest(lecture_id, tag, seg, audio_source)

            for tag, pipe in pipes.items():
                for seg in pipe.flush():
                    self._decode_and_ingest(lecture_id, tag, seg, audio_source)

        except Exception as exc:
            log.exception("Lecture audio capture error")
            self.bus.publish(EventType.RUN_ERROR, run_id=lecture_id, error=f"Audio capture error: {exc}")
            self.bus.publish(
                EventType.BUBBLE_NOTICE,
                tag="AUDIO ALERT",
                title="Could not start capture",
                body=str(exc)[:140],
                auto_hide_ms=5200,
                approval_id="",
                approve_label="",
            )
            with self._lock:
                if self._active is not None and self._active.lecture_id == lecture_id:
                    self.memory.delete_lecture(lecture_id)
                    self._active = None
            self.bus.publish(EventType.STATE_CHANGED, state="error", tool="", reason=str(exc)[:80])
        finally:
            self.bus.publish(EventType.AUDIO_LEVEL, level=0.0, mode="idle")
            for c in captures:
                try:
                    c.close()
                except Exception:
                    pass
            with self._lock:
                self._captures = []

    def _decode_and_ingest(self, lecture_id: str, tag: str, samples: np.ndarray, audio_source: str) -> None:
        text = self.speech.transcribe(samples)
        if not text:
            return
        speaker = ""
        if audio_source == "both":
            speaker = "You" if tag == "mic" else "Lecture"
        self.ingest_chunk(text, speaker=speaker, lecture_id=lecture_id)

    def ingest_chunk(
        self,
        text: str,
        *,
        speaker: str = "",
        elapsed_s: Optional[float] = None,
        lecture_id: str = "",
    ) -> Optional[dict[str, Any]]:
        """Append one transcript chunk and index it live in SQLite FTS5 for the LLM agent."""
        clean = " ".join((text or "").split()).strip()
        if not clean:
            return None
        with self._lock:
            act = self._active
            if act is None or (lecture_id and act.lecture_id != lecture_id):
                return None
            el = (time.monotonic() - act.started_mono) if elapsed_s is None else float(elapsed_s)
            locator = format_mmss(el)
            seg = {"locator": locator, "speaker": speaker, "text": clean}
            act.segments.append(seg)
            transcript_md = self._render_transcript_md(act)
            chunk_count = len(act.segments)
            lid, cc, ttl = act.lecture_id, act.course_code, act.title
            bookmarks_copy = list(act.bookmarks)

        # Persist incrementally so a crash never loses lecture notes, and index live in FTS5.
        self.memory.update_lecture_progress(
            lid,
            transcript_md=transcript_md,
            chunk_count=chunk_count,
            signals=[],
            bookmarks=bookmarks_copy,
        )
        prefix = f"{speaker}: " if speaker else ""
        self.memory.index_chunk(
            source_type="lecture",
            source_id=lid,
            course_code=cc,
            title=ttl,
            locator=locator,
            content=f"{prefix}{clean}",
        )
        self.bus.publish(
            EventType.LECTURE_CHUNK,
            lecture_id=lid,
            course_code=cc,
            locator=locator,
            speaker=speaker,
            text=clean,
            chunk_count=chunk_count,
        )
        return {"locator": locator, "speaker": speaker, "text": clean}

    def add_bookmark(self, note: str = "Review this part") -> dict[str, Any]:
        with self._lock:
            act = self._active
            if act is None:
                raise RuntimeError("No lecture is currently recording.")
            locator = format_mmss(time.monotonic() - act.started_mono)
            context = act.segments[-1]["text"][:110] if act.segments else ""
            bm = {"locator": locator, "note": (note or "Review this part").strip(), "context": context}
            act.bookmarks.append(bm)
            count = len(act.bookmarks)
            lid = act.lecture_id
            transcript_md = self._render_transcript_md(act)
            self.memory.update_lecture_progress(
                lid,
                transcript_md=transcript_md,
                chunk_count=len(act.segments),
                signals=[],
                bookmarks=list(act.bookmarks),
            )

        self.bus.publish(
            EventType.LECTURE_BOOKMARKED,
            lecture_id=lid,
            locator=locator,
            note=bm["note"],
            bookmark_count=count,
        )
        return bm

    def _render_transcript_md(self, act: _ActiveLecture) -> str:
        lines = [
            f"# {act.title} ({act.course_code})",
            f"- Started: {act.started_at}",
            f"- Audio source: {AUDIO_SOURCE_LABELS.get(act.audio_source, act.audio_source)}",
            "",
            "## Transcript",
        ]
        for s in act.segments:
            spk = f"**{s['speaker']}:** " if s["speaker"] else ""
            lines.append(f"- `[{s['locator']}]` {spk}{s['text']}")
        if act.bookmarks:
            lines.extend(["", "## Bookmarks"])
            for b in act.bookmarks:
                ctx = f" ({b['context']})" if b.get("context") else ""
                lines.append(f"- `[{b['locator']}]` {b['note']}{ctx}")
        return "\n".join(lines) + "\n"

    def stop_lecture(self, *, wrap_up: Optional[bool] = None) -> dict[str, Any]:
        with self._lock:
            if self._active is None:
                raise RuntimeError("No active lecture recording to stop.")
            worker = self._worker
            self._stop_ev.set()

        if worker is not None and worker.is_alive():
            worker.join(timeout=8.0)

        with self._lock:
            act = self._active
            self._active = None
            self._worker = None
            if act is None:
                raise RuntimeError("Lecture ended unexpectedly while stopping.")
            duration_s = max(0, int(time.monotonic() - act.started_mono))
            transcript_md = self._render_transcript_md(act)
            date_part = act.started_at[:10]
            fname = f"{date_part}_{act.course_code}_{_slugify(act.title)}_{act.lecture_id[-4:]}.md"
            md_path = self.notes_dir / fname
            md_path.write_text(transcript_md, encoding="utf-8")

            self.memory.finish_lecture(
                act.lecture_id,
                duration_s=duration_s,
                transcript_md=transcript_md,
                chunk_count=len(act.segments),
                signals=[],
                bookmarks=act.bookmarks,
                md_path=str(md_path),
            )
            should_wrap = (self.get_settings()["auto_wrap_up"] if wrap_up is None else bool(wrap_up)) and len(act.segments) > 0
            summary = {
                "lecture_id": act.lecture_id,
                "course_code": act.course_code,
                "title": act.title,
                "audio_source": act.audio_source,
                "duration_s": duration_s,
                "duration_mmss": format_mmss(duration_s),
                "chunk_count": len(act.segments),
                "bookmark_count": len(act.bookmarks),
                "bookmarks": list(act.bookmarks),
                "transcript_md": transcript_md,
                "md_path": str(md_path),
                "should_wrap_up": should_wrap,
            }

        self.bus.publish(EventType.AUDIO_LEVEL, level=0.0, mode="idle")
        self.bus.publish(
            EventType.LECTURE_STOPPED,
            lecture_id=summary["lecture_id"],
            course_code=summary["course_code"],
            title=summary["title"],
            duration_s=duration_s,
            duration_mmss=summary["duration_mmss"],
            chunk_count=summary["chunk_count"],
            bookmark_count=summary["bookmark_count"],
            md_path=summary["md_path"],
        )
        self.bus.publish(EventType.STATE_CHANGED, state="idle", tool="", reason="Lecture recording stopped")
        self.bus.publish(EventType.MEMORY_UPDATED, table="lectures")
        return summary

    def cancel_lecture(self, lecture_id: str) -> str:
        """Stop active recording and remove the lecture row (used by Undo)."""
        with self._lock:
            is_cur = self._active is not None and self._active.lecture_id == lecture_id
            worker = self._worker if is_cur else None
            if is_cur:
                self._stop_ev.set()
        if worker is not None and worker.is_alive():
            worker.join(timeout=6.0)
        with self._lock:
            if self._active is not None and self._active.lecture_id == lecture_id:
                self._active = None
                self._worker = None
        self.memory.delete_lecture(lecture_id)
        self.bus.publish(EventType.AUDIO_LEVEL, level=0.0, mode="idle")
        self.bus.publish(EventType.STATE_CHANGED, state="idle", tool="", reason="Lecture cancelled")
        self.bus.publish(EventType.MEMORY_UPDATED, table="lectures")
        return f"Stopped and discarded lecture session '{lecture_id}'."

    # -- Voice Command (press hotkey once -> speak -> Silero VAD auto-stops) -
    def prewarm_speech_async(self) -> None:
        """Warm up local Parakeet & Silero VAD on a background thread so voice hotkey is instant."""
        def _warm() -> None:
            try:
                self.speech.ensure_loaded()
            except Exception as exc:
                log.debug("Background Parakeet prewarm skipped: %s", exc)

        threading.Thread(target=_warm, name="unimate-stt-prewarm", daemon=True).start()

    def start_voice_command(self, on_transcript: Callable[[str], None], *, note: str = "") -> bool:
        with self._lock:
            if self._voice_active:
                return False
            if self._active is not None and self._active.audio_source in ("mic", "both"):
                return False
            self._voice_active = True
            self._voice_stop_ev.clear()
            mic_name = self.get_settings()["mic_device_name"]
            already_ready = self.speech.is_loaded

        status = "Listening..." if already_ready else "Loading voice..."
        self.bus.publish(EventType.VOICE_STATE, active=True, ready=already_ready, status=status, transcript="", note=note)
        self.bus.publish(EventType.STATE_CHANGED, state="listening" if already_ready else "thinking", tool="", reason=status)
        self._voice_thread = threading.Thread(
            target=self._voice_worker,
            args=(mic_name, on_transcript),
            name="unimate-voice-ask",
            daemon=True,
        )
        self._voice_thread.start()
        return True

    def stop_voice_command(self) -> None:
        self._voice_stop_ev.set()

    def _voice_worker(
        self,
        mic_name: str,
        on_transcript: Callable[[str], None],
        *,
        start_timeout_s: float = 10.0,
        max_speech_s: float = 25.0,
        end_silence_s: float = 1.05,
    ) -> None:
        vq: queue.Queue[tuple[str, np.ndarray]] = queue.Queue(maxsize=1000)
        mc: Optional[MicCapture] = None
        segments: list[np.ndarray] = []
        raw_speech: list[np.ndarray] = []
        pre_roll: deque[np.ndarray] = deque(maxlen=12)  # ~384 ms lead-in
        speech_started = False
        speech_t0 = 0.0
        manual_stop = False

        try:
            was_loaded = self.speech.is_loaded
            self.speech.ensure_loaded()
            if self._voice_stop_ev.is_set():
                return
            vad = self.speech.build_vad(threshold=0.45, min_silence_s=end_silence_s, max_utterance_s=max_speech_s)
            mc = MicCapture(resolve_mic_device(mic_name), vq, tag="mic")
            mc.start()
            if not was_loaded:
                self.bus.publish(EventType.VOICE_STATE, active=True, ready=True, status="Listening...", transcript="")
                self.bus.publish(EventType.STATE_CHANGED, state="listening", tool="", reason="Listening...")

            listen_t0 = time.monotonic()
            last_rms = 0.0
            peak_rms = 0.0
            while True:
                now_m = time.monotonic()
                if self._voice_stop_ev.is_set():
                    manual_stop = True
                    break
                if not speech_started and (now_m - listen_t0) >= start_timeout_s:
                    break
                if speech_started and (now_m - speech_t0) >= max_speech_s:
                    break

                try:
                    _, fr = vq.get(timeout=0.05)
                except queue.Empty:
                    continue

                rms = float(np.sqrt(np.mean(fr * fr))) if len(fr) else 0.0
                if rms > peak_rms:
                    peak_rms = rms
                if now_m - last_rms >= 0.06:
                    last_rms = now_m
                    self.bus.publish(EventType.AUDIO_LEVEL, level=peak_rms, mode="voice")
                    peak_rms = 0.0

                vad.accept_waveform(fr)
                if vad.is_speech_detected():
                    if not speech_started:
                        speech_started = True
                        speech_t0 = now_m
                        raw_speech.extend(pre_roll)
                        pre_roll.clear()
                    raw_speech.append(fr)
                elif speech_started:
                    raw_speech.append(fr)
                else:
                    pre_roll.append(fr)

                if not vad.empty():
                    while not vad.empty():
                        seg = np.asarray(vad.front.samples, dtype=np.float32).copy()
                        vad.pop()
                        if len(seg) > 0:
                            segments.append(seg)
                    break

            if not segments and (speech_started or manual_stop):
                while True:
                    try:
                        _, fr = vq.get_nowait()
                        vad.accept_waveform(fr)
                        if speech_started:
                            raw_speech.append(fr)
                    except queue.Empty:
                        break
                vad.flush()
                while not vad.empty():
                    seg = np.asarray(vad.front.samples, dtype=np.float32).copy()
                    vad.pop()
                    if len(seg) > 0:
                        segments.append(seg)
        except Exception as exc:
            log.exception("Voice ask error")
            self.bus.publish(EventType.VOICE_STATE, active=False, ready=False, status="", transcript="")
            self.bus.publish(EventType.RUN_ERROR, run_id="voice", error=f"Microphone error: {exc}")
            self.bus.publish(EventType.STATE_CHANGED, state="error", tool="", reason="Mic error")
            return
        finally:
            if mc is not None:
                mc.close()
            self.bus.publish(EventType.AUDIO_LEVEL, level=0.0, mode="idle")
            with self._lock:
                self._voice_active = False

        if segments:
            audio = np.concatenate(segments)
        elif raw_speech:
            audio = np.concatenate(raw_speech)
        else:
            fallback_state = "listening" if self.is_recording else "idle"
            self.bus.publish(EventType.VOICE_STATE, active=False, ready=False, status="", transcript="")
            self.bus.publish(EventType.STATE_CHANGED, state=fallback_state, tool="", reason="Idle")
            return

        self.bus.publish(EventType.STATE_CHANGED, state="thinking", tool="", reason="Transcribing...")
        if self.voice_audio_filter is not None:
            try:
                audio = self.voice_audio_filter(audio)
            except Exception as exc:
                log.warning("Voice audio filter skipped: %s", exc)
        text = self.speech.transcribe(audio)
        self.bus.publish(EventType.VOICE_STATE, active=False, ready=False, status="", transcript=text)
        if text:
            on_transcript(text)
        else:
            fallback_state = "listening" if self.is_recording else "idle"
            self.bus.publish(EventType.STATE_CHANGED, state=fallback_state, tool="", reason="Idle")
            self.bus.publish(
                EventType.BUBBLE_NOTICE,
                tag="",
                title="Didn't catch that",
                body="Try pressing Ctrl+Alt+U again.",
                auto_hide_ms=2200,
                approval_id="",
                approve_label="",
            )

    def shutdown(self) -> None:
        self._voice_stop_ev.set()
        if self.is_recording:
            try:
                self.stop_lecture(wrap_up=False)
            except Exception:
                pass
