"""Gemini API neural Text-to-Speech engine with disk replay cache, voice fillers, and barge-in stop."""

from __future__ import annotations

import hashlib
import io
import logging
import math
import os
import queue
import random
import re
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import numpy as np

from .llm import classify_llm_error

log = logging.getLogger(__name__)

GEMINI_TTS_MODELS: tuple[str, ...] = (
    "gemini-3.8-flash-lite-tts",
    "gemini-3.8-flash-tts",
    "gemini-3.1-flash-tts-preview",
    "gemini-2.5-flash-preview-tts",
)

GEMINI_TTS_VOICES: tuple[str, ...] = ("Kore", "Aoede", "Puck", "Charon", "Fenrir")

TTS_MODES: dict[str, str] = {
    "voice_only": "Voice prompts only",
    "always": "Always",
    "off": "Off",
}

TTS_THINKING_FILLERS: tuple[str, ...] = (
    "Let me check that for you.",
    "Give me just a second.",
    "On it, let me take a look.",
    "Sure, looking into that now.",
    "One moment, checking on that.",
)

_FENCED_RE = re.compile(r"```[\s\S]*?```")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_WIN_PATH_RE = re.compile(r"(?:[A-Za-z]:\\|/)[^\s`'\"<>]+")
_DISPLAY_MATH_RE = re.compile(r"\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]")
_INLINE_MATH_RE = re.compile(r"\\\((.+?)\\\)|(?<!\\)\$(?!\s)((?:\\.|[^$\n\\])+?)(?<!\s)\$")
_CURRENCY_RE = re.compile(r"^\d+(?:[.,]\d+)?(?:\s*(?:%|k|m|b|rm|usd|myr))?$", re.IGNORECASE)
_RATE_RE = re.compile(r"rate\s*=\s*(\d+)", re.IGNORECASE)

_COOLDOWN_BY_REASON = {
    "rate_limit": 75.0,
    "transient": 60.0,
    "credit": 3600.0,
    "not_found": 3600.0,
    "auth": 3600.0,
}


def tts_cache_key(spoken_text: str, voice: str) -> str:
    """Return a deterministic short hash key for cached spoken audio."""
    v = (voice or "Kore").strip() or "Kore"
    digest = hashlib.sha256(f"{v}\n{(spoken_text or '').strip()}".encode("utf-8")).hexdigest()[:20]
    return f"{v.lower()}_{digest}"


def _write_wav_atomic(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2").tobytes()
    tmp = path.with_suffix(".wav.tmp")
    with wave.open(str(tmp), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate) if sample_rate > 0 else 24000)
        wf.writeframes(pcm16)
    os.replace(tmp, path)


def _math_to_spoken(expr: str) -> str:
    s = (expr or "").strip()
    s = re.sub(r"\\frac\{([^}]*)\}\{([^}]*)\}", r"\1 over \2", s)
    s = re.sub(r"\\sqrt\{([^}]*)\}", r"square root of \1", s)
    s = re.sub(r"\\(?:text|mathrm|mathbf|mathit)\{([^}]*)\}", r"\1", s)
    for cmd, spoken in (
        (r"\times", " times "),
        (r"\cdot", " times "),
        (r"\pm", " plus or minus "),
        (r"\leq", " less than or equal to "),
        (r"\geq", " greater than or equal to "),
        (r"\neq", " not equal to "),
        (r"\approx", " approximately "),
        (r"\implies", " implies "),
        (r"\rightarrow", " to "),
        (r"\to", " to "),
        (r"\sum", "sum "),
        (r"\int", "integral "),
        (r"\alpha", "alpha"),
        (r"\beta", "beta"),
        (r"\gamma", "gamma"),
        (r"\delta", "delta"),
        (r"\theta", "theta"),
        (r"\lambda", "lambda"),
        (r"\mu", "mu"),
        (r"\sigma", "sigma"),
        (r"\pi", "pi"),
    ):
        s = s.replace(cmd, spoken)
    s = s.replace("^2", " squared").replace("^3", " cubed").replace("^", " to the power ")
    s = re.sub(r"\\[A-Za-z]+", " ", s)
    s = s.replace("{", "").replace("}", "")
    return " ".join(s.split())


def sanitize_text_for_speech(text: str, *, max_chars: int = 1200) -> str:
    """Convert Markdown, code blocks, long file paths, and LaTeX into clean spoken prose."""
    s = (text or "").strip()
    if not s:
        return ""

    s = _FENCED_RE.sub(" I have included a code snippet in chat. ", s)
    s = _MD_LINK_RE.sub(r"\1", s)

    s = _DISPLAY_MATH_RE.sub(lambda m: " " + _math_to_spoken(m.group(1) or m.group(2) or "") + " ", s)

    def _inline_sub(m: re.Match[str]) -> str:
        expr = m.group(1) if m.group(1) is not None else (m.group(2) or "")
        if m.group(2) is not None and _CURRENCY_ONLY_MATCH(expr):
            return m.group(0)
        return " " + _math_to_spoken(expr) + " "

    s = _INLINE_MATH_RE.sub(_inline_sub, s)
    s = _WIN_PATH_RE.sub(lambda m: Path(m.group(0).rstrip(".,;:)")).name, s)
    s = s.replace("`", "")
    s = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", s)
    s = re.sub(r"(?m)^\s*>\s?", "", s)
    s = re.sub(r"(?m)^\s*[-*+]\s+", "", s)
    s = re.sub(r"[*~]{1,3}|(?<!\w)_{1,3}|_{1,3}(?!\w)", "", s)
    s = " ".join(s.split())

    if len(s) > max_chars:
        clipped = s[:max_chars]
        cut = max(clipped.rfind(". "), clipped.rfind("! "), clipped.rfind("? "))
        if cut >= max_chars // 2:
            s = clipped[: cut + 1]
        else:
            s = clipped.rstrip() + "..."
    return s


def _CURRENCY_ONLY_MATCH(expr: str) -> bool:
    return bool(_CURRENCY_RE.match(expr.strip()))


def decode_pcm_audio(raw_bytes: bytes, mime_type: str = "") -> tuple[np.ndarray, int]:
    """Decode Gemini TTS audio bytes (audio/L16 PCM or WAV) into float32 numpy array + sample rate."""
    if not raw_bytes:
        return np.zeros(0, dtype=np.float32), 24000

    mt = (mime_type or "").lower()
    if "wav" in mt or raw_bytes[:4] == b"RIFF":
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            rate = int(wf.getframerate())
            channels = int(wf.getnchannels())
            frames = wf.readframes(wf.getnframes())
            pcm = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
            if channels > 1:
                pcm = pcm.reshape(-1, channels).mean(axis=1)
            return np.ascontiguousarray(pcm, dtype=np.float32), rate

    m = _RATE_RE.search(mt)
    rate = int(m.group(1)) if m else 24000
    usable = len(raw_bytes) - (len(raw_bytes) % 2)
    pcm = np.frombuffer(raw_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0
    return np.ascontiguousarray(pcm, dtype=np.float32), rate


class GeminiTTSEngine:
    """High-quality Gemini API TTS with persistent replay cache, thinking fillers, and barge-in stop."""

    def __init__(
        self,
        *,
        api_key: str = "",
        default_voice: str = "Kore",
        models: tuple[str, ...] = GEMINI_TTS_MODELS,
        cache_dir: Optional[Path | str] = None,
        max_reply_cache: int = 120,
        client_factory: Optional[Callable[[str], Any]] = None,
        play_fn: Optional[Callable[[np.ndarray, int, threading.Event], None]] = None,
        sapi_fn: Optional[Callable[[str, threading.Event], bool]] = None,
        on_state_change: Optional[Callable[[bool], None]] = None,
        on_playback_event: Optional[Callable[[bool, str, str], None]] = None,
    ) -> None:
        self._api_key = (api_key or "").strip()
        self.default_voice = default_voice if default_voice in GEMINI_TTS_VOICES else "Kore"
        self._models = tuple(models)
        self._cache_dir = Path(cache_dir) if cache_dir else None
        self._replies_dir = (self._cache_dir / "replies") if self._cache_dir is not None else None
        self._fillers_dir = (self._cache_dir / "fillers") if self._cache_dir is not None else None
        self._max_reply_cache = max(10, int(max_reply_cache))
        self._client_factory = client_factory
        self._play_fn = play_fn
        self._sapi_fn = sapi_fn
        self._on_state_change = on_state_change
        self._on_playback_event = on_playback_event

        self._lock = threading.RLock()
        self._cooldowns: dict[str, float] = {}
        self._gen = 0
        self._stop_ev = threading.Event()
        self._speaking = False
        self._current_kind = ""
        self._current_key = ""
        self._last_filler_key = ""
        self._level = 0.0
        self._level_ts = 0.0
        self._warming_voices: set[str] = set()
        self._client: Any = None
        self._worker: Optional[threading.Thread] = None

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._speaking

    @property
    def speech_level(self) -> float:
        """Current speech loudness in 0..1 (RMS of the audio being played, decays quickly when silent)."""
        with self._lock:
            if not self._speaking:
                return 0.0
            age = time.monotonic() - self._level_ts
            return float(self._level * math.exp(-age / 0.09)) if age < 0.6 else 0.0

    def _note_level(self, samples: np.ndarray) -> None:
        if len(samples) == 0:
            return
        rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float32))))
        with self._lock:
            self._level = min(1.0, rms * 5.0)
            self._level_ts = time.monotonic()

    def _write_blocks(self, stream: Any, chunk: np.ndarray, rate: int, stop_ev: threading.Event) -> bool:
        """Write PCM to the output stream in ~60 ms blocks while tracking loudness for lip-sync."""
        step = max(256, int(rate * 0.06))
        for idx in range(0, len(chunk), step):
            if stop_ev.is_set():
                return False
            block = chunk[idx : idx + step]
            self._note_level(block)
            stream.write(block.reshape(-1, 1))
        return True

    @property
    def current_kind(self) -> str:
        with self._lock:
            return self._current_kind

    @property
    def current_cache_key(self) -> str:
        with self._lock:
            return self._current_key

    def set_api_key(self, api_key: str) -> None:
        with self._lock:
            clean = (api_key or "").strip()
            if clean != self._api_key:
                self._api_key = clean
                self._client = None

    def _get_client(self) -> Any:
        with self._lock:
            if not self._api_key:
                return None
            if self._client is None:
                if self._client_factory is not None:
                    self._client = self._client_factory(self._api_key)
                else:
                    from google import genai  # type: ignore[import-untyped]

                    self._client = genai.Client(api_key=self._api_key)
            return self._client

    def _set_speaking(self, speaking: bool, *, kind: str = "", key: str = "") -> None:
        with self._lock:
            new_kind = kind if speaking else ""
            new_key = key if speaking else ""
            state_changed = (
                self._speaking != speaking
                or self._current_kind != new_kind
                or self._current_key != new_key
            )
            bool_changed = self._speaking != speaking
            self._speaking = speaking
            self._current_kind = new_kind
            self._current_key = new_key

        if bool_changed and self._on_state_change is not None:
            try:
                self._on_state_change(speaking)
            except Exception:
                pass
        if state_changed and self._on_playback_event is not None:
            try:
                self._on_playback_event(speaking, new_kind, new_key)
            except Exception:
                pass

    def _ordered_models(self) -> list[str]:
        now = time.monotonic()
        ordered: list[str] = []
        with self._lock:
            for m in self._models:
                if self._cooldowns.get(m, 0.0) <= now:
                    ordered.append(m)
            if not ordered:
                ordered = sorted(self._models, key=lambda m: self._cooldowns.get(m, 0.0))
        return ordered

    def _lookup_cached_wav(self, cache_key: str) -> Optional[Path]:
        if not cache_key:
            return None
        for d in (self._replies_dir, self._fillers_dir):
            if d is None:
                continue
            p = d / f"{cache_key}.wav"
            if p.is_file() and p.stat().st_size > 44:
                return p
        return None

    def _save_reply_cache(self, cache_key: str, samples: np.ndarray, rate: int) -> None:
        if self._replies_dir is None or not cache_key or len(samples) == 0:
            return
        try:
            target = self._replies_dir / f"{cache_key}.wav"
            _write_wav_atomic(target, samples, rate)
            files = sorted(self._replies_dir.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
            for stale in files[self._max_reply_cache :]:
                stale.unlink(missing_ok=True)
        except Exception as exc:
            log.debug("Failed writing TTS reply cache: %s", exc)

    def _play_cached_wav(self, wav_path: Path, stop_ev: threading.Event) -> bool:
        try:
            os.utime(wav_path, None)
        except Exception:
            pass
        samples, rate = decode_pcm_audio(wav_path.read_bytes(), "audio/wav")
        if len(samples) == 0 or stop_ev.is_set():
            return False

        if self._play_fn is not None:
            self._note_level(samples)
            self._play_fn(samples, rate, stop_ev)
            return not stop_ev.is_set()

        import sounddevice as sd  # type: ignore[import-untyped]

        stream = sd.OutputStream(samplerate=rate, channels=1, dtype="float32")
        stream.start()
        try:
            if not self._write_blocks(stream, samples, rate, stop_ev):
                stream.abort()
                return False
            if stop_ev.is_set():
                stream.abort()
                return False
            return True
        finally:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    def synthesize_stream(
        self,
        text: str,
        *,
        voice: Optional[str] = None,
        stop_ev: Optional[threading.Event] = None,
    ) -> Iterator[tuple[np.ndarray, int, str]]:
        """Stream decoded float32 PCM chunks in real time from Gemini TTS with model failover."""
        client = self._get_client()
        if client is None:
            raise RuntimeError("No GEMINI_API_KEY configured for Gemini TTS.")
        chosen_voice = voice if voice in GEMINI_TTS_VOICES else self.default_voice
        from google.genai import types  # type: ignore[import-untyped]

        tts_cfg = types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=chosen_voice)
                )
            ),
        )

        last_exc: Optional[Exception] = None
        for model in self._ordered_models():
            yielded_any = False
            carry = b""
            try:
                if hasattr(client.models, "generate_content_stream"):
                    stream = client.models.generate_content_stream(
                        model=model,
                        contents=text,
                        config=tts_cfg,
                    )
                    for chunk in stream:
                        if stop_ev is not None and stop_ev.is_set():
                            return
                        cands = getattr(chunk, "candidates", None) or []
                        for cand in cands:
                            parts = getattr(getattr(cand, "content", None), "parts", None) or []
                            for part in parts:
                                idata = getattr(part, "inline_data", None)
                                raw = getattr(idata, "data", None) if idata is not None else None
                                if not raw:
                                    continue
                                mime = str(getattr(idata, "mime_type", "") or "")
                                if "wav" in mime.lower() or raw[:4] == b"RIFF":
                                    samples, rate = decode_pcm_audio(raw, mime)
                                else:
                                    buf = carry + raw
                                    usable = len(buf) - (len(buf) % 2)
                                    carry = buf[usable:]
                                    if usable <= 0:
                                        continue
                                    samples, rate = decode_pcm_audio(buf[:usable], mime)
                                if len(samples) > 0:
                                    yielded_any = True
                                    yield samples, rate, model
                    if yielded_any:
                        return
                    raise RuntimeError(f"Empty audio stream from {model}")

                resp = client.models.generate_content(model=model, contents=text, config=tts_cfg)
                cands = getattr(resp, "candidates", None) or []
                for cand in cands:
                    parts = getattr(getattr(cand, "content", None), "parts", None) or []
                    for part in parts:
                        idata = getattr(part, "inline_data", None)
                        raw = getattr(idata, "data", None) if idata is not None else None
                        if raw:
                            mime = str(getattr(idata, "mime_type", "") or "")
                            samples, rate = decode_pcm_audio(raw, mime)
                            if len(samples) > 0:
                                yielded_any = True
                                yield samples, rate, model
                if yielded_any:
                    return
                raise RuntimeError(f"Empty audio response from {model}")
            except Exception as exc:
                last_exc = exc
                if yielded_any:
                    log.warning("[tts] %s stream interrupted mid-audio: %s", model, exc)
                    return
                reason = classify_llm_error(exc)
                cd = _COOLDOWN_BY_REASON.get(reason, 45.0)
                with self._lock:
                    self._cooldowns[model] = time.monotonic() + cd
                log.warning("[tts] %s skipped (%s, cooldown %.0fs): %s", model, reason, cd, exc)

        raise RuntimeError(f"All Gemini TTS models failed: {last_exc}")

    def synthesize(self, text: str, *, voice: Optional[str] = None) -> tuple[np.ndarray, int, str]:
        """Synthesize full speech audio via Gemini TTS models; raises if no Gemini key or all fail."""
        chunks: list[np.ndarray] = []
        used_rate = 24000
        used_model = ""
        for samples, rate, model in self.synthesize_stream(text, voice=voice):
            chunks.append(samples)
            used_rate = rate
            used_model = model
        if not chunks:
            raise RuntimeError("No audio synthesized from Gemini TTS.")
        return np.concatenate(chunks), used_rate, used_model

    def _play_stream(
        self,
        spoken: str,
        *,
        voice: Optional[str],
        stop_ev: threading.Event,
        cache_key: str = "",
        use_cache: bool = True,
    ) -> bool:
        if use_cache and cache_key:
            cached = self._lookup_cached_wav(cache_key)
            if cached is not None:
                return self._play_cached_wav(cached, stop_ev)

        collected: list[np.ndarray] = []
        sample_rate = 24000

        if self._play_fn is not None:
            got_any = False
            for samples, rate, _model in self.synthesize_stream(spoken, voice=voice, stop_ev=stop_ev):
                if stop_ev.is_set():
                    return False
                got_any = True
                sample_rate = rate
                collected.append(samples)
                self._note_level(samples)
                self._play_fn(samples, rate, stop_ev)
            ok = got_any and not stop_ev.is_set()
            if ok and use_cache and cache_key and collected:
                self._save_reply_cache(cache_key, np.concatenate(collected), sample_rate)
            return ok

        import sounddevice as sd  # type: ignore[import-untyped]

        q: queue.Queue[Any] = queue.Queue(maxsize=48)
        err_box: list[Exception] = []
        got_first = threading.Event()

        def _producer() -> None:
            try:
                for samples, rate, _model in self.synthesize_stream(spoken, voice=voice, stop_ev=stop_ev):
                    if stop_ev.is_set():
                        break
                    q.put((samples, rate))
                    got_first.set()
            except Exception as exc:
                err_box.append(exc)
            finally:
                q.put(None)
                got_first.set()

        prod = threading.Thread(target=_producer, name="unimate-tts-net", daemon=True)
        prod.start()
        got_first.wait()

        if err_box and q.empty():
            raise err_box[0]

        prebuf: list[np.ndarray] = []
        prebuf_samples = 0
        eof = False

        while not stop_ev.is_set():
            try:
                item = q.get(timeout=0.05)
            except queue.Empty:
                continue
            if item is None:
                eof = True
                break
            chunk, sample_rate = item
            prebuf.append(chunk)
            collected.append(chunk)
            prebuf_samples += len(chunk)
            if prebuf_samples >= int(sample_rate * 0.096):
                break

        if stop_ev.is_set():
            return False
        if not prebuf:
            if err_box:
                raise err_box[0]
            return False

        stream = sd.OutputStream(samplerate=sample_rate, channels=1, dtype="float32")
        stream.start()
        try:
            for c in prebuf:
                if not self._write_blocks(stream, c, sample_rate, stop_ev):
                    stream.abort()
                    return False
            if not eof:
                while not stop_ev.is_set():
                    try:
                        item = q.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    if item is None:
                        break
                    chunk, _r = item
                    collected.append(chunk)
                    if not self._write_blocks(stream, chunk, sample_rate, stop_ev):
                        break
            if stop_ev.is_set():
                stream.abort()
                return False
            if use_cache and cache_key and collected:
                self._save_reply_cache(cache_key, np.concatenate(collected), sample_rate)
            return True
        finally:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    def _speak_sapi_fallback(self, text: str, stop_ev: threading.Event) -> bool:
        if self._sapi_fn is not None:
            return self._sapi_fn(text, stop_ev)
        if sys.platform != "win32":
            return False
        try:
            import pythoncom  # type: ignore[import-untyped]
            import win32com.client  # type: ignore[import-untyped]

            pythoncom.CoInitialize()
            try:
                sp = win32com.client.Dispatch("SAPI.SpVoice")
                # 1 = SVSFlagsAsync, 2 = SVSFPurgeBeforeSpeak
                sp.Speak(text, 1 | 2)
                while not sp.WaitUntilDone(50):
                    # SAPI exposes no PCM, so drive the mascot mouth with a lively speech-like level.
                    self._note_level(np.full(8, random.uniform(0.02, 0.2), dtype=np.float32))
                    if stop_ev.is_set():
                        sp.Speak("", 1 | 2)
                        return False
                return True
            finally:
                pythoncom.CoUninitialize()
        except Exception as exc:
            log.warning("Windows SAPI TTS fallback failed: %s", exc)
            return False

    def ensure_filler_cache(
        self,
        voice: Optional[str] = None,
        *,
        phrases: tuple[str, ...] = TTS_THINKING_FILLERS,
    ) -> int:
        """Generate & persist any missing thinking-filler WAV clips for ``voice``."""
        if self._fillers_dir is None or not self._api_key:
            return 0
        chosen_voice = voice if voice in GEMINI_TTS_VOICES else self.default_voice
        self._fillers_dir.mkdir(parents=True, exist_ok=True)
        ready = 0
        for phrase in phrases:
            spoken = sanitize_text_for_speech(phrase)
            if not spoken:
                continue
            key = tts_cache_key(spoken, chosen_voice)
            wav_path = self._fillers_dir / f"{key}.wav"
            if wav_path.is_file() and wav_path.stat().st_size > 44:
                ready += 1
                continue
            try:
                samples, rate, _model = self.synthesize(spoken, voice=chosen_voice)
                if len(samples) > 0:
                    _write_wav_atomic(wav_path, samples, rate)
                    ready += 1
            except Exception as exc:
                log.debug("Stopping filler prewarm (%s): %s", chosen_voice, exc)
                break
        return ready

    def prewarm_fillers_async(self, voice: Optional[str] = None) -> None:
        """Warm the cached voice filler folder in a single background thread per voice."""
        if self._fillers_dir is None or not self._api_key:
            return
        chosen_voice = voice if voice in GEMINI_TTS_VOICES else self.default_voice
        with self._lock:
            if chosen_voice in self._warming_voices:
                return
            self._warming_voices.add(chosen_voice)

        def _warm() -> None:
            try:
                self.ensure_filler_cache(chosen_voice)
            finally:
                with self._lock:
                    self._warming_voices.discard(chosen_voice)

        threading.Thread(target=_warm, name=f"unimate-tts-fillers-{chosen_voice.lower()}", daemon=True).start()

    def play_thinking_filler_async(
        self,
        voice: Optional[str] = None,
        *,
        on_done: Optional[Callable[[bool], None]] = None,
    ) -> bool:
        """Play a pre-cached thinking voice filler immediately from disk without hitting the API."""
        if self._fillers_dir is None:
            return False
        chosen_voice = voice if voice in GEMINI_TTS_VOICES else self.default_voice
        available: list[str] = []
        for phrase in TTS_THINKING_FILLERS:
            spoken = sanitize_text_for_speech(phrase)
            if not spoken:
                continue
            key = tts_cache_key(spoken, chosen_voice)
            p = self._fillers_dir / f"{key}.wav"
            if p.is_file() and p.stat().st_size > 44:
                available.append(spoken)

        if not available:
            self.prewarm_fillers_async(chosen_voice)
            return False

        # Random pick that never repeats the previous filler (the counter used to reset every app launch,
        # so a fresh session always started with the first phrase).
        with self._lock:
            pool = [t for t in available if tts_cache_key(t, chosen_voice) != self._last_filler_key] or available
            pick = random.choice(pool)
            self._last_filler_key = tts_cache_key(pick, chosen_voice)
        return self.speak_async(
            pick,
            voice=chosen_voice,
            on_done=on_done,
            use_cache=True,
            kind="filler",
        )

    def speak_async(
        self,
        raw_text: str,
        *,
        voice: Optional[str] = None,
        on_done: Optional[Callable[[bool], None]] = None,
        use_cache: bool = True,
        kind: str = "reply",
    ) -> bool:
        """Sanitize and speak ``raw_text`` asynchronously (replaying disk cache when available)."""
        spoken = sanitize_text_for_speech(raw_text)
        if not spoken:
            return False

        chosen_voice = voice if voice in GEMINI_TTS_VOICES else self.default_voice
        cache_key = tts_cache_key(spoken, chosen_voice)

        with self._lock:
            self._gen += 1
            my_gen = self._gen
            self._stop_ev.set()
            my_stop = threading.Event()
            self._stop_ev = my_stop

        def _run() -> None:
            ok = False
            self._set_speaking(True, kind=kind, key=cache_key)
            try:
                if my_stop.is_set():
                    return
                try:
                    ok = self._play_stream(
                        spoken,
                        voice=chosen_voice,
                        stop_ev=my_stop,
                        cache_key=cache_key,
                        use_cache=use_cache,
                    )
                except Exception as exc:
                    if not my_stop.is_set():
                        log.info("Gemini TTS unavailable (%s); using local Windows SAPI fallback.", exc)
                        ok = self._speak_sapi_fallback(spoken, my_stop)
            finally:
                with self._lock:
                    if my_gen == self._gen:
                        self._set_speaking(False, kind="", key="")
                if on_done is not None:
                    try:
                        on_done(ok)
                    except Exception:
                        pass

        t = threading.Thread(target=_run, name="unimate-tts", daemon=True)
        with self._lock:
            self._worker = t
        t.start()
        return True

    def stop(self) -> None:
        """Immediately stop any active Gemini or Windows SAPI speech playback (barge-in)."""
        with self._lock:
            self._gen += 1
            self._stop_ev.set()
        try:
            import sounddevice as sd  # type: ignore[import-untyped]

            sd.stop()
        except Exception:
            pass
        self._set_speaking(False, kind="", key="")
