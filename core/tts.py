"""Gemini API neural Text-to-Speech engine with model cooldown failover and Windows SAPI fallback."""

from __future__ import annotations

import io
import logging
import queue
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
        if m.group(2) is not None and _CURRENCY_RE.match(expr.strip()):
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
    """High-quality Gemini API TTS with silent model cooldowns, barge-in stop, and SAPI fallback."""

    def __init__(
        self,
        *,
        api_key: str = "",
        default_voice: str = "Kore",
        models: tuple[str, ...] = GEMINI_TTS_MODELS,
        client_factory: Optional[Callable[[str], Any]] = None,
        play_fn: Optional[Callable[[np.ndarray, int, threading.Event], None]] = None,
        sapi_fn: Optional[Callable[[str, threading.Event], bool]] = None,
        on_state_change: Optional[Callable[[bool], None]] = None,
    ) -> None:
        self._api_key = (api_key or "").strip()
        self.default_voice = default_voice if default_voice in GEMINI_TTS_VOICES else "Kore"
        self._models = tuple(models)
        self._client_factory = client_factory
        self._play_fn = play_fn
        self._sapi_fn = sapi_fn
        self._on_state_change = on_state_change

        self._lock = threading.RLock()
        self._cooldowns: dict[str, float] = {}
        self._gen = 0
        self._stop_ev = threading.Event()
        self._speaking = False
        self._client: Any = None
        self._worker: Optional[threading.Thread] = None

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._speaking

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

    def _set_speaking(self, speaking: bool) -> None:
        with self._lock:
            changed = self._speaking != speaking
            self._speaking = speaking
        if changed and self._on_state_change is not None:
            try:
                self._on_state_change(speaking)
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

    def _play_stream(self, spoken: str, *, voice: Optional[str], stop_ev: threading.Event) -> bool:
        if self._play_fn is not None:
            got_any = False
            for samples, rate, _model in self.synthesize_stream(spoken, voice=voice, stop_ev=stop_ev):
                if stop_ev.is_set():
                    return False
                got_any = True
                self._play_fn(samples, rate, stop_ev)
            return got_any and not stop_ev.is_set()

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
        sample_rate = 24000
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
                if stop_ev.is_set():
                    stream.abort()
                    return False
                stream.write(c.reshape(-1, 1))
            if not eof:
                while not stop_ev.is_set():
                    try:
                        item = q.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    if item is None:
                        break
                    chunk, _r = item
                    stream.write(chunk.reshape(-1, 1))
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
                    if stop_ev.is_set():
                        sp.Speak("", 1 | 2)
                        return False
                return True
            finally:
                pythoncom.CoUninitialize()
        except Exception as exc:
            log.warning("Windows SAPI TTS fallback failed: %s", exc)
            return False

    def speak_async(
        self,
        raw_text: str,
        *,
        voice: Optional[str] = None,
        on_done: Optional[Callable[[bool], None]] = None,
    ) -> bool:
        """Sanitize and speak ``raw_text`` asynchronously; returns False if nothing speakable."""
        spoken = sanitize_text_for_speech(raw_text)
        if not spoken:
            return False

        with self._lock:
            self._gen += 1
            my_gen = self._gen
            self._stop_ev.set()
            my_stop = threading.Event()
            self._stop_ev = my_stop

        def _run() -> None:
            ok = False
            self._set_speaking(True)
            try:
                if my_stop.is_set():
                    return
                try:
                    ok = self._play_stream(spoken, voice=voice, stop_ev=my_stop)
                except Exception as exc:
                    if not my_stop.is_set():
                        log.info("Gemini TTS unavailable (%s); using local Windows SAPI fallback.", exc)
                        ok = self._speak_sapi_fallback(spoken, my_stop)
            finally:
                with self._lock:
                    if my_gen == self._gen:
                        self._set_speaking(False)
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
        self._set_speaking(False)
