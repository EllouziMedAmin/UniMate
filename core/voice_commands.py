"""CPU-only voice commands (SPEC-04 HP-1/HP-2), Eloquent-style pipeline.

- ``EloquentCpuPipeline``: optional GTCRN noise reduction (sherpa-onnx, CPU) in front of the
  existing Parakeet TDT INT8 recogniser, which already runs with ``provider="cpu"``.
- ``capture_selection_windows``: grabs the text highlighted in the app that has focus by sending
  Ctrl+C, then puts the previous clipboard back. Returns "" off Windows, when UniMate itself has
  focus, or when nothing is selected.
- ``format_voice_prompt``: joins the spoken request with the selected text.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
GTCRN_NAMES = ("gtcrn_simple.onnx", "gtcrn.onnx")
MAX_SELECTION_CHARS = 4000


def find_gtcrn_model(root_dir: Path, custom_dir: str = "") -> Optional[Path]:
    """Look for an Eloquent/sherpa-onnx GTCRN denoiser model in the usual model folders."""
    roots = [Path(custom_dir)] if custom_dir.strip() else []
    roots += [Path(root_dir) / "models", Path(root_dir) / "models" / "gtcrn", Path(root_dir).parent / "Eloquent" / "models"]
    for base in roots:
        for name in GTCRN_NAMES:
            cand = base / name
            if cand.is_file():
                return cand
    return None


def format_voice_prompt(transcript: str, selected_text: str = "") -> str:
    text = (transcript or "").strip()
    sel = (selected_text or "").strip()
    if not sel:
        return text
    if len(sel) > MAX_SELECTION_CHARS:
        sel = sel[:MAX_SELECTION_CHARS] + "\n[...selection cut...]"
    return f"{text}\n\n[Selected Context]\n{sel}"


class EloquentCpuPipeline:
    """GTCRN (optional) + Parakeet INT8, strictly on CPU."""

    def __init__(self, engine: Any, *, root_dir: Path, models_dir: str = "",
                 enabled: Callable[[], bool] = lambda: True, threads: int = 1) -> None:
        self.engine = engine
        self.model_path = find_gtcrn_model(root_dir, models_dir)
        self._enabled = enabled
        self._threads = max(1, int(threads))
        self._denoiser = None
        self._lock = threading.Lock()

    @property
    def denoiser_available(self) -> bool:
        return self.model_path is not None

    def _load(self):
        if self._denoiser is None:
            with self._lock:
                if self._denoiser is None:
                    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
                    import sherpa_onnx  # type: ignore[import-untyped]

                    cfg = sherpa_onnx.OfflineSpeechDenoiserConfig(
                        model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                            gtcrn=sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(model=str(self.model_path)),
                            num_threads=self._threads, provider="cpu"))
                    self._denoiser = sherpa_onnx.OfflineSpeechDenoiser(cfg)
        return self._denoiser

    def denoise(self, samples: np.ndarray) -> np.ndarray:
        """Return denoised 16 kHz audio, or the input unchanged if no model / disabled / failure."""
        pcm = np.ascontiguousarray(samples, dtype=np.float32).ravel()
        if not self.denoiser_available or not self._enabled() or len(pcm) == 0:
            return pcm
        try:
            out = self._load().run(pcm, SAMPLE_RATE)
            res = np.asarray(out.samples, dtype=np.float32)
            if int(out.sample_rate) != SAMPLE_RATE and len(res):
                idx = np.linspace(0, len(res) - 1, int(len(res) * SAMPLE_RATE / int(out.sample_rate)))
                res = np.interp(idx, np.arange(len(res)), res).astype(np.float32)
            return res
        except Exception as exc:  # never lose the user's command because of the denoiser
            log.warning("GTCRN denoise skipped: %s", exc)
            return pcm

    def transcribe(self, samples: np.ndarray) -> str:
        return self.engine.transcribe(self.denoise(samples))


# -- Windows selection capture ----------------------------------------------------------

_SKIP_FORMATS = {2, 3, 9, 14}  # CF_BITMAP, CF_METAFILEPICT, CF_PALETTE, CF_ENHMETAFILE (GDI handles)


def _skip_format(fmt: int) -> bool:
    return fmt in _SKIP_FORMATS or 0x0080 <= fmt <= 0x03FF  # owner-display, private, GDI-object ranges


def capture_selection_windows(timeout_ms: int = 400) -> str:
    """Copy the current selection of the focused app and restore the clipboard afterwards."""
    return capture_selection_detail(timeout_ms)[0]


def capture_selection_detail(timeout_ms: int = 400) -> tuple[str, str, str]:
    """Like ``capture_selection_windows`` but also returns (reason, foreground window title).

    reason: "ok", "not_windows", "no_window", "unimate_focused", "nothing_selected", "empty", "error".
    """
    if sys.platform != "win32":
        return "", "not_windows", ""
    try:
        text, reason, title = _capture_selection_win32(timeout_ms)
    except Exception as exc:
        log.warning("Selection capture failed: %s", exc)
        return "", "error", ""
    log.info("Selection capture from %r: %s (%d chars)", title[:60], reason, len(text))
    return text, reason, title


def _capture_selection_win32(timeout_ms: int) -> tuple[str, str, str]:
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.GetClipboardData.restype = ctypes.c_void_p
    user32.GetClipboardData.argtypes = [wintypes.UINT]
    user32.SetClipboardData.restype = ctypes.c_void_p
    user32.SetClipboardData.argtypes = [wintypes.UINT, ctypes.c_void_p]
    user32.EnumClipboardFormats.argtypes = [wintypes.UINT]
    user32.EnumClipboardFormats.restype = wintypes.UINT
    user32.GetClipboardSequenceNumber.restype = wintypes.DWORD
    kernel32.GlobalSize.argtypes = [ctypes.c_void_p]
    kernel32.GlobalSize.restype = ctypes.c_size_t
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = ctypes.c_void_p

    fg = user32.GetForegroundWindow()
    if not fg:
        return "", "no_window", ""
    tbuf = ctypes.create_unicode_buffer(256)
    user32.GetWindowTextW(fg, tbuf, 256)
    title = tbuf.value
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(fg, ctypes.byref(pid))
    if pid.value == os.getpid():
        return "", "unimate_focused", title  # UniMate itself has focus: nothing to grab

    def open_clip() -> bool:
        for _ in range(10):
            if user32.OpenClipboard(None):
                return True
            time.sleep(0.01)
        return False

    def snapshot() -> list[tuple[int, bytes]]:
        saved: list[tuple[int, bytes]] = []
        if not open_clip():
            return saved
        try:
            fmt = user32.EnumClipboardFormats(0)
            while fmt:
                if not _skip_format(fmt):
                    h = user32.GetClipboardData(fmt)
                    if h:
                        size = kernel32.GlobalSize(h)
                        ptr = kernel32.GlobalLock(h)
                        if ptr and size:
                            saved.append((fmt, ctypes.string_at(ptr, size)))
                        if ptr:
                            kernel32.GlobalUnlock(h)
                fmt = user32.EnumClipboardFormats(fmt)
        finally:
            user32.CloseClipboard()
        return saved

    def restore(saved: list[tuple[int, bytes]]) -> None:
        if not open_clip():
            return
        try:
            user32.EmptyClipboard()
            for fmt, data in saved:
                h = kernel32.GlobalAlloc(0x0002, len(data))  # GMEM_MOVEABLE
                ptr = kernel32.GlobalLock(h) if h else None
                if not ptr:
                    continue
                ctypes.memmove(ptr, data, len(data))
                kernel32.GlobalUnlock(h)
                user32.SetClipboardData(fmt, h)  # the system now owns h
        finally:
            user32.CloseClipboard()

    def read_text() -> str:
        if not open_clip():
            return ""
        try:
            h = user32.GetClipboardData(13)  # CF_UNICODETEXT
            if not h:
                return ""
            ptr = kernel32.GlobalLock(h)
            try:
                return ctypes.wstring_at(ptr) if ptr else ""
            finally:
                kernel32.GlobalUnlock(h)
        finally:
            user32.CloseClipboard()

    saved = snapshot()
    seq0 = user32.GetClipboardSequenceNumber()
    keyup = 0x0002

    def send_copy() -> None:
        for vk in (0x12, 0x11, 0x10, 0x55, 0x5B, 0x5C):  # release Alt, Ctrl, Shift, U, Win still held
            user32.keybd_event(vk, 0, keyup, 0)
        user32.keybd_event(0x11, 0, 0, 0)       # Ctrl down
        user32.keybd_event(0x43, 0, 0, 0)       # C down
        user32.keybd_event(0x43, 0, keyup, 0)
        user32.keybd_event(0x11, 0, keyup, 0)

    def wait_change(ms: int) -> bool:
        end = time.monotonic() + max(50, ms) / 1000
        while time.monotonic() < end:
            if user32.GetClipboardSequenceNumber() != seq0:
                return True
            time.sleep(0.01)
        return False

    send_copy()
    changed = wait_change(timeout_ms)
    if not changed:  # slow apps (browsers, VS Code) or keys still held: try once more
        time.sleep(0.05)
        send_copy()
        changed = wait_change(timeout_ms)
    if not changed:
        return "", "nothing_selected", title  # clipboard untouched
    time.sleep(0.03)  # let the app finish writing every clipboard format
    text = read_text()
    restore(saved)
    text = text.strip()
    return text, ("ok" if text else "empty"), title
