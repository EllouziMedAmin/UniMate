"""Lightweight Windows global hotkeys via Win32 RegisterHotKey (zero extra pip deps)."""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
from ctypes import wintypes
from typing import Callable, Optional

log = logging.getLogger(__name__)

WM_HOTKEY = 0x0312
WM_QUIT = 0x0012

_MODS = {"ctrl": 0x2, "control": 0x2, "alt": 0x1, "shift": 0x4, "win": 0x8}
_KEYS = {
    "space": 0x20, "tab": 0x09, "enter": 0x0D, "return": 0x0D, "esc": 0x1B, "escape": 0x1B,
    "pause": 0x13, "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
    "home": 0x24, "end": 0x23, "pageup": 0x21, "pgup": 0x21, "pagedown": 0x22, "pgdn": 0x22,
    "insert": 0x2D, "ins": 0x2D, "delete": 0x2E, "del": 0x2E, "backspace": 0x08,
}


def parse_hotkey(text: str) -> Optional[tuple[int, int]]:
    """Parse ``'ctrl+alt+l'`` into ``(modifiers | MOD_NOREPEAT, virtual_key)`` or ``None``."""
    raw = (text or "").strip()
    if not raw:
        return None
    parts = [p.strip().lower() for p in raw.split("+") if p.strip()]
    mods, vk = 0, None
    for p in parts:
        if p in _MODS:
            mods |= _MODS[p]
        elif p in _KEYS:
            vk = _KEYS[p]
        elif len(p) == 1 and p.isalnum():
            vk = ord(p.upper())
        elif p.startswith("f") and p[1:].isdigit() and 1 <= int(p[1:]) <= 24:
            vk = 0x70 + int(p[1:]) - 1
        else:
            return None
    if vk is None or mods == 0:
        return None
    return mods | 0x4000, vk  # MOD_NOREPEAT


class GlobalHotkeyManager:
    """Registers multiple Win32 global hotkeys on one quiet background thread."""

    def __init__(self, bindings: dict[str, tuple[str, Callable[[], None]]]) -> None:
        self._bindings = dict(bindings)
        self._thread: Optional[threading.Thread] = None
        self._thread_id: Optional[int] = None
        self._ready = threading.Event()
        self.registered: dict[str, bool] = {}

    def start(self) -> dict[str, bool]:
        if sys.platform != "win32" or not self._bindings:
            return {}
        if self._thread is not None and self._thread.is_alive():
            return dict(self.registered)
        self._ready.clear()
        self._thread = threading.Thread(target=self._run, name="unimate-hotkeys", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=2.0)
        return dict(self.registered)

    def _run(self) -> None:
        u32 = ctypes.windll.user32
        k32 = ctypes.windll.kernel32
        self._thread_id = int(k32.GetCurrentThreadId())
        id_to_cb: dict[int, tuple[str, Callable[[], None]]] = {}
        active_ids: list[int] = []

        # Force message queue creation before signaling ready.
        msg = wintypes.MSG()
        u32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)

        for idx, (name, (combo, cb)) in enumerate(self._bindings.items(), start=1):
            parsed = parse_hotkey(combo)
            if parsed is None:
                self.registered[name] = False
                continue
            ok = bool(u32.RegisterHotKey(None, idx, parsed[0], parsed[1]))
            self.registered[name] = ok
            if ok:
                id_to_cb[idx] = (name, cb)
                active_ids.append(idx)
                log.info("Registered global hotkey '%s' (%s)", name, combo)
            else:
                log.warning("Could not register hotkey '%s' (%s): already in use.", name, combo)

        self._ready.set()
        if not active_ids:
            return

        try:
            while u32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == WM_HOTKEY:
                    entry = id_to_cb.get(int(msg.wParam))
                    if entry is not None:
                        name, cb = entry
                        try:
                            cb()
                        except Exception:
                            log.exception("Hotkey callback '%s' failed", name)
        finally:
            for hid in active_ids:
                try:
                    u32.UnregisterHotKey(None, hid)
                except Exception:
                    pass

    def stop(self) -> None:
        if sys.platform != "win32":
            return
        tid = self._thread_id
        if tid is not None and self._thread is not None and self._thread.is_alive():
            try:
                ctypes.windll.user32.PostThreadMessageW(tid, WM_QUIT, 0, 0)
            except Exception:
                pass
            self._thread.join(timeout=1.5)
        self._thread = None
        self._thread_id = None
