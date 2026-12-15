"""Windows desktop window tracking, clipboard helpers, and active-window paste for dictation & form fill."""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import time
from ctypes import wintypes
from typing import Optional

log = logging.getLogger(__name__)

_CF_UNICODETEXT = 13
_GMEM_MOVEABLE = 0x0002
_VK_CONTROL = 0x11
_VK_V = 0x56
_KEYEVENTF_KEYUP = 0x0002
_SW_RESTORE = 9


def get_foreground_window_info() -> tuple[int, str, bool]:
    """Return ``(hwnd, window_title, is_self_process)`` for the current foreground window."""
    if sys.platform != "win32":
        return 0, "", False
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        fg = user32.GetForegroundWindow()
        if not fg:
            return 0, "", False
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(fg, ctypes.byref(pid))
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(fg, buf, 256)
        return int(fg), str(buf.value or "").strip(), int(pid.value) == os.getpid()
    except Exception as exc:
        log.debug("get_foreground_window_info failed: %s", exc)
        return 0, "", False


def get_window_title(hwnd: int) -> str:
    if sys.platform != "win32" or not hwnd:
        return ""
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        if not user32.IsWindow(wintypes.HWND(hwnd)):
            return ""
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(wintypes.HWND(hwnd), buf, 256)
        return str(buf.value or "").strip()
    except Exception:
        return ""


def _read_clipboard_text(user32: Any, kernel32: Any) -> Optional[str]:
    for _ in range(5):
        if user32.OpenClipboard(None):
            break
        time.sleep(0.015)
    else:
        return None
    try:
        if not user32.IsClipboardFormatAvailable(_CF_UNICODETEXT):
            return None
        handle = user32.GetClipboardData(_CF_UNICODETEXT)
        if not handle:
            return None
        ptr = kernel32.GlobalLock(handle)
        if not ptr:
            return None
        try:
            return ctypes.wstring_at(ptr)
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


def _write_clipboard_text(user32: Any, kernel32: Any, text: str) -> bool:
    for _ in range(6):
        if user32.OpenClipboard(None):
            break
        time.sleep(0.015)
    else:
        return False
    try:
        user32.EmptyClipboard()
        encoded = (text + "\0").encode("utf-16-le")
        hglobal = kernel32.GlobalAlloc(_GMEM_MOVEABLE, len(encoded))
        if not hglobal:
            return False
        ptr = kernel32.GlobalLock(hglobal)
        if not ptr:
            return False
        try:
            ctypes.memmove(ptr, encoded, len(encoded))
        finally:
            kernel32.GlobalUnlock(hglobal)
        if not user32.SetClipboardData(_CF_UNICODETEXT, hglobal):
            return False
        return True
    finally:
        user32.CloseClipboard()


def copy_text_to_clipboard(text: str) -> bool:
    """Copy plain UTF-16 text to the Windows clipboard."""
    if sys.platform != "win32":
        return False
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.GetClipboardData.restype = ctypes.c_void_p
    user32.GetClipboardData.argtypes = [wintypes.UINT]
    user32.SetClipboardData.restype = ctypes.c_void_p
    user32.SetClipboardData.argtypes = [wintypes.UINT, ctypes.c_void_p]
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = ctypes.c_void_p
    return _write_clipboard_text(user32, kernel32, text or "")


def _focus_window(user32: Any, kernel32: Any, hwnd: int) -> tuple[bool, str]:
    h = wintypes.HWND(hwnd)
    if not hwnd or not user32.IsWindow(h):
        return False, "Target window is no longer open."
    pid = wintypes.DWORD()
    target_tid = user32.GetWindowThreadProcessId(h, ctypes.byref(pid))
    if int(pid.value) == os.getpid():
        return False, "Refusing to paste into UniMate itself; click the target input field first."

    if user32.IsIconic(h):
        user32.ShowWindow(h, _SW_RESTORE)

    cur_tid = kernel32.GetCurrentThreadId()
    fg = user32.GetForegroundWindow()
    fg_tid = user32.GetWindowThreadProcessId(fg, None) if fg else 0

    attached_fg = False
    attached_tgt = False
    try:
        if fg_tid and fg_tid != cur_tid:
            attached_fg = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
        if target_tid and target_tid != cur_tid:
            attached_tgt = bool(user32.AttachThreadInput(cur_tid, target_tid, True))
        user32.BringWindowToTop(h)
        user32.SetForegroundWindow(h)
    finally:
        if attached_tgt:
            user32.AttachThreadInput(cur_tid, target_tid, False)
        if attached_fg:
            user32.AttachThreadInput(cur_tid, fg_tid, False)

    title = get_window_title(hwnd) or "target window"
    return True, title


def paste_text_to_window(
    text: str,
    *,
    target_hwnd: int = 0,
    restore_clipboard: bool = True,
) -> tuple[bool, str]:
    """Place ``text`` in clipboard, focus ``target_hwnd`` (if external), and send Ctrl+V."""
    if sys.platform != "win32":
        return False, "Direct window paste is only supported on Windows."
    clean = str(text or "")
    if not clean:
        return False, "Nothing to paste."

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.GetClipboardData.restype = ctypes.c_void_p
    user32.GetClipboardData.argtypes = [wintypes.UINT]
    user32.SetClipboardData.restype = ctypes.c_void_p
    user32.SetClipboardData.argtypes = [wintypes.UINT, ctypes.c_void_p]
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = ctypes.c_void_p

    hwnd = int(target_hwnd or 0)
    if not hwnd:
        fg_hwnd, _fg_title, is_self = get_foreground_window_info()
        if fg_hwnd and not is_self:
            hwnd = fg_hwnd
    if not hwnd:
        return False, "No external target window detected. Click an input field in your browser/app first."

    prev_clip = _read_clipboard_text(user32, kernel32) if restore_clipboard else None
    if not _write_clipboard_text(user32, kernel32, clean):
        return False, "Could not write text to the Windows clipboard."

    ok_focus, focus_info = _focus_window(user32, kernel32, hwnd)
    if not ok_focus:
        if prev_clip is not None:
            _write_clipboard_text(user32, kernel32, prev_clip)
        return False, focus_info

    time.sleep(0.08)
    user32.keybd_event(_VK_CONTROL, 0, 0, 0)
    user32.keybd_event(_VK_V, 0, 0, 0)
    time.sleep(0.02)
    user32.keybd_event(_VK_V, 0, _KEYEVENTF_KEYUP, 0)
    user32.keybd_event(_VK_CONTROL, 0, _KEYEVENTF_KEYUP, 0)
    time.sleep(0.18)

    if prev_clip is not None:
        _write_clipboard_text(user32, kernel32, prev_clip)
    return True, focus_info
