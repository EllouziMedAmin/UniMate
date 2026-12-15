"""Student profile & hub preferences (SPEC-04 §3), stored in the existing ``preferences`` table.

``student_profile`` is the single source of truth for the study window and block length: the
planner (``core/planner.py``) and ``calendar_find_free_slots`` both read it from here.
"""

from __future__ import annotations

import re
from typing import Any

from .memory import MemoryStore

PREF_PROFILE = "student_profile"
PREF_ASSIST = "assist_mode"
PREF_GTCRN = "gtcrn_denoise"
PREF_GRAB = "voice_grab_selection"
LEGACY_STUDY_PREFS = "study_prefs"  # planner's older home for the study window

ASSIST_MODES = {
    "do_then_teach": "Execute + Socratic",
    "socratic": "Socratic Only",
    "direct": "Direct Execute",
}
MAJORS = ("", "DSC", "SWE", "IT", "ENG", "Other")
CITATION_STYLES = ("APA", "IEEE", "Harvard", "MLA", "Chicago")

DEFAULT_PROFILE: dict[str, Any] = {
    "major": "",
    "citation_style": "APA",
    "languages": [],
    "study_window_start": "09:00",
    "study_window_end": "19:00",
    "preferred_block_minutes": 60,
    "voice_sample_paths": [],
    "weak_topics": [],
}
# profile key -> planner preference key it replaces
PLANNER_KEYS = {"study_window_start": "study_start", "study_window_end": "study_end",
                "preferred_block_minutes": "block_minutes"}


def _hhmm(value: Any) -> str:
    m = re.match(r"^(\d{1,2}):(\d{2})$", str(value).strip())
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
        raise ValueError("Use HH:MM, e.g. 19:00")
    return f"{int(m.group(1)):02d}:{m.group(2)}"


def _list(value: Any) -> list[str]:
    items = value if isinstance(value, list) else re.split(r"[,\n]+", str(value or ""))
    return [str(x).strip() for x in items if str(x).strip()]


def get_profile(memory: MemoryStore) -> dict[str, Any]:
    stored = dict(memory.get_pref(PREF_PROFILE, {}) or {})
    legacy = dict(memory.get_pref(LEGACY_STUDY_PREFS, {}) or {})
    out = dict(DEFAULT_PROFILE)
    for key in DEFAULT_PROFILE:
        if key in stored:
            out[key] = stored[key]
        elif key in PLANNER_KEYS and PLANNER_KEYS[key] in legacy:
            out[key] = legacy[PLANNER_KEYS[key]]
    return out


def update_profile(memory: MemoryStore, **changes: Any) -> dict[str, Any]:
    """Validate and save some profile fields. Returns the full profile. Raises ValueError on bad input."""
    clean: dict[str, Any] = {}
    for key, value in changes.items():
        if key not in DEFAULT_PROFILE:
            raise ValueError(f"Unknown profile field '{key}'.")
        if key in ("study_window_start", "study_window_end"):
            clean[key] = _hhmm(value)
        elif key == "preferred_block_minutes":
            clean[key] = max(30, min(180, int(value)))
        elif key in ("languages", "voice_sample_paths", "weak_topics"):
            clean[key] = _list(value)
        else:
            clean[key] = str(value or "").strip()[:40]
    merged = {**get_profile(memory), **clean}
    if merged["study_window_start"] >= merged["study_window_end"]:
        raise ValueError("Study window must end after it starts.")
    memory.set_pref(PREF_PROFILE, merged)
    return merged


def get_assist_mode(memory: MemoryStore) -> str:
    mode = str(memory.get_pref(PREF_ASSIST, "do_then_teach") or "do_then_teach")
    return mode if mode in ASSIST_MODES else "do_then_teach"


def set_assist_mode(memory: MemoryStore, mode: str) -> str:
    if mode not in ASSIST_MODES:
        raise ValueError(f"assist_mode must be one of {', '.join(ASSIST_MODES)}")
    memory.set_pref(PREF_ASSIST, mode)
    return mode


def get_flag(memory: MemoryStore, key: str, default: bool = True) -> bool:
    return bool(memory.get_pref(key, default))


def set_flag(memory: MemoryStore, key: str, value: bool) -> None:
    if key not in (PREF_GTCRN, PREF_GRAB):
        raise ValueError(f"Unknown flag '{key}'.")
    memory.set_pref(key, bool(value))
