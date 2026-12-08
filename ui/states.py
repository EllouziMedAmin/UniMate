"""Shared state enums, palettes, and metadata for the UniMate 2D mascot."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class MascotState(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    WORKING = "working"
    NEEDS_APPROVAL = "needs_approval"
    HAPPY = "happy"
    ERROR = "error"
    SLEEPING = "sleeping"


TOOL_BADGES: dict[str, tuple[str, str, str]] = {
    # key: (short_glyph, label, accent_hex)
    "moodle": ("M", "Moodle", "#f59e0b"),
    "calendar": ("C", "Calendar", "#38bdf8"),
    "email": ("@", "Gmail", "#f87171"),
    "notes": ("N", "Notes", "#a78bfa"),
    "snip": ("S", "Snip", "#34d399"),
    "search": ("?", "Search", "#e4e4e7"),
}


@dataclass(frozen=True)
class MascotTheme:
    key: str
    label: str
    body_top: str
    body_mid: str
    body_bot: str
    body_rim: str
    wing_top: str
    wing_bot: str
    visor_top: str
    visor_bot: str
    visor_rim: str
    eye_core: str
    eye_glow: str
    accent: str
    blush: str
    cap_fill: str
    cap_trim: str


THEMES: dict[str, MascotTheme] = {
    "obsidian": MascotTheme(
        key="obsidian",
        label="Obsidian",
        body_top="#2a2d38",
        body_mid="#14161c",
        body_bot="#0a0b0e",
        body_rim="#d4d4dc",
        wing_top="#282b36",
        wing_bot="#101217",
        visor_top="#090a0e",
        visor_bot="#040507",
        visor_rim="#525666",
        eye_core="#f6f9ff",
        eye_glow="#93c5fd",
        accent="#e4e4e7",
        blush="#f472b6",
        cap_fill="#181a22",
        cap_trim="#d4d4d8",
    ),
    "pearl": MascotTheme(
        key="pearl",
        label="Pearl",
        body_top="#ffffff",
        body_mid="#eceef4",
        body_bot="#cfd4e0",
        body_rim="#ffffff",
        wing_top="#f7f8fb",
        wing_bot="#c8cddb",
        visor_top="#11131a",
        visor_bot="#06070b",
        visor_rim="#9ca3af",
        eye_core="#f0f9ff",
        eye_glow="#38bdf8",
        accent="#38bdf8",
        blush="#fb7185",
        cap_fill="#1f2330",
        cap_trim="#fbbf24",
    ),
    "indigo": MascotTheme(
        key="indigo",
        label="Indigo",
        body_top="#313961",
        body_mid="#191e36",
        body_bot="#0d1020",
        body_rim="#c7d2fe",
        wing_top="#2d3459",
        wing_bot="#13172b",
        visor_top="#070914",
        visor_bot="#03040a",
        visor_rim="#6366f1",
        eye_core="#f5f3ff",
        eye_glow="#a78bfa",
        accent="#a78bfa",
        blush="#f472b6",
        cap_fill="#1e1b4b",
        cap_trim="#c4b5fd",
    ),
}


STATE_LABELS: dict[MascotState, str] = {
    MascotState.IDLE: "Idle",
    MascotState.LISTENING: "Listening",
    MascotState.THINKING: "Thinking",
    MascotState.WORKING: "Working",
    MascotState.NEEDS_APPROVAL: "Approval",
    MascotState.HAPPY: "Happy",
    MascotState.ERROR: "Alert",
    MascotState.SLEEPING: "Sleep",
}
