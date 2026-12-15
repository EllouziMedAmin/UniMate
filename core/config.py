"""Typed configuration loader for UniMate (.env + environment variables)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional fallback
    load_dotenv = None


DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-3-flash-preview",
    "openai": "gpt-4o-mini",
    "groq": "llama-3.3-70b-versatile",
    "openrouter": "google/gemini-2.5-flash",
    "ollama": "qwen2.5:7b",
}

PROVIDER_MODEL_CHAINS: dict[str, tuple[str, ...]] = {
    "gemini": (
        "gemini-3-flash-preview",
        "gemini-2.5-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash",
        "gemini-3.7-flash",
        "gemini-3.8-flash",
        "gemini-3.1-flash-lite-preview",
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash-lite",
    ),
    "groq": (
        "llama-3.3-70b-versatile",
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "llama-3.1-8b-instant",
    ),
    "openai": (
        "gpt-4o-mini",
        "gpt-4.1-mini",
        "gpt-4.1-nano",
    ),
    "openrouter": (
        "google/gemini-2.5-flash",
        "meta-llama/llama-3.3-70b-instruct:free",
    ),
    "ollama": (
        "qwen2.5:7b",
    ),
}

DEFAULT_BASE_URLS: dict[str, str] = {
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://localhost:11434/v1",
}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, *, low: int, high: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        val = int(raw.strip())
    except ValueError:
        return default
    return max(low, min(high, val))


def _env_float(name: str, default: float, *, low: float, high: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        val = float(raw.strip())
    except ValueError:
        return default
    return max(low, min(high, val))


@dataclass(frozen=True)
class UniMateConfig:
    root_dir: Path
    data_dir: Path
    db_path: Path
    provider: str = "auto"
    model: str = ""
    api_key: str = ""
    base_url: str = ""
    max_steps: int = 14
    socratic_default: bool = True
    confirm_calendar: bool = False
    temperature: float = 0.2
    request_timeout_s: float = 45.0
    auto_fallback: bool = True
    fallback_models: tuple[str, ...] = ()
    models_dir: str = ""
    stt_threads: int = 4
    hotkey_lecture: str = "ctrl+alt+l"
    hotkey_bookmark: str = "ctrl+alt+b"
    hotkey_voice: str = "ctrl+alt+u"
    hotkey_dictate: str = "ctrl+alt+d"
    hotkey_stop_tts: str = "ctrl+alt+s"
    tts_voice: str = "Kore"
    moodle_url: str = ""
    moodle_username: str = ""
    moodle_token: str = ""
    moodle_service: str = "moodle_mobile_app"
    moodle_send_self_only: bool = True
    watch_enabled: bool = True
    watch_interval_min: int = 30
    search_provider: str = "auto"
    brightdata_api_key: str = ""
    brightdata_serp_zone: str = ""
    brightdata_unlocker_zone: str = ""
    tool_tier_overrides: dict[str, str] = field(default_factory=dict)

    @property
    def active_provider(self) -> str:
        req = (self.provider or "auto").strip().lower()
        if req != "auto":
            return req
        if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
            return "gemini"
        if os.environ.get("OPENAI_API_KEY"):
            return "openai"
        if os.environ.get("GROQ_API_KEY"):
            return "groq"
        if os.environ.get("OPENROUTER_API_KEY"):
            return "openrouter"
        return "unconfigured"

    @property
    def active_model(self) -> str:
        if self.model.strip():
            return self.model.strip()
        return DEFAULT_MODELS.get(self.active_provider, "")

    def key_for_provider(self, provider: str) -> str:
        prov = (provider or "").strip().lower()
        if self.api_key.strip() and prov == self.active_provider:
            return self.api_key.strip()
        if prov == "gemini":
            return (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
        if prov == "openai":
            return (os.environ.get("OPENAI_API_KEY") or "").strip()
        if prov == "groq":
            return (os.environ.get("GROQ_API_KEY") or "").strip()
        if prov == "openrouter":
            return (os.environ.get("OPENROUTER_API_KEY") or "").strip()
        if prov == "ollama":
            return "ollama"
        return ""

    def base_url_for_provider(self, provider: str) -> str:
        prov = (provider or "").strip().lower()
        if self.base_url.strip() and prov == self.active_provider:
            return self.base_url.strip()
        if prov == "ollama":
            host = (os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
            return host if host.endswith("/v1") else f"{host}/v1"
        return DEFAULT_BASE_URLS.get(prov, "")

    @property
    def active_api_key(self) -> str:
        return self.key_for_provider(self.active_provider)

    @property
    def active_base_url(self) -> str:
        return self.base_url_for_provider(self.active_provider)


def load_config(root_dir: Path | str | None = None, *, db_path: Path | str | None = None) -> UniMateConfig:
    root = Path(root_dir) if root_dir is not None else Path(__file__).resolve().parent.parent
    env_file = root / ".env"
    if load_dotenv is not None and env_file.exists():
        load_dotenv(env_file, override=False)

    data_dir = root / "data"
    resolved_db = Path(db_path) if db_path is not None else (data_dir / "unimate.db")
    confirm_cal = _env_bool("UNIMATE_CONFIRM_CALENDAR", False)
    overrides: dict[str, str] = {}
    if confirm_cal:
        overrides["calendar_create_study_block"] = "confirm"

    return UniMateConfig(
        root_dir=root,
        data_dir=data_dir,
        db_path=resolved_db,
        provider=(os.environ.get("UNIMATE_PROVIDER") or "auto").strip().lower(),
        model=(os.environ.get("UNIMATE_MODEL") or "").strip(),
        base_url=(os.environ.get("UNIMATE_BASE_URL") or "").strip(),
        max_steps=_env_int("UNIMATE_MAX_STEPS", 14, low=1, high=24),
        socratic_default=_env_bool("UNIMATE_SOCRATIC_DEFAULT", True),
        confirm_calendar=confirm_cal,
        temperature=_env_float("UNIMATE_TEMPERATURE", 0.2, low=0.0, high=1.5),
        request_timeout_s=_env_float("UNIMATE_TIMEOUT_S", 45.0, low=3.0, high=120.0),
        auto_fallback=_env_bool("UNIMATE_AUTO_FALLBACK", True),
        fallback_models=tuple(
            m.strip() for m in (os.environ.get("UNIMATE_FALLBACK_MODELS") or "").split(",") if m.strip()
        ),
        models_dir=(os.environ.get("UNIMATE_MODELS_DIR") or "").strip(),
        stt_threads=_env_int("UNIMATE_STT_THREADS", 4, low=1, high=8),
        hotkey_lecture=(os.environ.get("UNIMATE_HOTKEY_LECTURE") or "ctrl+alt+l").strip(),
        hotkey_bookmark=(os.environ.get("UNIMATE_HOTKEY_BOOKMARK") or "ctrl+alt+b").strip(),
        hotkey_voice=(os.environ.get("UNIMATE_HOTKEY_VOICE") or "ctrl+alt+u").strip(),
        hotkey_dictate=(os.environ.get("UNIMATE_HOTKEY_DICTATE") or "ctrl+alt+d").strip(),
        hotkey_stop_tts=(os.environ.get("UNIMATE_HOTKEY_STOP_TTS") or "ctrl+alt+s").strip(),
        tts_voice=(os.environ.get("UNIMATE_TTS_VOICE") or "Kore").strip() or "Kore",
        moodle_url=(os.environ.get("MOODLE_URL") or "").strip(),
        moodle_username=(os.environ.get("MOODLE_USERNAME") or "").strip(),
        moodle_token=(os.environ.get("MOODLE_TOKEN") or "").strip(),
        moodle_service=(os.environ.get("MOODLE_SERVICE") or "moodle_mobile_app").strip(),
        moodle_send_self_only=_env_bool("UNIMATE_MOODLE_SEND_SELF_ONLY", True),
        watch_enabled=_env_bool("UNIMATE_WATCH_ENABLED", True),
        watch_interval_min=_env_int("UNIMATE_WATCH_INTERVAL_MIN", 30, low=5, high=720),
        search_provider=(os.environ.get("UNIMATE_SEARCH_PROVIDER") or "auto").strip().lower(),
        brightdata_api_key=(os.environ.get("BRIGHTDATA_API_KEY") or "").strip(),
        brightdata_serp_zone=(os.environ.get("BRIGHTDATA_SERP_ZONE") or "").strip(),
        brightdata_unlocker_zone=(os.environ.get("BRIGHTDATA_UNLOCKER_ZONE") or "").strip(),
        tool_tier_overrides=overrides,
    )
