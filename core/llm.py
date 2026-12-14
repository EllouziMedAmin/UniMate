"""Unified real LLM providers + Eloquent-style dynamic multi-model/multi-provider fallback.

Automatically rotates past models or providers hitting:
- 429 / rate limit / quota exhaustion (escalating cooldown: 75s -> 900s -> 2700s)
- 402 / insufficient credit / billing exhaustion (3600s cooldown)
- 500/502/503/504 / high demand / timeout / connection drops (90s cooldown)
- 404 / deprecated / unavailable models (3600s cooldown)
- 401/403 auth errors (marks that provider bad, still falls over to another configured provider!)
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import threading
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .config import PROVIDER_MODEL_CHAINS, UniMateConfig
from .tools import ToolRegistry

log = logging.getLogger(__name__)


class LLMNotConfiguredError(RuntimeError):
    """Raised when no real LLM API key or local Ollama provider is configured."""


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMMessage:
    role: str  # "user" | "assistant" | "tool"
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str = ""
    tool_name: str = ""
    tool_payload: Optional[dict[str, Any]] = None
    images: list[tuple[bytes, str]] = field(default_factory=list)  # [(raw_bytes, mime_type)]
    raw: Any = None  # Opaque Gemini Content preserving thought signatures
    raw_model: str = ""  # Model that produced `raw`; only replayed on the same model


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw_message: Any = None
    thought: str = ""
    provider_used: str = ""
    model_used: str = ""


class LLMProvider(ABC):
    provider_id: str = "base"
    model_name: str = "unknown"

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        messages: list[LLMMessage],
        registry: ToolRegistry,
        *,
        allow_tools: bool = True,
    ) -> LLMResponse:
        raise NotImplementedError

    def display_label(self) -> str:
        return f"{self.provider_id.upper()} · {self.model_name}"


def classify_llm_error(exc: Exception) -> str:
    """Classify an API exception like Eloquent: auth | credit | rate_limit | transient | not_found | thinking | other."""
    msg = f"{type(exc).__name__}: {exc}".lower()
    if any(k in msg for k in (
        "api_key_invalid", "api key not valid", "invalid_api_key", "incorrect api key",
        "401", "403", "permission_denied", "unauthenticated", "unauthorized",
    )):
        return "auth"
    if any(k in msg for k in (
        "402", "insufficient_quota", "insufficient balance", "insufficient credit",
        "out of credits", "credit balance", "billing", "payment required", "exceeded your current quota",
    )):
        return "credit"
    if any(k in msg for k in (
        "429", "resource_exhausted", "quota", "rate limit", "rate_limit", "too many requests",
    )):
        return "rate_limit"
    if any(k in msg for k in (
        "500", "502", "503", "504", "unavailable", "deadline_exceeded",
        "timed out", "timeout", "overloaded", "high demand", "internal error",
        "internal server error", "connection error", "apiconnectionerror", "connecterror", "readtimeout",
    )):
        return "transient"
    if any(k in msg for k in (
        "404", "not_found", "is not found", "model_not_found", "does not exist",
        "no longer available", "not supported for generatecontent", "deprecated",
        "function calling is not enabled", "does not support tools",
    )):
        return "not_found"
    if "thinking" in msg and ("400" in msg or "invalid_argument" in msg):
        return "thinking"
    return "other"


def _safe_json_loads(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw or not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            try:
                parsed = json.loads(m.group(0))
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                pass
        return {}


def _thinking_config_for(types: Any, model: str) -> Any:
    """Return a model-safe ThinkingConfig matching Eloquent's compatibility table."""
    m = model.lower()
    if not hasattr(types, "ThinkingConfig"):
        return None
    if m.startswith("gemma-4"):
        return types.ThinkingConfig(thinking_level="minimal")
    if m.startswith("gemma-"):
        return None
    if m.startswith(("gemini-4", "gemini-3.8")):
        # Gen 4 & 3.8 Flash reject thinking_level='minimal'
        return types.ThinkingConfig(thinking_level="low")
    if m.startswith("gemini-3"):
        return types.ThinkingConfig(thinking_level="low")
    return None


class UnconfiguredProvider(LLMProvider):
    """Explicit placeholder that raises a clear setup error instead of faking responses."""

    def __init__(self, reason: str) -> None:
        self.provider_id = "unconfigured"
        self.model_name = "no-key"
        self.reason = reason

    def generate(
        self,
        system_prompt: str,
        messages: list[LLMMessage],
        registry: ToolRegistry,
        *,
        allow_tools: bool = True,
    ) -> LLMResponse:
        raise LLMNotConfiguredError(self.reason)

    def display_label(self) -> str:
        return "NO API KEY"


class GeminiProvider(LLMProvider):
    """Google Gemini function-calling provider using ``google-genai`` (fast fail-over ready)."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        temperature: float = 0.2,
        timeout_s: float = 18.0,
        disable_sdk_retries: bool = True,
    ):
        from google import genai  # type: ignore[import-untyped]
        from google.genai import types  # type: ignore[import-untyped]

        self.provider_id = "gemini"
        self.model_name = model
        self._temperature = temperature
        self._timeout_ms = max(3000, int(timeout_s * 1000))
        self._types = types

        http_kwargs: dict[str, Any] = {"timeout": self._timeout_ms}
        if disable_sdk_retries and hasattr(types, "HttpRetryOptions"):
            http_kwargs["retry_options"] = types.HttpRetryOptions(attempts=1)
        self._client = genai.Client(api_key=api_key, http_options=types.HttpOptions(**http_kwargs))

    def _build_contents(self, messages: list[LLMMessage]) -> list[Any]:
        types = self._types
        contents: list[Any] = []
        idx = 0
        while idx < len(messages):
            msg = messages[idx]
            # Only replay opaque raw Content on the exact same model (avoids cross-model thought signature 400s).
            if msg.role == "assistant" and msg.raw is not None and msg.raw_model == self.model_name:
                contents.append(msg.raw)
                idx += 1
            elif msg.role == "tool":
                parts: list[Any] = []
                while idx < len(messages) and messages[idx].role == "tool":
                    tm = messages[idx]
                    payload = tm.tool_payload if isinstance(tm.tool_payload, dict) else {"result": tm.content}
                    parts.append(types.Part.from_function_response(name=tm.tool_name, response=payload))
                    idx += 1
                contents.append(types.Content(role="user", parts=parts))
            elif msg.role == "assistant":
                parts = []
                if msg.content:
                    parts.append(types.Part.from_text(text=msg.content))
                for tc in msg.tool_calls:
                    # Gemini 3+ requires a thought_signature on functionCall parts even when
                    # switching models/providers mid-loop; use Google's documented bypass sentinel.
                    parts.append(
                        types.Part(
                            function_call=types.FunctionCall(name=tc.name, args=tc.args),
                            thought_signature=b"skip_thought_signature_validator",
                        )
                    )
                if parts:
                    contents.append(types.Content(role="model", parts=parts))
                idx += 1
            else:
                user_parts: list[Any] = []
                if msg.content:
                    user_parts.append(types.Part.from_text(text=msg.content))
                for img_bytes, mime in msg.images:
                    user_parts.append(types.Part.from_bytes(data=img_bytes, mime_type=mime or "image/png"))
                if not user_parts:
                    user_parts.append(types.Part.from_text(text=""))
                contents.append(types.Content(role="user", parts=user_parts))
                idx += 1
        return contents

    def _build_config(self, system_prompt: str, registry: ToolRegistry, *, allow_tools: bool, allow_thinking: bool):
        types = self._types
        eff_timeout = max(self._timeout_ms, 24000) if self.model_name.lower().startswith(("gemini-4", "gemini-3.8")) else self._timeout_ms
        http_kwargs: dict[str, Any] = {"timeout": eff_timeout}
        if hasattr(types, "HttpRetryOptions"):
            http_kwargs["retry_options"] = types.HttpRetryOptions(attempts=1)
        cfg_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": self._temperature,
            "http_options": types.HttpOptions(**http_kwargs),
        }
        if allow_thinking:
            tc = _thinking_config_for(types, self.model_name)
            if tc is not None:
                cfg_kwargs["thinking_config"] = tc
        if allow_tools and registry.list_specs():
            decls = [
                types.FunctionDeclaration(
                    name=s.name,
                    description=f"[{s.risk_tier.value.upper()}] {s.description}",
                    parameters_json_schema=s.parameters,
                )
                for s in registry.list_specs()
            ]
            cfg_kwargs["tools"] = [types.Tool(function_declarations=decls)]
        return types.GenerateContentConfig(**cfg_kwargs)

    def generate(
        self,
        system_prompt: str,
        messages: list[LLMMessage],
        registry: ToolRegistry,
        *,
        allow_tools: bool = True,
    ) -> LLMResponse:
        contents = self._build_contents(messages)
        cfg = self._build_config(system_prompt, registry, allow_tools=allow_tools, allow_thinking=True)
        try:
            resp = self._client.models.generate_content(model=self.model_name, contents=contents, config=cfg)
        except Exception as exc:
            if classify_llm_error(exc) == "thinking":
                cfg_plain = self._build_config(system_prompt, registry, allow_tools=allow_tools, allow_thinking=False)
                resp = self._client.models.generate_content(model=self.model_name, contents=contents, config=cfg_plain)
            else:
                raise

        text_parts: list[str] = []
        thought_parts: list[str] = []
        calls: list[ToolCall] = []
        raw_content = None

        candidates = getattr(resp, "candidates", None) or []
        if candidates and getattr(candidates[0], "content", None) is not None:
            raw_content = candidates[0].content
            for part in getattr(raw_content, "parts", None) or []:
                if getattr(part, "thought", False) and getattr(part, "text", None):
                    thought_parts.append(part.text)
                elif getattr(part, "text", None):
                    text_parts.append(part.text)
                fc = getattr(part, "function_call", None)
                if fc is not None and getattr(fc, "name", None):
                    fc_id = getattr(fc, "id", None) or f"gc_{uuid.uuid4().hex[:8]}"
                    args_dict = dict(fc.args) if getattr(fc, "args", None) else {}
                    calls.append(ToolCall(id=str(fc_id), name=str(fc.name), args=args_dict))

        return LLMResponse(
            text="\n".join(t.strip() for t in text_parts if t.strip()),
            tool_calls=calls,
            raw_message=raw_content,
            thought=" ".join(t.strip() for t in thought_parts if t.strip())[:240],
            provider_used=self.provider_id,
            model_used=self.model_name,
        )


class OpenAICompatProvider(LLMProvider):
    """OpenAI, Groq, OpenRouter, or local Ollama via Chat Completions API (fast fail-over ready)."""

    def __init__(
        self,
        *,
        provider_id: str,
        api_key: str,
        model: str,
        base_url: str = "",
        temperature: float = 0.2,
        timeout_s: float = 18.0,
        max_retries: int = 0,
    ):
        from openai import OpenAI  # type: ignore[import-untyped]

        self.provider_id = provider_id
        self.model_name = model
        self._temperature = temperature
        kwargs: dict[str, Any] = {
            "api_key": api_key or "ollama",
            "timeout": timeout_s,
            "max_retries": max_retries,
        }
        if base_url:
            kwargs["base_url"] = base_url
        self._client = OpenAI(**kwargs)

    def generate(
        self,
        system_prompt: str,
        messages: list[LLMMessage],
        registry: ToolRegistry,
        *,
        allow_tools: bool = True,
    ) -> LLMResponse:
        wire: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for msg in messages:
            if msg.role == "tool":
                body = json.dumps(msg.tool_payload, ensure_ascii=False) if msg.tool_payload is not None else msg.content
                wire.append({
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id or "call_0",
                    "name": msg.tool_name,
                    "content": body,
                })
            elif msg.role == "assistant":
                item: dict[str, Any] = {"role": "assistant", "content": msg.content or None}
                if msg.tool_calls:
                    item["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.args, ensure_ascii=False),
                            },
                        }
                        for tc in msg.tool_calls
                    ]
                wire.append(item)
            else:
                if msg.images:
                    content_blocks: list[dict[str, Any]] = []
                    if msg.content:
                        content_blocks.append({"type": "text", "text": msg.content})
                    for img_bytes, mime in msg.images:
                        b64 = base64.b64encode(img_bytes).decode("ascii")
                        content_blocks.append({
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime or 'image/png'};base64,{b64}"},
                        })
                    wire.append({"role": "user", "content": content_blocks})
                else:
                    wire.append({"role": "user", "content": msg.content})

        req_kwargs: dict[str, Any] = {
            "model": self.model_name,
            "messages": wire,
            "temperature": self._temperature,
        }
        if allow_tools and registry.list_specs():
            req_kwargs["tools"] = registry.openai_tools()
            req_kwargs["tool_choice"] = "auto"

        resp = self._client.chat.completions.create(**req_kwargs)
        choice_msg = resp.choices[0].message
        calls: list[ToolCall] = []
        for tc in getattr(choice_msg, "tool_calls", None) or []:
            fn = getattr(tc, "function", None)
            if fn is None:
                continue
            calls.append(
                ToolCall(
                    id=str(getattr(tc, "id", "") or f"oc_{uuid.uuid4().hex[:8]}"),
                    name=str(fn.name),
                    args=_safe_json_loads(fn.arguments),
                )
            )
        return LLMResponse(
            text=(choice_msg.content or "").strip(),
            tool_calls=calls,
            provider_used=self.provider_id,
            model_used=self.model_name,
        )


SwitchCallback = Callable[[str, str, str, float], None]


class DynamicFallbackProvider(LLMProvider):
    """Eloquent-style ordered model & cross-provider router with cooldowns and escalation.

    Each candidate is a ``(provider_id, model_name, factory_fn)`` tuple so SDK clients
    are instantiated lazily only if reached.
    """

    def __init__(
        self,
        entries: list[tuple[str, str, Callable[[], LLMProvider]]],
        *,
        auto_fallback: bool = True,
        preferred_key: str = "auto",
        on_switch: Optional[SwitchCallback] = None,
    ) -> None:
        if not entries:
            raise ValueError("DynamicFallbackProvider requires at least one candidate model.")
        self._entries = list(entries)
        self._instances: dict[str, LLMProvider] = {}
        self._lock = threading.RLock()
        self._cooldowns: dict[str, float] = {}
        self._rl_strikes: dict[str, int] = {}
        self._bad_providers: set[str] = set()
        self.auto_fallback = bool(auto_fallback)
        self.preferred_key = preferred_key or "auto"
        self._on_switch = on_switch

        p0, m0, _ = self._entries[0]
        self.provider_id = p0
        self.model_name = m0
        self.last_provider = p0
        self.last_model = m0

    @staticmethod
    def _key(provider_id: str, model_name: str) -> str:
        return f"{provider_id}:{model_name}"

    def list_candidates(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            out: list[dict[str, Any]] = []
            for pid, mname, _ in self._entries:
                k = self._key(pid, mname)
                rem = max(0.0, self._cooldowns.get(k, 0.0) - now)
                out.append({
                    "key": k,
                    "provider": pid,
                    "model": mname,
                    "cooldown_s": int(round(rem)),
                    "auth_failed": pid in self._bad_providers,
                })
            return out

    def set_preferred(self, key: str) -> None:
        """Select ``'auto'`` or a specific ``'provider:model'`` (or bare ``'model'``) as #1."""
        req = (key or "auto").strip()
        with self._lock:
            if req.lower() in ("", "auto"):
                self.preferred_key = "auto"
                return
            for pid, mname, _ in self._entries:
                k = self._key(pid, mname)
                if req == k or req == mname:
                    self.preferred_key = k
                    self.provider_id = pid
                    self.model_name = mname
                    return
            self.preferred_key = "auto"

    def set_auto_fallback(self, enabled: bool) -> None:
        with self._lock:
            self.auto_fallback = bool(enabled)

    def reset_cooldowns(self) -> None:
        with self._lock:
            self._cooldowns.clear()
            self._rl_strikes.clear()
            self._bad_providers.clear()

    def display_label(self) -> str:
        with self._lock:
            if self.auto_fallback and len(self._entries) > 1:
                return f"AUTO · {self.last_model}"
            return f"{self.last_provider.upper()} · {self.last_model}"

    def _ordered_candidates(self) -> list[tuple[str, str, Callable[[], LLMProvider]]]:
        now = time.monotonic()
        with self._lock:
            chain = list(self._entries)
            if self.preferred_key != "auto":
                primary = [e for e in chain if self._key(e[0], e[1]) == self.preferred_key]
                rest = [e for e in chain if self._key(e[0], e[1]) != self.preferred_key]
                chain = primary + rest
                if not self.auto_fallback:
                    return primary or chain[:1]

            healthy_prov = [e for e in chain if e[0] not in self._bad_providers]
            if healthy_prov:
                chain = healthy_prov

            ready = [e for e in chain if self._cooldowns.get(self._key(e[0], e[1]), 0.0) <= now]
            cooling = sorted(
                (e for e in chain if self._cooldowns.get(self._key(e[0], e[1]), 0.0) > now),
                key=lambda e: self._cooldowns.get(self._key(e[0], e[1]), 0.0),
            )
            return ready + cooling

    def _get_instance(self, pid: str, mname: str, factory: Callable[[], LLMProvider]) -> LLMProvider:
        k = self._key(pid, mname)
        with self._lock:
            inst = self._instances.get(k)
        if inst is None:
            inst = factory()
            with self._lock:
                self._instances[k] = inst
        return inst

    def _mark_cooldown(self, pid: str, mname: str, kind: str) -> float:
        k = self._key(pid, mname)
        now = time.monotonic()
        with self._lock:
            if kind == "auth":
                self._bad_providers.add(pid)
                dur = 3600.0
            elif kind == "credit":
                dur = 3600.0
            elif kind == "rate_limit":
                strikes = self._rl_strikes.get(k, 0) + 1
                self._rl_strikes[k] = strikes
                # Eloquent escalating cooldown: 75s (RPM/TPM) -> 15m -> 45m (daily RPD exhausted)
                dur = 75.0 if strikes == 1 else (900.0 if strikes == 2 else 2700.0)
            elif kind == "not_found":
                dur = 3600.0
            else:
                dur = 90.0
            self._cooldowns[k] = now + dur
        return dur

    def _mark_success(self, pid: str, mname: str) -> None:
        k = self._key(pid, mname)
        with self._lock:
            self.provider_id = pid
            self.model_name = mname
            self.last_provider = pid
            self.last_model = mname
            self._cooldowns.pop(k, None)
            self._rl_strikes.pop(k, None)

    def generate(
        self,
        system_prompt: str,
        messages: list[LLMMessage],
        registry: ToolRegistry,
        *,
        allow_tools: bool = True,
    ) -> LLMResponse:
        candidates = self._ordered_candidates()
        has_images = any(bool(m.images) for m in messages)
        if has_images:
            # Prefer vision-capable models when images are attached (skip text-only Llama 3.x Groq models)
            vision_first = [
                e for e in candidates
                if not (e[0] == "groq" and "llama-4" not in e[1].lower() and "vision" not in e[1].lower())
            ]
            if vision_first:
                candidates = vision_first
        last_exc: Optional[Exception] = None
        skipped_providers: set[str] = set()

        for idx, (pid, mname, factory) in enumerate(candidates):
            if pid in skipped_providers:
                continue
            try:
                inst = self._get_instance(pid, mname, factory)
                resp = inst.generate(system_prompt, messages, registry, allow_tools=allow_tools)
                resp.provider_used = pid
                resp.model_used = mname
                self._mark_success(pid, mname)
                return resp
            except Exception as exc:
                kind = classify_llm_error(exc)
                last_exc = exc

                # Auth failure invalidates that provider, but still allows failover to a different provider!
                if kind == "auth":
                    skipped_providers.add(pid)
                    has_other_provider = any(p2 != pid and p2 not in skipped_providers for p2, _, _ in candidates[idx + 1 :])
                    if not self.auto_fallback or not has_other_provider:
                        raise
                    dur = self._mark_cooldown(pid, mname, kind)
                    nxt_p, nxt_m, _ = next(e for e in candidates[idx + 1 :] if e[0] != pid and e[0] not in skipped_providers)
                    log.warning("[llm] %s:%s auth failed -> switching to %s:%s", pid, mname, nxt_p, nxt_m)
                    if self._on_switch:
                        self._on_switch(f"{pid}:{mname}", f"{nxt_p}:{nxt_m}", kind, dur)
                    continue

                can_fallback = self.auto_fallback and (kind in ("rate_limit", "credit", "transient", "not_found"))
                next_entry = next((e for e in candidates[idx + 1 :] if e[0] not in skipped_providers), None)
                if not can_fallback or next_entry is None:
                    raise

                dur = self._mark_cooldown(pid, mname, kind)
                nxt_p, nxt_m, _ = next_entry
                log.warning(
                    "[llm] %s:%s skipped (%s, cooldown %ds) -> falling back to %s:%s",
                    pid, mname, kind, int(dur), nxt_p, nxt_m,
                )
                if self._on_switch:
                    self._on_switch(f"{pid}:{mname}", f"{nxt_p}:{nxt_m}", kind, dur)

        if last_exc is not None:
            raise last_exc
        raise LLMNotConfiguredError("No working LLM candidate found.")


def _make_factory(config: UniMateConfig, pid: str, model: str) -> Optional[Callable[[], LLMProvider]]:
    api_key = config.key_for_provider(pid)
    base_url = config.base_url_for_provider(pid)
    if pid == "gemini":
        if not api_key:
            return None
        return lambda k=api_key, m=model, t=config.temperature, to=config.request_timeout_s: GeminiProvider(
            api_key=k, model=m, temperature=t, timeout_s=to, disable_sdk_retries=True,
        )
    if pid in {"openai", "groq", "openrouter", "ollama"}:
        if pid != "ollama" and not api_key:
            return None
        return lambda p=pid, k=api_key, m=model, u=base_url, t=config.temperature, to=config.request_timeout_s: OpenAICompatProvider(
            provider_id=p, api_key=k, model=m, base_url=u, temperature=t, timeout_s=to, max_retries=0,
        )
    return None


def build_llm_provider(
    config: UniMateConfig,
    *,
    on_switch: Optional[SwitchCallback] = None,
    preferred_key: str = "",
    auto_fallback: Optional[bool] = None,
) -> LLMProvider:
    """Build a DynamicFallbackProvider covering every configured model & provider key."""
    req_prov = (config.provider or "auto").strip().lower()
    if req_prov == "unconfigured":
        return UnconfiguredProvider(
            "No LLM provider configured. Copy .env.example to .env and set GEMINI_API_KEY "
            "(or OPENAI_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY, or UNIMATE_PROVIDER=ollama)."
        )

    eff_fallback = config.auto_fallback if auto_fallback is None else bool(auto_fallback)
    entries: list[tuple[str, str, Callable[[], LLMProvider]]] = []
    seen: set[str] = set()

    def _add(pid: str, mname: str) -> None:
        mclean = (mname or "").strip()
        if not mclean or mclean.lower() == "auto":
            return
        k = f"{pid}:{mclean}"
        if k in seen:
            return
        fac = _make_factory(config, pid, mclean)
        if fac is not None:
            seen.add(k)
            entries.append((pid, mclean, fac))

    # Determine primary provider order
    if req_prov == "auto":
        prov_order = ["gemini", "groq", "openai", "openrouter"]
    else:
        prov_order = [req_prov]
        if eff_fallback:
            for other in ("gemini", "groq", "openai", "openrouter"):
                if other != req_prov:
                    prov_order.append(other)

    # Explicit UNIMATE_MODEL goes first on the active provider
    env_model = (config.model or "").strip()
    if env_model and env_model.lower() != "auto":
        if ":" in env_model and env_model.split(":", 1)[0].lower() in PROVIDER_MODEL_CHAINS:
            ep, em = env_model.split(":", 1)
            _add(ep.lower(), em)
        else:
            primary_p = config.active_provider if config.active_provider != "unconfigured" else req_prov
            _add(primary_p, env_model)

    # Custom UNIMATE_FALLBACK_MODELS
    for raw_item in config.fallback_models:
        if ":" in raw_item and raw_item.split(":", 1)[0].lower() in PROVIDER_MODEL_CHAINS:
            fp, fm = raw_item.split(":", 1)
            _add(fp.lower(), fm)
        else:
            primary_p = config.active_provider if config.active_provider != "unconfigured" else req_prov
            _add(primary_p, raw_item)

    # Built-in ordered model chains for every provider whose key is configured
    for pid in prov_order:
        for mname in PROVIDER_MODEL_CHAINS.get(pid, ()):
            _add(pid, mname)

    if not entries:
        if req_prov in {"gemini", "openai", "groq", "openrouter"}:
            return UnconfiguredProvider(f"API key for '{req_prov}' is missing in .env.")
        return UnconfiguredProvider(
            "No LLM provider configured. Copy .env.example to .env and set GEMINI_API_KEY "
            "(or OPENAI_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY, or UNIMATE_PROVIDER=ollama)."
        )

    router = DynamicFallbackProvider(
        entries,
        auto_fallback=eff_fallback,
        on_switch=on_switch,
    )
    if preferred_key:
        router.set_preferred(preferred_key)
    elif env_model and env_model.lower() != "auto":
        router.set_preferred(env_model)
    return router


def embed_texts(
    texts: list[str],
    *,
    config: Optional[UniMateConfig] = None,
    dim: int = 768,
    batch_size: int = 32,
) -> Optional[list[list[float]]]:
    """Compute cloud text embeddings (Gemini -> OpenAI fallback) with zero local model weights.

    Returns ``None`` if no embedding API key is configured or the remote API is unreachable,
    allowing callers (such as ``core.retrieval.hybrid_search``) to fall back cleanly to FTS5.
    """
    cleaned = [(t or "").strip()[:8000] for t in texts]
    if not cleaned:
        return []

    gemini_key = (
        (config.key_for_provider("gemini") if config is not None else "")
        or os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or ""
    ).strip()
    if gemini_key:
        try:
            from google import genai  # type: ignore[import-untyped]
            from google.genai import types  # type: ignore[import-untyped]

            client = genai.Client(api_key=gemini_key)
            embed_models = (
                os.environ.get("UNIMATE_EMBED_MODEL", "").strip() or "gemini-embedding-001",
                "text-embedding-004",
            )
            for model_name in dict.fromkeys(m for m in embed_models if m):
                try:
                    vectors: list[list[float]] = []
                    for i in range(0, len(cleaned), max(1, batch_size)):
                        batch = cleaned[i : i + max(1, batch_size)]
                        resp = client.models.embed_content(
                            model=model_name,
                            contents=batch,
                            config=types.EmbedContentConfig(output_dimensionality=dim),
                        )
                        embs = getattr(resp, "embeddings", None) or []
                        if len(embs) != len(batch):
                            raise RuntimeError(f"Expected {len(batch)} embeddings, got {len(embs)}")
                        for emb in embs:
                            vals = list(getattr(emb, "values", None) or [])
                            if len(vals) != dim:
                                raise RuntimeError(f"Embedding dimension mismatch: {len(vals)} != {dim}")
                            vectors.append([float(v) for v in vals])
                    return vectors
                except Exception as exc:
                    log.debug("Gemini embedding model '%s' failed: %s", model_name, exc)
                    continue
        except Exception as exc:
            log.warning("Gemini embeddings unavailable: %s", exc)

    openai_key = (
        (config.key_for_provider("openai") if config is not None else "")
        or os.environ.get("OPENAI_API_KEY")
        or ""
    ).strip()
    if openai_key:
        try:
            from openai import OpenAI  # type: ignore[import-untyped]

            client = OpenAI(api_key=openai_key, timeout=18.0, max_retries=1)
            model_name = os.environ.get("UNIMATE_OPENAI_EMBED_MODEL", "").strip() or "text-embedding-3-small"
            vectors = []
            for i in range(0, len(cleaned), max(1, batch_size)):
                batch = cleaned[i : i + max(1, batch_size)]
                resp = client.embeddings.create(model=model_name, input=batch, dimensions=dim)
                for item in resp.data:
                    vals = list(item.embedding)
                    if len(vals) != dim:
                        raise RuntimeError(f"Embedding dimension mismatch: {len(vals)} != {dim}")
                    vectors.append([float(v) for v in vals])
            return vectors
        except Exception as exc:
            log.warning("OpenAI embeddings unavailable: %s", exc)

    return None
