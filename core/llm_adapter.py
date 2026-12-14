"""LangChain BaseChatModel adapter wrapping UniMate's DynamicFallbackProvider."""

from __future__ import annotations

import json
import re
import threading
import uuid
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any, Callable, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolCall as LCToolCall,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ConfigDict, Field

from .config import UniMateConfig
from .llm import (
    LLMMessage,
    LLMProvider,
    SwitchCallback,
    ToolCall as UniMateToolCall,
    build_llm_provider,
)
from .tools import RiskTier, ToolRegistry, ToolResult, ToolSpec

_TIER_PREFIX_RE = re.compile(r"^\[(?:READ|REVERSIBLE|CONFIRM)\]\s*", re.IGNORECASE)
_RAW_CACHE_MAX = 256
_RAW_CACHE_LOCK = threading.Lock()
_RAW_CACHE: OrderedDict[str, Any] = OrderedDict()


def _cache_raw_object(obj: Any) -> str:
    ref = f"raw_{uuid.uuid4().hex[:12]}"
    with _RAW_CACHE_LOCK:
        _RAW_CACHE[ref] = obj
        while len(_RAW_CACHE) > _RAW_CACHE_MAX:
            _RAW_CACHE.popitem(last=False)
    return ref


def _serialize_raw_message(raw_message: Any) -> dict[str, Any]:
    """Convert provider raw_message into JSON/msgpack-safe additional_kwargs fields."""
    if raw_message is None:
        return {}
    if hasattr(raw_message, "model_dump"):
        try:
            dumped = raw_message.model_dump(mode="json")
            if isinstance(dumped, dict):
                return {"gemini_raw_content": dumped}
        except Exception:
            pass
    if isinstance(raw_message, (dict, list, str, int, float, bool)):
        return {"raw_message": raw_message}
    return {"raw_ref": _cache_raw_object(raw_message)}


def _deserialize_raw_message(additional_kwargs: dict[str, Any]) -> Any:
    """Reconstruct opaque Gemini Content (with thought_signature) or cached raw object."""
    if "gemini_raw_content" in additional_kwargs:
        payload = additional_kwargs["gemini_raw_content"]
        if isinstance(payload, dict):
            try:
                from google.genai import types  # type: ignore[import-untyped]

                return types.Content.model_validate(payload)
            except Exception:
                return None
    if "raw_ref" in additional_kwargs:
        ref = additional_kwargs["raw_ref"]
        with _RAW_CACHE_LOCK:
            return _RAW_CACHE.get(ref)
    if "raw_message" in additional_kwargs:
        return additional_kwargs["raw_message"]
    return None


def _extract_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        return "\n".join(p for p in parts if p)
    return str(content)


def _apply_stop_sequences(text: str, stop: list[str] | None) -> str:
    if not text or not stop:
        return text
    cutoff = len(text)
    for token in stop:
        if not token:
            continue
        idx = text.find(token)
        if idx != -1 and idx < cutoff:
            cutoff = idx
    return text[:cutoff].rstrip()


def _schema_only_handler(tool_name: str) -> Callable[[dict[str, Any]], ToolResult]:
    def _unimplemented(_args: dict[str, Any]) -> ToolResult:
        return ToolResult(ok=False, summary=f"Schema-only tool '{tool_name}' has no bound handler.", error="schema_only")

    return _unimplemented


def _coerce_tool_registry(
    tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool | ToolSpec | str] | ToolRegistry,
    base_registry: ToolRegistry,
) -> ToolRegistry:
    """Normalize a ToolRegistry or mixed sequence of tool definitions into a scoped ToolRegistry."""
    if isinstance(tools, ToolRegistry):
        return tools

    scoped = ToolRegistry()
    seen: set[str] = set()
    for item in tools:
        if isinstance(item, ToolSpec):
            if item.name not in seen:
                scoped.register(item)
                seen.add(item.name)
            continue
        if isinstance(item, str):
            existing = base_registry.get(item)
            if existing is None:
                raise ValueError(f"Unknown tool '{item}' passed to bind_tools().")
            if existing.name not in seen:
                scoped.register(existing)
                seen.add(existing.name)
            continue

        if isinstance(item, dict) and isinstance(item.get("function"), dict):
            fn_dict = item["function"]
        else:
            oai = convert_to_openai_tool(item)
            fn_dict = oai.get("function", oai)

        name = str(fn_dict["name"])
        if name in seen:
            continue
        existing = base_registry.get(name)
        raw_desc = str(fn_dict.get("description") or (existing.description if existing else name))
        desc = _TIER_PREFIX_RE.sub("", raw_desc).strip() or name
        params = dict(fn_dict.get("parameters") or {"type": "object", "properties": {}})
        params.setdefault("type", "object")
        params.setdefault("properties", {})

        spec = ToolSpec(
            name=name,
            description=desc,
            parameters=params,
            risk_tier=existing.risk_tier if existing is not None else RiskTier.READ,
            badge_key=existing.badge_key if existing is not None else "search",
            handler=existing.handler if existing is not None else _schema_only_handler(name),
            undo_handler=existing.undo_handler if existing is not None else None,
            preview_builder=existing.preview_builder if existing is not None else None,
        )
        scoped.register(spec)
        seen.add(name)
    return scoped


def messages_to_unimate(
    messages: Sequence[BaseMessage],
    *,
    default_system: str = "",
) -> tuple[str, list[LLMMessage]]:
    """Convert LangChain BaseMessages into `(system_prompt, list[LLMMessage])`."""
    system_parts: list[str] = [default_system.strip()] if default_system.strip() else []
    out: list[LLMMessage] = []
    tool_name_by_call_id: dict[str, str] = {}

    for msg in messages:
        if isinstance(msg, SystemMessage) or getattr(msg, "type", "") == "system":
            txt = _extract_text(msg.content).strip()
            if txt:
                system_parts.append(txt)
            continue

        if isinstance(msg, AIMessage) or getattr(msg, "type", "") == "ai":
            tcs: list[UniMateToolCall] = []
            for tc in getattr(msg, "tool_calls", None) or []:
                tc_id = str(tc.get("id") or f"lc_{uuid.uuid4().hex[:8]}")
                tc_name = str(tc["name"])
                tc_args = dict(tc.get("args") or {})
                tool_name_by_call_id[tc_id] = tc_name
                tcs.append(UniMateToolCall(id=tc_id, name=tc_name, args=tc_args))
            akw = getattr(msg, "additional_kwargs", None) or {}
            out.append(
                LLMMessage(
                    role="assistant",
                    content=_extract_text(msg.content),
                    tool_calls=tcs,
                    raw=_deserialize_raw_message(akw),
                    raw_model=str(akw.get("model_used") or ""),
                )
            )
            continue

        if isinstance(msg, ToolMessage) or getattr(msg, "type", "") == "tool":
            tc_id = str(getattr(msg, "tool_call_id", "") or "")
            tname = str(getattr(msg, "name", "") or tool_name_by_call_id.get(tc_id, ""))
            if isinstance(msg.content, dict):
                payload: dict[str, Any] = msg.content
                text = json.dumps(msg.content, ensure_ascii=False)
            else:
                text = _extract_text(msg.content)
                payload = {"result": text}
                if text.strip().startswith("{"):
                    try:
                        parsed = json.loads(text)
                        if isinstance(parsed, dict):
                            payload = parsed
                    except json.JSONDecodeError:
                        pass
            out.append(
                LLMMessage(
                    role="tool",
                    content=text,
                    tool_call_id=tc_id,
                    tool_name=tname,
                    tool_payload=payload,
                )
            )
            continue

        if isinstance(msg, HumanMessage) or getattr(msg, "type", "") == "human":
            out.append(LLMMessage(role="user", content=_extract_text(msg.content)))
            continue

        role_hint = str(getattr(msg, "role", "") or getattr(msg, "type", "")).lower()
        mapped_role = "assistant" if role_hint in ("assistant", "ai", "model") else "user"
        out.append(LLMMessage(role=mapped_role, content=_extract_text(msg.content)))

    return "\n\n".join(system_parts), out


class FallbackChatModel(BaseChatModel):
    """LangChain BaseChatModel adapter over UniMate's LLMProvider / DynamicFallbackProvider."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    provider: LLMProvider
    registry: ToolRegistry = Field(default_factory=ToolRegistry)
    bound_registry: Optional[ToolRegistry] = None
    system_prompt: str = ""
    allow_tools: bool = True
    tool_choice: Optional[str] = None

    @property
    def _llm_type(self) -> str:
        return "unimate-fallback-chat"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {
            "provider": self.provider.provider_id,
            "model": self.provider.model_name,
        }

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool | ToolSpec | str] | ToolRegistry,
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        scoped = _coerce_tool_registry(tools, self.registry)
        allow = (tool_choice != "none") and bool(scoped.list_specs())
        return self.model_copy(
            update={
                "bound_registry": scoped,
                "allow_tools": allow,
                "tool_choice": tool_choice,
            }
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        sys_prompt, llm_messages = messages_to_unimate(messages, default_system=self.system_prompt)
        active_registry = self.bound_registry if self.bound_registry is not None else self.registry
        allow = self.allow_tools and bool(active_registry.list_specs())

        resp = self.provider.generate(
            sys_prompt,
            llm_messages,
            active_registry,
            allow_tools=allow,
        )
        used_prov = resp.provider_used or self.provider.provider_id
        used_model = resp.model_used or self.provider.model_name
        text = _apply_stop_sequences(resp.text or "", stop)

        lc_tool_calls: list[LCToolCall] = [
            LCToolCall(name=tc.name, args=dict(tc.args), id=tc.id, type="tool_call")
            for tc in resp.tool_calls
        ]
        additional_kwargs: dict[str, Any] = {
            "provider_used": used_prov,
            "model_used": used_model,
        }
        if resp.thought:
            additional_kwargs["thought"] = resp.thought
        additional_kwargs.update(_serialize_raw_message(resp.raw_message))

        ai_msg = AIMessage(
            content=text,
            tool_calls=lc_tool_calls,
            additional_kwargs=additional_kwargs,
            response_metadata={"provider": used_prov, "model": used_model},
        )
        gen_info = {"provider": used_prov, "model": used_model}
        return ChatResult(
            generations=[ChatGeneration(message=ai_msg, generation_info=gen_info)],
            llm_output=gen_info,
        )


def build_chat_model(
    config: UniMateConfig,
    *,
    registry: Optional[ToolRegistry] = None,
    provider: Optional[LLMProvider] = None,
    system_prompt: str = "",
    on_switch: Optional[SwitchCallback] = None,
) -> FallbackChatModel:
    """Construct a FallbackChatModel from an explicit LLMProvider or UniMateConfig."""
    prov = provider or build_llm_provider(config, on_switch=on_switch)
    return FallbackChatModel(
        provider=prov,
        registry=registry or ToolRegistry(),
        system_prompt=system_prompt,
    )
