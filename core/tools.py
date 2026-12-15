"""Tool specification, result contract, and provider-agnostic ToolRegistry."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional


class RiskTier(str, Enum):
    READ = "read"
    REVERSIBLE = "reversible"
    CONFIRM = "confirm"


@dataclass
class ToolResult:
    ok: bool
    summary: str
    data: dict[str, Any] = field(default_factory=dict)
    undo_data: Optional[dict[str, Any]] = None
    error: str = ""

    def to_llm_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"ok": self.ok, "summary": self.summary}
        if self.data:
            payload["data"] = self.data
        if self.error:
            payload["error"] = self.error
        return payload


ToolHandler = Callable[[dict[str, Any]], ToolResult]
UndoHandler = Callable[[dict[str, Any]], str]
PreviewBuilder = Callable[[dict[str, Any]], tuple[str, str, str]]
TierResolver = Callable[[dict[str, Any]], RiskTier]
RiskTierResolver = TierResolver
# Returns None to allow the call, or a reason string to refuse it before any execution or approval card.
PreCheck = Callable[[dict[str, Any]], Optional[str]]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    risk_tier: RiskTier
    badge_key: str
    handler: ToolHandler
    undo_handler: Optional[UndoHandler] = None
    preview_builder: Optional[PreviewBuilder] = None
    tier_resolver: Optional[TierResolver] = None
    risk_tier_resolver: Optional[RiskTierResolver] = None
    precheck: Optional[PreCheck] = None

    def validate_and_clean(self, raw_args: Optional[dict[str, Any]]) -> tuple[dict[str, Any], Optional[str]]:
        if raw_args is None:
            args: dict[str, Any] = {}
        elif isinstance(raw_args, dict):
            args = dict(raw_args)
        else:
            return {}, f"Tool '{self.name}' expects a JSON object of arguments."

        props = self.parameters.get("properties", {})
        required = self.parameters.get("required", [])
        cleaned: dict[str, Any] = {}

        for key, schema in props.items():
            if key not in args or args[key] is None:
                continue
            val = args[key]
            expected_type = schema.get("type")
            try:
                if expected_type == "integer" and not isinstance(val, bool):
                    val = int(val)
                elif expected_type == "number" and not isinstance(val, bool):
                    val = float(val)
                elif expected_type == "boolean" and isinstance(val, str):
                    val = val.strip().lower() in {"1", "true", "yes", "on"}
                elif expected_type == "string" and not isinstance(val, str):
                    val = str(val)
                elif expected_type == "array" and not isinstance(val, list):
                    return {}, f"Invalid type for argument '{key}' (expected array)."
            except (TypeError, ValueError):
                return {}, f"Invalid type for argument '{key}' (expected {expected_type})."
            cleaned[key] = val

        missing = [k for k in required if k not in cleaned or (isinstance(cleaned[k], str) and not cleaned[k].strip())]
        if missing:
            return {}, f"Missing required argument(s) for '{self.name}': {', '.join(missing)}."
        return cleaned, None

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": f"[{self.risk_tier.value.upper()}] {self.description}",
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Registry holding all executable UniMate tools and exporting LLM schemas."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Duplicate tool registration: '{spec.name}'")
        self._tools[spec.name] = spec

    def register_many(self, specs: list[ToolSpec]) -> None:
        for spec in specs:
            self.register(spec)

    def get(self, name: str) -> Optional[ToolSpec]:
        return self._tools.get(name)

    def list_specs(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def openai_tools(self) -> list[dict[str, Any]]:
        return [s.to_openai_tool() for s in self._tools.values()]

    def format_args_summary(self, args: dict[str, Any], max_len: int = 96) -> str:
        if not args:
            return ""
        parts: list[str] = []
        for k, v in args.items():
            s = str(v).replace("\n", " ").strip()
            if len(s) > 36:
                s = s[:33] + "..."
            parts.append(f"{k}={s}")
        joined = ", ".join(parts)
        return joined if len(joined) <= max_len else joined[: max_len - 3] + "..."
