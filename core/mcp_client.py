"""MCP Hub client manager powered by ``mcp.ClientSessionGroup`` with per-server isolation & risk gating."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .tools import RiskTier, ToolResult, ToolSpec

log = logging.getLogger(__name__)

_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

_CONFIRM_VERBS = (
    "create_pull_request",
    "merge_pull_request",
    "create_issue",
    "update_issue",
    "add_issue_comment",
    "create_or_update_file",
    "push",
    "merge",
    "delete",
    "remove",
    "fork",
    "send",
    "publish",
    "submit",
    "move_file",
    "close",
)
_REVERSIBLE_VERBS = (
    "write_file",
    "edit_file",
    "create_branch",
    "create_directory",
    "download",
    "save",
    "create",
    "update",
)


@dataclass
class MCPServerConfig:
    server_id: str
    enabled: bool = False
    transport: str = "stdio"
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    url: str = ""
    subgraph: str = "assignment"
    badge_key: str = "search"
    default_risk_tier: str = "read"
    risk_overrides: dict[str, str] = field(default_factory=dict)


def _expand_env_str(raw: str) -> tuple[str, list[str]]:
    """Expand ``${VAR}`` placeholders; returns ``(expanded, missing_var_names)``."""
    missing: list[str] = []

    def _repl(match: re.Match[str]) -> str:
        var = match.group(1)
        val = os.environ.get(var, "").strip()
        if not val:
            missing.append(var)
            return ""
        return val

    return _ENV_VAR_RE.sub(_repl, raw), missing


def _infer_risk_tier(server_cfg: MCPServerConfig, raw_tool_name: str, scoped_name: str) -> RiskTier:
    """Resolve RiskTier for an MCP tool using explicit overrides first, then verb heuristics."""
    for key in (scoped_name, raw_tool_name):
        if key in server_cfg.risk_overrides:
            return RiskTier(server_cfg.risk_overrides[key].strip().lower())

    low = raw_tool_name.strip().lower()
    if any(v in low for v in _CONFIRM_VERBS):
        return RiskTier.CONFIRM
    if any(v in low for v in _REVERSIBLE_VERBS):
        return RiskTier.REVERSIBLE
    try:
        return RiskTier(server_cfg.default_risk_tier.strip().lower())
    except ValueError:
        return RiskTier.READ


def _normalize_schema(raw_schema: Any) -> dict[str, Any]:
    """Ensure MCP tool inputSchema is a clean JSON Schema object for ToolSpec."""
    if isinstance(raw_schema, dict) and raw_schema.get("type") == "object":
        return {
            "type": "object",
            "properties": dict(raw_schema.get("properties") or {}),
            "required": list(raw_schema.get("required") or []),
        }
    return {"type": "object", "properties": {}, "required": []}


def _format_mcp_result(result: Any) -> ToolResult:
    """Convert an MCP CallToolResult (or dict) into UniMate's ToolResult."""
    is_error = bool(getattr(result, "isError", False))
    content_items = getattr(result, "content", None) or []
    texts: list[str] = []
    structured = getattr(result, "structuredContent", None)
    for item in content_items:
        txt = getattr(item, "text", None)
        if txt is not None:
            texts.append(str(txt))
        elif isinstance(item, dict) and "text" in item:
            texts.append(str(item["text"]))
        else:
            texts.append(str(item))
    combined = "\n".join(t.strip() for t in texts if t and str(t).strip()).strip()
    summary = (combined[:220] + "...") if len(combined) > 220 else (combined or ("MCP tool error" if is_error else "MCP tool succeeded."))
    data: dict[str, Any] = {}
    if combined:
        data["text"] = combined[:8000]
    if structured is not None:
        data["structured"] = structured
    return ToolResult(ok=not is_error, summary=summary, data=data, error=combined if is_error else "")


class MCPManager:
    """Manages external MCP servers (GitHub, Zotero/arXiv, Obsidian) via ``ClientSessionGroup``."""

    def __init__(self, *, connect_timeout_s: float = 20.0, call_timeout_s: float = 30.0) -> None:
        self._connect_timeout_s = float(connect_timeout_s)
        self._call_timeout_s = float(call_timeout_s)
        self._servers: dict[str, MCPServerConfig] = {}
        self._status: dict[str, str] = {}
        self._tool_server_map: dict[str, str] = {}  # scoped_name -> server_id
        self._raw_name_map: dict[str, str] = {}  # scoped_name -> raw_tool_name
        self._discovered_tools: dict[str, Any] = {}  # scoped_name -> MCP Tool object

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event: Optional[asyncio.Event] = None
        self._group: Any = None
        self._active_connect_server: str = ""
        self._lock = threading.RLock()

    def load_config(self, path: Path | str) -> None:
        """Load MCP server definitions from ``data/mcp_servers.json``."""
        cfg_path = Path(path)
        self._servers.clear()
        self._status.clear()
        if not cfg_path.is_file():
            log.info("MCP config not found at %s; no external MCP servers configured.", cfg_path)
            return

        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        servers_dict = raw.get("servers", raw) if isinstance(raw, dict) else {}
        if not isinstance(servers_dict, dict):
            return

        for sid, entry in servers_dict.items():
            if not isinstance(entry, dict):
                continue
            self._servers[str(sid)] = MCPServerConfig(
                server_id=str(sid),
                enabled=bool(entry.get("enabled", False)),
                transport=str(entry.get("transport", "stdio")).strip().lower(),
                command=str(entry.get("command", "")).strip(),
                args=[str(a) for a in (entry.get("args") or [])],
                env={str(k): str(v) for k, v in (entry.get("env") or {}).items()},
                url=str(entry.get("url", "")).strip(),
                subgraph=str(entry.get("subgraph", "assignment")).strip().lower(),
                badge_key=str(entry.get("badge_key", "search")).strip().lower(),
                default_risk_tier=str(entry.get("default_risk_tier", "read")).strip().lower(),
                risk_overrides={str(k): str(v) for k, v in (entry.get("risk_overrides") or {}).items()},
            )

    def _component_name_hook(self, name: str, server_info: Any) -> str:
        """Prefix MCP tool names with their configured server_id (e.g. ``github.create_pull_request``)."""
        prefix = self._active_connect_server or getattr(server_info, "name", "") or "mcp"
        prefix = re.sub(r"[^a-zA-Z0-9_-]+", "_", prefix.strip().lower())
        if name.startswith(f"{prefix}."):
            return name
        return f"{prefix}.{name}"

    def _prepare_stdio_params(self, cfg: MCPServerConfig) -> tuple[Any, Optional[str]]:
        """Validate binary + env vars and construct ``StdioServerParameters``."""
        from mcp import StdioServerParameters  # type: ignore[import-untyped]

        if not cfg.command:
            return None, "missing command"

        resolved_cmd = shutil.which(cfg.command)
        if not resolved_cmd:
            return None, f"binary '{cfg.command}' not found"

        expanded_args: list[str] = []
        missing_vars: list[str] = []
        for a in cfg.args:
            val, miss = _expand_env_str(a)
            missing_vars.extend(miss)
            expanded_args.append(val)

        expanded_env: dict[str, str] = {}
        for k, v in cfg.env.items():
            val, miss = _expand_env_str(v)
            missing_vars.extend(miss)
            expanded_env[k] = val

        if missing_vars:
            uniq = ", ".join(dict.fromkeys(missing_vars))
            return None, f"missing env var(s): {uniq}"

        merged_env = dict(os.environ)
        merged_env.update(expanded_env)
        return StdioServerParameters(command=resolved_cmd, args=expanded_args, env=merged_env), None

    def start(self) -> dict[str, str]:
        """Boot enabled MCP servers via ``ClientSessionGroup`` and return per-server status."""
        self.close()
        self._status = {}
        self._tool_server_map = {}
        self._raw_name_map = {}
        self._discovered_tools = {}

        enabled_servers = [cfg for cfg in self._servers.values() if cfg.enabled]
        for cfg in self._servers.values():
            if not cfg.enabled:
                self._status[cfg.server_id] = "disabled"

        if not enabled_servers:
            return dict(self._status)

        try:
            from mcp import ClientSessionGroup  # type: ignore[import-untyped]
        except Exception as exc:
            for cfg in enabled_servers:
                self._status[cfg.server_id] = f"error: mcp sdk unavailable ({exc})"
            return dict(self._status)

        ready = threading.Event()
        boot_error: list[str] = []

        def _loop_runner() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            self._stop_event = asyncio.Event()

            async def _lifecycle() -> None:
                try:
                    async with ClientSessionGroup(component_name_hook=self._component_name_hook) as group:
                        self._group = group
                        for cfg in enabled_servers:
                            await self._connect_one(group, cfg)
                        ready.set()
                        assert self._stop_event is not None
                        await self._stop_event.wait()
                except Exception as exc:
                    boot_error.append(str(exc))
                    log.warning("MCP ClientSessionGroup lifecycle error: %s", exc)
                    ready.set()
                finally:
                    self._group = None

            try:
                loop.run_until_complete(_lifecycle())
            finally:
                try:
                    loop.close()
                except Exception:
                    pass
                self._loop = None

        self._thread = threading.Thread(target=_loop_runner, name="unimate-mcp-loop", daemon=True)
        self._thread.start()
        if not ready.wait(timeout=max(5.0, self._connect_timeout_s * max(1, len(enabled_servers)))):
            for cfg in enabled_servers:
                self._status.setdefault(cfg.server_id, "error: startup timed out")
        elif boot_error:
            for cfg in enabled_servers:
                self._status.setdefault(cfg.server_id, f"error: {boot_error[0]}")

        return dict(self._status)

    async def _connect_one(self, group: Any, cfg: MCPServerConfig) -> None:
        """Connect a single configured server to the shared ClientSessionGroup with isolation."""
        if cfg.transport != "stdio":
            self._status[cfg.server_id] = f"error: unsupported transport '{cfg.transport}'"
            return

        params, err = self._prepare_stdio_params(cfg)
        if err or params is None:
            self._status[cfg.server_id] = f"error: {err}"
            log.warning("MCP server '%s' unavailable: %s", cfg.server_id, err)
            return

        before_keys = set(group.tools.keys())
        self._active_connect_server = cfg.server_id
        try:
            await asyncio.wait_for(group.connect_to_server(params), timeout=self._connect_timeout_s)
            after_keys = set(group.tools.keys())
            new_keys = sorted(after_keys - before_keys)
            for scoped_name in new_keys:
                tool_obj = group.tools[scoped_name]
                raw_name = getattr(tool_obj, "name", scoped_name)
                self._tool_server_map[scoped_name] = cfg.server_id
                self._raw_name_map[scoped_name] = str(raw_name)
                self._discovered_tools[scoped_name] = tool_obj
            self._status[cfg.server_id] = "connected"
            log.info("MCP server '%s' connected (%d tools).", cfg.server_id, len(new_keys))
        except Exception as exc:
            self._status[cfg.server_id] = f"error: {exc}"
            log.warning("MCP server '%s' failed to connect: %s", cfg.server_id, exc)
        finally:
            self._active_connect_server = ""

    def register_mock_tools(self, server_id: str, tools: list[Any], *, call_fn: Any) -> None:
        """Test/offline helper to register tools directly when simulating a ClientSessionGroup."""
        cfg = self._servers.get(server_id) or MCPServerConfig(server_id=server_id, enabled=True)
        self._servers[server_id] = cfg
        self._status[server_id] = "connected"
        self._active_connect_server = server_id
        try:
            for tool_obj in tools:
                raw_name = str(getattr(tool_obj, "name", ""))
                scoped = self._component_name_hook(raw_name, None)
                self._tool_server_map[scoped] = server_id
                self._raw_name_map[scoped] = raw_name
                self._discovered_tools[scoped] = tool_obj
        finally:
            self._active_connect_server = ""
        self._group = _SyncGroupAdapter(call_fn)

    def call_tool_sync(self, scoped_name: str, arguments: dict[str, Any]) -> ToolResult:
        """Invoke a discovered MCP tool synchronously from UniMate's ToolRegistry."""
        if self._group is None:
            return ToolResult(ok=False, summary=f"MCP tool '{scoped_name}' unavailable (disconnected).", error="disconnected")

        if isinstance(self._group, _SyncGroupAdapter):
            try:
                res = self._group.call_tool(scoped_name, arguments)
                return _format_mcp_result(res)
            except Exception as exc:
                return ToolResult(ok=False, summary=f"MCP tool '{scoped_name}' failed: {exc}", error=str(exc))

        if self._loop is None or self._loop.is_closed():
            return ToolResult(ok=False, summary=f"MCP event loop is not running for '{scoped_name}'.", error="loop_closed")

        fut = asyncio.run_coroutine_threadsafe(
            self._group.call_tool(scoped_name, arguments),
            self._loop,
        )
        try:
            res = fut.result(timeout=self._call_timeout_s)
            return _format_mcp_result(res)
        except Exception as exc:
            return ToolResult(ok=False, summary=f"MCP tool '{scoped_name}' failed: {exc}", error=str(exc))

    def build_tool_specs(
        self,
        server_filter: set[str] | None = None,
        *,
        subgraph_filter: str | None = None,
    ) -> list[ToolSpec]:
        """Build UniMate ``ToolSpec`` wrappers for discovered MCP tools with RiskTier enforcement."""
        specs: list[ToolSpec] = []
        for scoped_name, tool_obj in self._discovered_tools.items():
            sid = self._tool_server_map.get(scoped_name, "")
            cfg = self._servers.get(sid)
            if cfg is None:
                continue
            if server_filter is not None and sid not in server_filter:
                continue
            if subgraph_filter is not None and cfg.subgraph != subgraph_filter.strip().lower():
                continue

            raw_name = self._raw_name_map.get(scoped_name, scoped_name)
            tier = _infer_risk_tier(cfg, raw_name, scoped_name)
            desc = (getattr(tool_obj, "description", "") or f"MCP tool {scoped_name}").strip()
            params = _normalize_schema(getattr(tool_obj, "inputSchema", None))

            def _make_handler(tname: str):
                def _handler(args: dict[str, Any]) -> ToolResult:
                    return self.call_tool_sync(tname, args)

                return _handler

            def _make_preview(tname: str, srv_id: str):
                def _preview(args: dict[str, Any]) -> tuple[str, str, str]:
                    arg_preview = json.dumps(args, ensure_ascii=False)[:180]
                    return (
                        f"Run MCP tool {tname}",
                        f"Server: {srv_id} | Args: {arg_preview}",
                        "Approve MCP Action",
                    )

                return _preview

            specs.append(
                ToolSpec(
                    name=scoped_name,
                    description=f"[MCP:{sid}] {desc}",
                    parameters=params,
                    risk_tier=tier,
                    badge_key=cfg.badge_key,
                    handler=_make_handler(scoped_name),
                    preview_builder=_make_preview(scoped_name, sid) if tier == RiskTier.CONFIRM else None,
                )
            )
        return specs

    def status_summary(self) -> dict[str, dict[str, Any]]:
        """Return structured per-server status for UI Settings -> Integrations Card."""
        summary: dict[str, dict[str, Any]] = {}
        for sid, cfg in self._servers.items():
            tool_count = sum(1 for v in self._tool_server_map.values() if v == sid)
            summary[sid] = {
                "enabled": cfg.enabled,
                "status": self._status.get(sid, "disabled" if not cfg.enabled else "unknown"),
                "subgraph": cfg.subgraph,
                "tool_count": tool_count,
            }
        return summary

    def close(self) -> None:
        """Gracefully shut down the MCP background loop and disconnect all servers."""
        if self._loop is not None and self._stop_event is not None and not self._loop.is_closed():
            try:
                self._loop.call_soon_threadsafe(self._stop_event.set)
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self._thread = None
        self._loop = None
        self._stop_event = None
        self._group = None


class _SyncGroupAdapter:
    """Internal helper used by ``register_mock_tools`` for deterministic unit tests."""

    def __init__(self, call_fn: Any) -> None:
        self._call_fn = call_fn

    def call_tool(self, name: str, args: dict[str, Any]) -> Any:
        return self._call_fn(name, args)
