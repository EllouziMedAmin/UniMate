"""Standalone CLI smoke & interactive verification for FallbackChatModel, EventBus, and SQLite contracts.

Usage:
  .venv/bin/python tests/verify_llm_adapter_contracts.py
  .venv/bin/python tests/verify_llm_adapter_contracts.py --prompt "Search my notes for gradient descent"
  .venv/bin/python tests/verify_llm_adapter_contracts.py --live --prompt "List my Moodle deadlines"
  .venv/bin/python tests/verify_llm_adapter_contracts.py --live --interactive
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import UniMateConfig, load_config  # noqa: E402
from core.events import EventBus, EventType  # noqa: E402
from core.llm import (  # noqa: E402
    LLMMessage,
    LLMNotConfiguredError,
    LLMProvider,
    LLMResponse,
    ToolCall,
)
from core.llm_adapter import FallbackChatModel, build_chat_model  # noqa: E402
from core.memory import MemoryStore  # noqa: E402
from core.moodle import MoodleService  # noqa: E402
from core.policy import PolicyEngine  # noqa: E402
from core.tools import ToolRegistry  # noqa: E402
from tools import build_moodle_tools, build_workspace_tools  # noqa: E402


class _OfflineSmokeProvider(LLMProvider):
    provider_id = "offline-stub"
    model_name = "smoke-v1"

    def generate(
        self,
        system_prompt: str,
        messages: list[LLMMessage],
        registry: ToolRegistry,
        *,
        allow_tools: bool = True,
    ) -> LLMResponse:
        if messages and messages[-1].role == "tool":
            payload = messages[-1].tool_payload or {}
            return LLMResponse(
                text=f"Tool '{messages[-1].tool_name}' returned: {json.dumps(payload, ensure_ascii=False)[:180]}",
                provider_used=self.provider_id,
                model_used=self.model_name,
            )
        if allow_tools and registry.get("course_search") is not None:
            user_txt = messages[-1].content if messages else "gradient descent"
            return LLMResponse(
                text="",
                tool_calls=[ToolCall(id="smoke_1", name="course_search", args={"query": user_txt[:40]})],
                thought="Looking up indexed course notes first.",
                provider_used=self.provider_id,
                model_used=self.model_name,
            )
        return LLMResponse(
            text="Offline smoke response (pass --live to call your .env LLM provider).",
            provider_used=self.provider_id,
            model_used=self.model_name,
        )


def _build_env(tmp_dir: Path, *, live: bool) -> tuple[MemoryStore, EventBus, ToolRegistry, PolicyEngine, FallbackChatModel]:
    if live:
        cfg = load_config(ROOT)
        mem = MemoryStore(cfg.db_path)
        moodle_svc = MoodleService(config=cfg, memory=mem)
        prov: LLMProvider | None = None
    else:
        cfg = UniMateConfig(
            root_dir=ROOT,
            data_dir=tmp_dir,
            db_path=tmp_dir / "verify_contracts.db",
            provider="unconfigured",
        )
        mem = MemoryStore(cfg.db_path)
        mem.save_note(
            course_code="DS201",
            title="Optimization Notes",
            content_md="Gradient descent updates parameters iteratively opposite the gradient.",
        )
        moodle_svc = MoodleService(config=cfg, memory=mem)
        prov = _OfflineSmokeProvider()

    bus = EventBus()
    reg = ToolRegistry()
    reg.register_many(build_moodle_tools(mem, moodle_svc))
    reg.register_many(build_workspace_tools(mem))
    pol = PolicyEngine(mem, reg, bus)
    chat = build_chat_model(
        cfg,
        registry=reg,
        provider=prov,
        system_prompt="You are UniMate. Use bound tools when helpful and stay concise.",
        on_switch=lambda frm, to, kind, cd: print(f"[fallback] {frm} -> {to} ({kind}, {int(cd)}s)"),
    )
    return mem, bus, reg, pol, chat


def _run_turn(
    prompt: str,
    *,
    chat: FallbackChatModel,
    reg: ToolRegistry,
    pol: PolicyEngine,
    history: list[BaseMessage],
    thread_id: str = "cli_verify",
) -> str:
    bound = chat.bind_tools(reg)
    history.append(HumanMessage(content=prompt))
    msgs: list[BaseMessage] = [SystemMessage(content=f"<thread_id>{thread_id}</thread_id>"), *history]

    for step in range(1, 5):
        ai_msg = bound.invoke(msgs)
        assert isinstance(ai_msg, AIMessage)
        meta = ai_msg.response_metadata or {}
        print(f"[step {step}] provider={meta.get('provider')} model={meta.get('model')}")
        if ai_msg.additional_kwargs.get("thought"):
            print(f"[step {step}] thought={ai_msg.additional_kwargs['thought']}")
        if "gemini_raw_content" in ai_msg.additional_kwargs:
            print(f"[step {step}] captured gemini_raw_content (thought-signature preserved)")

        history.append(ai_msg)
        msgs.append(ai_msg)
        if not ai_msg.tool_calls:
            return str(ai_msg.content)

        for tc in ai_msg.tool_calls:
            print(f"[step {step}] tool_call -> {tc['name']}({tc['args']})")
            outcome = pol.execute_or_queue(tc["name"], tc["args"], run_id=thread_id, step=step)
            print(f"[step {step}] policy status={outcome.status} summary={outcome.summary}")
            tmsg = ToolMessage(
                content=json.dumps(outcome.llm_payload, ensure_ascii=False),
                tool_call_id=str(tc["id"]),
                name=str(tc["name"]),
            )
            history.append(tmsg)
            msgs.append(tmsg)

    return "(stopped at 4 tool steps)"


def _print_schema_and_events(mem: MemoryStore, bus: EventBus) -> None:
    sub_cols = [r[1] for r in mem._conn.execute("PRAGMA table_info(submissions)").fetchall()]
    apr_cols = [r[1] for r in mem._conn.execute("PRAGMA table_info(approvals)").fetchall()]
    print("submissions columns:", sub_cols)
    print("approvals columns:  ", apr_cols)
    print("EventTypes added:   ", [e.value for e in (
        EventType.TOKEN_DELTA,
        EventType.STEP_PROGRESS,
        EventType.RUBRIC_UPDATED,
        EventType.ARTIFACT_UPDATED,
        EventType.POLICY_ADVISORY,
    )])
    print("recent bus events:  ", [f"{e.type.value}" for e in bus.recent(10)])


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify FallbackChatModel, tool binding, EventBus, and SQLite schema contracts via CLI."
    )
    parser.add_argument("--live", action="store_true", help="Use real .env LLM provider and data/unimate.db.")
    parser.add_argument("--prompt", type=str, default="", help="Run a single prompt through FallbackChatModel + tools.")
    parser.add_argument("--interactive", action="store_true", help="Start an interactive CLI chat REPL.")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as td:
        mem, bus, reg, pol, chat = _build_env(Path(td), live=args.live)
        try:
            print(f"Active provider={chat.provider.provider_id} model={chat.provider.model_name} tools={len(reg.names())}")
            history: list[BaseMessage] = []

            if args.interactive:
                print("Type a prompt, or /schema, /tools, /events, exit:")
                while True:
                    try:
                        line = input("\nYou> ").strip()
                    except (EOFError, KeyboardInterrupt):
                        break
                    if not line or line.lower() in {"exit", "quit", "/quit"}:
                        break
                    if line == "/schema":
                        _print_schema_and_events(mem, bus)
                        continue
                    if line == "/tools":
                        print("Tools:", ", ".join(reg.names()))
                        continue
                    if line == "/events":
                        print("Events:", [(e.type.value, e.payload) for e in bus.recent(10)])
                        continue
                    try:
                        reply = _run_turn(line, chat=chat, reg=reg, pol=pol, history=history)
                        print(f"\nUniMate> {reply}")
                    except LLMNotConfiguredError as exc:
                        print(f"\n[Unconfigured LLM] {exc}")
                return 0

            prompt = args.prompt or "Search my DS201 notes for gradient descent"
            reply = _run_turn(prompt, chat=chat, reg=reg, pol=pol, history=history)
            print(f"\nReply: {reply}\n")
            _print_schema_and_events(mem, bus)
        finally:
            mem.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
