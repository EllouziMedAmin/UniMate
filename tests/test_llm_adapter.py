"""Unit tests for Ticket 01: EventType, SQLite migrations, FallbackChatModel & LLM failover."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from google.genai import types
from langchain_core.messages import AIMessage, ChatMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from core.config import UniMateConfig
from core.events import EventBus, EventType
from core.llm import (
    DynamicFallbackProvider,
    GeminiProvider,
    LLMMessage,
    LLMNotConfiguredError,
    LLMProvider,
    LLMResponse,
    ToolCall,
    UnconfiguredProvider,
    build_llm_provider,
)
from core.llm_adapter import FallbackChatModel, build_chat_model
from core.memory import MemoryStore
from core.tools import RiskTier, ToolRegistry, ToolResult, ToolSpec


class _RecordingProvider(LLMProvider):
    def __init__(self, responses: list[LLMResponse], *, provider_id: str = "gemini", model_name: str = "gemini-3.1-flash-lite-preview") -> None:
        self.provider_id = provider_id
        self.model_name = model_name
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        system_prompt: str,
        messages: list[LLMMessage],
        registry: ToolRegistry,
        *,
        allow_tools: bool = True,
    ) -> LLMResponse:
        self.calls.append({
            "system_prompt": system_prompt,
            "messages": list(messages),
            "tool_names": registry.names(),
            "openai_tools": registry.openai_tools(),
            "allow_tools": allow_tools,
        })
        if self._responses:
            return self._responses.pop(0)
        return LLMResponse(text="Done.", provider_used=self.provider_id, model_used=self.model_name)


class _FailProvider(LLMProvider):
    def __init__(self, pid: str, mid: str, err: str) -> None:
        self.provider_id = pid
        self.model_name = mid
        self._err = err
        self.calls = 0

    def generate(self, system_prompt: str, messages: list[LLMMessage], registry: ToolRegistry, *, allow_tools: bool = True) -> LLMResponse:
        self.calls += 1
        raise RuntimeError(self._err)


class _OkProvider(LLMProvider):
    def __init__(self, pid: str, mid: str, reply: str = "ok") -> None:
        self.provider_id = pid
        self.model_name = mid
        self._reply = reply
        self.calls = 0

    def generate(self, system_prompt: str, messages: list[LLMMessage], registry: ToolRegistry, *, allow_tools: bool = True) -> LLMResponse:
        self.calls += 1
        return LLMResponse(text=f"{self._reply}:{pid}:{mid}" if False else f"{self._reply} ({self.provider_id}:{self.model_name})", provider_used=self.provider_id, model_used=self.model_name)


def _sample_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="course_search",
            description="Search indexed course materials.",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string"}, "course_code": {"type": "string"}},
                "required": ["query"],
            },
            risk_tier=RiskTier.READ,
            badge_key="search",
            handler=lambda args: ToolResult(ok=True, summary=f"Searched {args['query']}", data={"hits": []}),
        )
    )
    reg.register(
        ToolSpec(
            name="moodle_submit_draft",
            description="Upload a draft file to Moodle.",
            parameters={
                "type": "object",
                "properties": {"assign_id": {"type": "string"}, "file_path": {"type": "string"}},
                "required": ["assign_id", "file_path"],
            },
            risk_tier=RiskTier.CONFIRM,
            badge_key="moodle",
            handler=lambda args: ToolResult(ok=True, summary="Uploaded draft"),
        )
    )
    return reg


def test_event_types_expanded_and_publishable() -> None:
    expected = {
        "TOKEN_DELTA": "token_delta",
        "STEP_PROGRESS": "step_progress",
        "RUBRIC_UPDATED": "rubric_updated",
        "ARTIFACT_UPDATED": "artifact_updated",
        "POLICY_ADVISORY": "policy_advisory",
    }
    for name, value in expected.items():
        et = getattr(EventType, name)
        assert et.value == value

    bus = EventBus()
    seen = []
    bus.subscribe(EventType.POLICY_ADVISORY, seen.append)
    ev = bus.publish(EventType.POLICY_ADVISORY, run_id="r1", assign_id="a1", warning="AI forbidden")
    assert len(seen) == 1
    assert seen[0].event_id == ev.event_id
    assert seen[0].payload["warning"] == "AI forbidden"


def test_memory_idempotent_migrations_for_approvals_and_submissions(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE submissions (
            id TEXT PRIMARY KEY,
            course_code TEXT NOT NULL,
            assignment_title TEXT NOT NULL,
            filename TEXT NOT NULL,
            file_size_kb INTEGER NOT NULL DEFAULT 0,
            rubric_json TEXT NOT NULL DEFAULT '[]',
            status TEXT NOT NULL DEFAULT 'draft_ready',
            submitted_at TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        );
        CREATE TABLE approvals (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            tool_name TEXT NOT NULL,
            badge_key TEXT NOT NULL DEFAULT 'search',
            risk_tier TEXT NOT NULL DEFAULT 'confirm',
            title TEXT NOT NULL,
            summary TEXT NOT NULL,
            args_json TEXT NOT NULL,
            approve_label TEXT NOT NULL DEFAULT 'Approve',
            status TEXT NOT NULL DEFAULT 'pending',
            resolution_summary TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            resolved_at TEXT NOT NULL DEFAULT ''
        );
        INSERT INTO submissions(id, course_code, assignment_title, filename, created_at)
        VALUES ('sub_old', 'DS201', 'HW1', 'hw1.pdf', '2026-12-01T10:00:00');
        """
    )
    conn.commit()
    conn.close()

    # First open migrates legacy DB cleanly without losing existing rows
    mem1 = MemoryStore(db_path)
    sub_cols = {r[1] for r in mem1._conn.execute("PRAGMA table_info(submissions)").fetchall()}
    apr_cols = {r[1] for r in mem1._conn.execute("PRAGMA table_info(approvals)").fetchall()}
    assert {"thread_id", "policy_warning", "style_report_json"} <= sub_cols
    assert "thread_id" in apr_cols

    legacy_sub = mem1.get_submission(filename="hw1.pdf")
    assert legacy_sub is not None and legacy_sub["id"] == "sub_old"
    assert legacy_sub["style_report"] == {}
    assert legacy_sub["policy_warning"] == ""

    apr = mem1.create_approval(
        run_id="r1",
        thread_id="thr_abc",
        tool_name="moodle_submit_draft",
        badge_key="moodle",
        risk_tier="confirm",
        title="Upload draft",
        summary="Upload hw1.pdf",
        args={"assign_id": "9001"},
    )
    assert apr["thread_id"] == "thr_abc"

    up = mem1.record_submission_upload(
        course_code="DS201",
        assignment_title="HW1",
        filename="hw1.pdf",
        thread_id="thr_abc",
        policy_warning="AI is explicitly forbidden",
    )
    assert up["thread_id"] == "thr_abc"
    assert up["policy_warning"] == "AI is explicitly forbidden"
    mem1.close()

    # Re-opening must be completely idempotent
    mem2 = MemoryStore(db_path)
    assert mem2.get_approval(apr["id"])["thread_id"] == "thr_abc"
    assert mem2.get_submission(filename="hw1.pdf")["policy_warning"] == "AI is explicitly forbidden"

    # Calling record_submission_upload with empty thread_id/policy_warning preserves prior values
    up_keep = mem2.record_submission_upload(
        course_code="DS201",
        assignment_title="HW1 Revised",
        filename="hw1.pdf",
    )
    assert up_keep["thread_id"] == "thr_abc"
    assert up_keep["policy_warning"] == "AI is explicitly forbidden"
    assert up_keep["assignment_title"] == "HW1 Revised"

    # Calling create_approval without thread_id defaults to "" cleanly
    apr_legacy = mem2.create_approval(
        run_id="r2",
        tool_name="moodle_submit_draft",
        badge_key="moodle",
        risk_tier="confirm",
        title="Upload draft 2",
        summary="Upload hw2.pdf",
        args={"assign_id": "9002"},
    )
    assert apr_legacy["thread_id"] == ""
    mem2.close()


def test_adapter_bind_tools_variants_and_scripted_tool_loop() -> None:
    reg = _sample_registry()
    prov = _RecordingProvider([
        LLMResponse(
            text="",
            tool_calls=[ToolCall(id="call_1", name="course_search", args={"query": "gradient descent"})],
            provider_used="gemini",
            model_used="gemini-3.1-flash-lite-preview",
        ),
        LLMResponse(
            text="Gradient descent minimizes loss [DS201 · Slides · Page 4].",
            provider_used="gemini",
            model_used="gemini-3.1-flash-lite-preview",
        ),
    ])
    model = FallbackChatModel(provider=prov, registry=reg, system_prompt="Base rules.")

    # Scope to a single tool by name; original model remains unscoped
    scoped = model.bind_tools(["course_search"])
    ai_1 = scoped.invoke([
        SystemMessage(content="Extra manifest"),
        HumanMessage(content="Explain gradient descent"),
    ])
    assert isinstance(ai_1, AIMessage)
    assert len(ai_1.tool_calls) == 1
    assert ai_1.tool_calls[0]["name"] == "course_search"
    assert ai_1.tool_calls[0]["args"] == {"query": "gradient descent"}
    assert prov.calls[0]["tool_names"] == ["course_search"]
    assert prov.calls[0]["allow_tools"] is True
    assert "Base rules." in prov.calls[0]["system_prompt"]
    assert "Extra manifest" in prov.calls[0]["system_prompt"]

    # ToolMessage without explicit .name still resolves tool_name from prior AIMessage.tool_calls
    tool_msg = ToolMessage(
        content=json.dumps({"ok": True, "summary": "Found 1 hit", "data": {"hits": [{"locator": "Page 4"}]}}),
        tool_call_id="call_1",
    )
    ai_2 = scoped.invoke([HumanMessage(content="Explain gradient descent"), ai_1, tool_msg])
    assert "Gradient descent minimizes loss" in ai_2.content
    sent_tool_msg = prov.calls[1]["messages"][-1]
    assert sent_tool_msg.role == "tool"
    assert sent_tool_msg.tool_name == "course_search"
    assert sent_tool_msg.tool_payload["data"]["hits"][0]["locator"] == "Page 4"

    # Binding LangChain @tool & OpenAI dict without double-prefixing [READ]
    @tool
    def local_ping(target: str) -> str:
        """Ping a target host."""
        return target

    bound_mixed = model.bind_tools([local_ping, reg.get("course_search").to_openai_tool()])
    bound_mixed.invoke([HumanMessage(content="ping")])
    call_tools = prov.calls[-1]["openai_tools"]
    assert [t["function"]["name"] for t in call_tools] == ["local_ping", "course_search"]
    course_desc = call_tools[1]["function"]["description"]
    assert course_desc.startswith("[READ] ") and "[READ] [READ]" not in course_desc

    # tool_choice='none' disables tools on provider call
    no_tools = model.bind_tools(reg, tool_choice="none")
    no_tools.invoke([HumanMessage(content="just talk")])
    assert prov.calls[-1]["allow_tools"] is False

    # Binding ToolRegistry directly, list[ToolSpec], empty list [], and unknown name error
    bound_reg = model.bind_tools(reg)
    bound_reg.invoke([HumanMessage(content="use registry")])
    assert prov.calls[-1]["tool_names"] == ["course_search", "moodle_submit_draft"]
    assert prov.calls[-1]["allow_tools"] is True

    spec_only = model.bind_tools([reg.get("moodle_submit_draft")])
    spec_only.invoke([HumanMessage(content="use spec")])
    assert prov.calls[-1]["tool_names"] == ["moodle_submit_draft"]

    empty_bound = model.bind_tools([])
    empty_bound.invoke([HumanMessage(content="no tools")])
    assert prov.calls[-1]["allow_tools"] is False

    with pytest.raises(ValueError, match="Unknown tool"):
        model.bind_tools(["nonexistent_tool"])

    # Schema-only handler on ad-hoc bound tool returns clean error ToolResult instead of crashing
    schema_spec = bound_mixed.bound_registry.get("local_ping")
    assert schema_spec is not None
    schema_res = schema_spec.handler({"target": "localhost"})
    assert schema_res.ok is False and schema_res.error == "schema_only"


def test_adapter_content_variants_raw_cache_and_async_stream() -> None:
    class _OpaqueSentinel:
        def __init__(self, marker: str) -> None:
            self.marker = marker

    sentinel = _OpaqueSentinel("sig_opaque")
    prov = _RecordingProvider([
        LLMResponse(text="first", raw_message=sentinel, provider_used="gemini", model_used="m1"),
        LLMResponse(text="second", raw_message={"raw": [1, 2]}, provider_used="gemini", model_used="m1"),
        LLMResponse(text="third", provider_used="gemini", model_used="m1"),
        LLMResponse(text="async reply", provider_used="gemini", model_used="m1"),
        LLMResponse(text="stream reply", provider_used="gemini", model_used="m1"),
    ])
    model = FallbackChatModel(provider=prov, registry=_sample_registry())

    # Opaque raw_message stored via raw_ref stays JsonPlusSerializer-safe and replays exact object
    ai_opaque = model.invoke([
        HumanMessage(content=[{"type": "text", "text": "Part A"}, "Part B", {"type": "image_url", "url": "x"}]),
        ChatMessage(role="model", content="prior model turn"),
        ChatMessage(role="custom", content="prior user turn"),
    ])
    assert "raw_ref" in ai_opaque.additional_kwargs
    serde = JsonPlusSerializer()
    ai_opaque_rt = serde.loads_typed(serde.dumps_typed(ai_opaque))
    assert ai_opaque_rt.additional_kwargs["raw_ref"] == ai_opaque.additional_kwargs["raw_ref"]

    # Plain-text & malformed-JSON ToolMessage content + JSON-primitive raw_message
    ai_prim = model.invoke([
        HumanMessage(content="turn 2"),
        ai_opaque_rt,
        ToolMessage(content="plain ok", tool_call_id="c_plain", name="course_search"),
        ToolMessage(content="{not valid json", tool_call_id="c_badjson", name="course_search"),
    ])
    assert ai_prim.additional_kwargs["raw_message"] == {"raw": [1, 2]}
    sent_msgs = prov.calls[0]["messages"]
    assert sent_msgs[0].content == "Part A\nPart B"
    assert sent_msgs[1].role == "assistant"
    assert sent_msgs[2].role == "user"

    sent_turn2 = prov.calls[1]["messages"]
    assert sent_turn2[1].raw is sentinel
    assert sent_turn2[2].tool_payload == {"result": "plain ok"}
    assert sent_turn2[3].tool_payload == {"result": "{not valid json"}

    # Replaying JSON-primitive raw_message preserves it verbatim
    model.invoke([HumanMessage(content="turn 3"), ai_prim])
    assert prov.calls[2]["messages"][1].raw == {"raw": [1, 2]}

    # Async ainvoke() and synchronous stream() work through BaseChatModel
    ai_async = asyncio.run(model.ainvoke([HumanMessage(content="async check")]))
    assert ai_async.content == "async reply"

    chunks = list(model.stream([HumanMessage(content="stream check")]))
    assert "".join(str(c.content) for c in chunks) == "stream reply"


def test_adapter_gemini_thought_signature_replay_and_sqlite_serde() -> None:
    sig_bytes = b"encrypted_thought_signature_v3"
    raw_content = types.Content(
        role="model",
        parts=[
            types.Part(
                function_call=types.FunctionCall(name="course_search", args={"query": "SVD"}),
                thought_signature=sig_bytes,
            )
        ],
    )
    prov = _RecordingProvider(
        [
            LLMResponse(
                text="",
                tool_calls=[ToolCall(id="gc_1", name="course_search", args={"query": "SVD"})],
                raw_message=raw_content,
                thought="Need to check SVD slides.",
                provider_used="gemini",
                model_used="gemini-3.1-flash-lite-preview",
            ),
            LLMResponse(text="SVD factors A = U S V^T.", provider_used="gemini", model_used="gemini-3.1-flash-lite-preview"),
        ]
    )
    model = FallbackChatModel(provider=prov, registry=_sample_registry())
    ai_1 = model.invoke([HumanMessage(content="What is SVD?")])

    # Simulate SqliteSaver checkpoint round-trip via JsonPlusSerializer
    serde = JsonPlusSerializer()
    typed_payload = serde.dumps_typed(ai_1)
    rehydrated_ai = serde.loads_typed(typed_payload)

    model.invoke([
        HumanMessage(content="What is SVD?"),
        rehydrated_ai,
        ToolMessage(content='{"ok": true, "hits": []}', tool_call_id="gc_1", name="course_search"),
    ])
    replayed_llm_msg = prov.calls[1]["messages"][1]
    assert replayed_llm_msg.raw_model == "gemini-3.1-flash-lite-preview"
    assert isinstance(replayed_llm_msg.raw, types.Content)
    assert replayed_llm_msg.raw.parts[0].thought_signature == sig_bytes

    # Verify GeminiProvider._build_contents preserves exact Content on same model
    # and falls back to skip_thought_signature_validator on a different Gemini model
    gp_same = GeminiProvider.__new__(GeminiProvider)
    gp_same.model_name = "gemini-3.1-flash-lite-preview"
    gp_same._types = types
    contents_same = gp_same._build_contents(prov.calls[1]["messages"])
    assert contents_same[1].parts[0].thought_signature == sig_bytes

    gp_other = GeminiProvider.__new__(GeminiProvider)
    gp_other.model_name = "gemini-3.5-flash"
    gp_other._types = types
    contents_other = gp_other._build_contents(prov.calls[1]["messages"])
    assert contents_other[1].parts[0].thought_signature == b"skip_thought_signature_validator"


def test_adapter_failover_cooldowns_and_unconfigured_honesty(tmp_path: Path) -> None:
    p_503 = _FailProvider("gemini", "m-503", "503 UNAVAILABLE high demand")
    p_402 = _FailProvider("gemini", "m-402", "402 insufficient credit balance")
    p_429 = _FailProvider("gemini", "m-429", "429 RESOURCE_EXHAUSTED quota")
    p_404 = _FailProvider("gemini", "m-404", "404 model_not_found deprecated")
    p_ok = _OkProvider("gemini", "m-ok", reply="healthy")
    switches: list[tuple[str, str, str, float]] = []

    router = DynamicFallbackProvider(
        [
            ("gemini", "m-503", lambda: p_503),
            ("gemini", "m-402", lambda: p_402),
            ("gemini", "m-429", lambda: p_429),
            ("gemini", "m-404", lambda: p_404),
            ("gemini", "m-ok", lambda: p_ok),
        ],
        auto_fallback=True,
        on_switch=lambda a, b, kind, cd: switches.append((a, b, kind, cd)),
    )
    chat = FallbackChatModel(provider=router, registry=_sample_registry())

    res1 = chat.invoke([HumanMessage(content="hi")])
    assert "healthy (gemini:m-ok)" in res1.content
    assert [s[2] for s in switches] == ["transient", "credit", "rate_limit", "not_found"]

    # Cooldowns stay active on second call -> jumps straight to m-ok
    res2 = chat.invoke([HumanMessage(content="hi again")])
    assert "healthy (gemini:m-ok)" in res2.content
    assert p_503.calls == 1 and p_402.calls == 1 and p_429.calls == 1 and p_404.calls == 1 and p_ok.calls == 2

    # 401 auth error skips entire failing provider and fails over to next configured provider
    g1 = _FailProvider("gemini", "g1", "401 API_KEY_INVALID")
    g2 = _FailProvider("gemini", "g2", "401 API_KEY_INVALID")
    groq_ok = _OkProvider("groq", "llama-3.3-70b-versatile", reply="cross")
    cross_router = DynamicFallbackProvider([
        ("gemini", "g1", lambda: g1),
        ("gemini", "g2", lambda: g2),
        ("groq", "llama-3.3-70b-versatile", lambda: groq_ok),
    ])
    cross_chat = FallbackChatModel(provider=cross_router)
    res_cross = cross_chat.invoke([HumanMessage(content="test cross")])
    assert "cross (groq:llama-3.3-70b-versatile)" in res_cross.content
    assert g1.calls == 1 and g2.calls == 0

    # UnconfiguredProvider fails honestly with LLMNotConfiguredError
    cfg = UniMateConfig(
        root_dir=tmp_path,
        data_dir=tmp_path,
        db_path=tmp_path / "u.db",
        provider="unconfigured",
    )
    unconf_chat = build_chat_model(cfg)
    assert isinstance(unconf_chat.provider, UnconfiguredProvider)
    with pytest.raises(LLMNotConfiguredError):
        unconf_chat.invoke([HumanMessage(content="hello")])

    # Stop sequence handling
    stop_model = FallbackChatModel(provider=_RecordingProvider([LLMResponse(text="alpha STOP beta")]))
    stopped = stop_model.invoke([HumanMessage(content="cut")], stop=["STOP"])
    assert stopped.content == "alpha"
