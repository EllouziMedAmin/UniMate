"""Unit & integration tests for Ticket 03: Policy Advisory (Option C), Rubric Critic & Socratic Debrief."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core.config import UniMateConfig
from core.events import EventBus, EventType
from core.graph import (
    DEFAULT_MAX_CRITIQUE_ITERS,
    SUBGRAPH_TOOLS,
    UniMateSupervisor,
)
from core.assignment_nodes import SOCRATIC_WITHHELD_ASSIGNMENT_TOOLS
from core.lecture import LectureSessionManager
from core.llm import LLMMessage, LLMProvider, LLMResponse, ToolCall
from core.memory import MemoryStore
from core.moodle import MoodleService
from core.policy import PolicyEngine
from core.speech import ParakeetEngine
from core.tools import ToolRegistry
from tools import build_lecture_tools, build_moodle_tools, build_workspace_tools


class _ScriptedAssignmentProvider(LLMProvider):
    provider_id = "stub"
    model_name = "stub-assign-v1"

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    @staticmethod
    def _simulate_router(messages: list[LLMMessage]) -> LLMResponse:
        txt = (messages[-1].content if messages else "").lower()
        mode = ""
        reason = ""
        if "quiz me" in txt or "don't write code" in txt:
            mode = "socratic"
            reason = "Student asked for quiz-only guidance without code."
        elif "only fix syntax" in txt or "no explanation" in txt:
            mode = "direct"
            reason = "Student opted out of explanation/debrief for this turn."
        return LLMResponse(
            text=json.dumps({"route": "assignment", "assist_mode_override": mode, "override_reason": reason})
        )

    @staticmethod
    def _simulate_policy(messages: list[LLMMessage]) -> LLMResponse:
        txt = messages[-1].content if messages else ""
        low = txt.lower()
        if "explicitly forbidden" in low:
            return LLMResponse(text=json.dumps({"ai_restricted": True, "snippet": "AI is explicitly forbidden"}))
        if "strictly forbidden" in low:
            return LLMResponse(
                text=json.dumps({"ai_restricted": True, "snippet": "Generative AI is strictly forbidden"})
            )
        return LLMResponse(text='{"ai_restricted": false, "snippet": ""}')

    def generate(
        self,
        system_prompt: str,
        messages: list[LLMMessage],
        registry: ToolRegistry,
        *,
        allow_tools: bool = True,
    ) -> LLMResponse:
        call_info = {
            "system_prompt": system_prompt,
            "messages": list(messages),
            "tool_names": registry.names(),
            "allow_tools": allow_tools,
        }
        sys_low = system_prompt.lower()
        if "supervisor router" in sys_low:
            return self._simulate_router(messages)
        if "academic integrity policy scanner" in sys_low:
            return self._simulate_policy(messages)
        self.calls.append(call_info)
        return self._handler(call_info, len(self.calls))


def _make_assignment_env(
    tmp_path: Path,
    provider: LLMProvider,
) -> tuple[UniMateConfig, MemoryStore, ToolRegistry, EventBus, PolicyEngine]:
    cfg = UniMateConfig(
        root_dir=tmp_path,
        data_dir=tmp_path / "data",
        db_path=tmp_path / "data" / "unimate.db",
        provider="unconfigured",
    )
    mem = MemoryStore(cfg.db_path)
    mem.upsert_moodle_course(moodle_id="201", code="DS201", name="Data Science 201")
    bus = EventBus()
    moodle = MoodleService(config=cfg, memory=mem)
    speech = ParakeetEngine(cfg.root_dir)
    lec = LectureSessionManager(memory=mem, bus=bus, speech=speech, notes_dir=cfg.data_dir / "notes")
    reg = ToolRegistry()
    reg.register_many(build_moodle_tools(mem, moodle))
    reg.register_many(build_workspace_tools(mem))
    reg.register_many(build_lecture_tools(mem, lec, flashcards_dir=cfg.data_dir / "flashcards"))
    pol = PolicyEngine(mem, reg, bus)
    return cfg, mem, reg, bus, pol


def test_policy_scanner_option_c_emits_persists_audits_and_continues(tmp_path: Path) -> None:
    def handler(call: dict[str, Any], _idx: int) -> LLMResponse:
        if "socratic debrief coach" in call["system_prompt"].lower():
            return LLMResponse(
                text=(
                    "**Verified Artifact Summary:** Draft note saved.\n\n"
                    "**Conceptual Walkthrough:** Grounded in [DS201 · HW2 Brief · p.1].\n\n"
                    "**Socratic Check:** How does ridge regularization reduce variance?"
                )
            )
        last = call["messages"][-1]
        if last.role == "user":
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="save_1",
                        name="notes_save",
                        args={
                            "course_code": "DS201",
                            "title": "HW2 Outline",
                            "content_md": "OLS and Ridge outline",
                        },
                    )
                ]
            )
        return LLMResponse(text="Saved HW2 outline cleanly.")

    prov = _ScriptedAssignmentProvider(handler)
    cfg, mem, reg, bus, pol = _make_assignment_env(tmp_path, prov)
    advisories: list[dict[str, Any]] = []
    bus.subscribe(EventType.POLICY_ADVISORY, lambda ev: advisories.append(ev.payload))

    sup = UniMateSupervisor(config=cfg, memory=mem, registry=reg, policy=pol, bus=bus, provider=prov)
    res = sup.run_turn(
        "Check DS201 HW2 assignment brief (AI is explicitly forbidden on this coursework) and save an outline note.",
        thread_id="t_policy_opt_c",
    )

    assert res.status == "completed"
    assert res.route == "assignment"
    assert "AI is explicitly forbidden" in res.policy_warning
    # Option C keeps ALL registered assignment tools enabled and completes tool execution
    assert set(prov.calls[0]["tool_names"]) == (set(SUBGRAPH_TOOLS["assignment"]) & set(reg.names()))
    assert res.tool_steps == 1
    assert any("HW2 Outline" in k or "HW2_Outline" in k for k in res.artifacts) or len(mem.list_notes("DS201")) == 1

    # Emitted POLICY_ADVISORY once
    assert len(advisories) == 1
    assert "AI is explicitly forbidden" in advisories[0]["warning"]

    # Persisted pre-upload in `submissions` without marking submitted
    sub = mem.get_submission(course_code="DS201")
    assert sub is not None
    assert sub["status"] == "draft_ready"
    assert "AI is explicitly forbidden" in sub["policy_warning"]

    # Logged to `audit_log`
    audits = mem.list_audit(limit=20)
    assert any(a["tool_name"] == "policy_scanner" and a["status"] == "advisory" for a in audits)

    sup.close()
    mem.close()


def test_policy_scanner_detects_restriction_returned_from_tool_output(tmp_path: Path) -> None:
    brief_pdf_text = "Section 2: Generative AI is strictly forbidden for this lab report."

    def handler(call: dict[str, Any], _idx: int) -> LLMResponse:
        if "socratic debrief coach" in call["system_prompt"].lower():
            return LLMResponse(text="Debrief [DS201 · Lab1.pdf · p.1] — What happens when lambda -> 0?")
        last = call["messages"][-1]
        if last.role == "user":
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="read_brief",
                        name="course_search",
                        args={"query": "Lab 1 policy", "course_code": "DS201"},
                    )
                ]
            )
        return LLMResponse(text="Reviewed Lab 1 brief.")

    prov = _ScriptedAssignmentProvider(handler)
    cfg, mem, reg, bus, pol = _make_assignment_env(tmp_path, prov)
    mem.index_chunk(
        source_type="material",
        source_id="mat_lab1",
        course_code="DS201",
        title="Lab1.pdf",
        locator="p.1",
        content=brief_pdf_text,
    )
    advisories: list[dict[str, Any]] = []
    bus.subscribe(EventType.POLICY_ADVISORY, lambda ev: advisories.append(ev.payload))

    sup = UniMateSupervisor(config=cfg, memory=mem, registry=reg, policy=pol, bus=bus, provider=prov)
    res = sup.run_turn("Read my DS201 Lab 1 assignment instructions", thread_id="t_tool_policy")

    assert res.status == "completed"
    assert len(advisories) == 1
    assert "strictly forbidden" in res.policy_warning.lower()
    sub = mem.get_submission(course_code="DS201")
    assert sub is not None and "strictly forbidden" in sub["policy_warning"].lower()

    sup.close()
    mem.close()


def test_rubric_critic_retries_and_terminates_deterministically_at_cap(tmp_path: Path) -> None:
    # 1. Passing after 1 retry when stubbed critic fixes rubric on retry 1
    critic_calls = {"n": 0}

    def resolving_critic(state) -> dict[str, Any]:
        critic_calls["n"] += 1
        if critic_calls["n"] == 1:
            return {
                "passed": False,
                "blocking_fixes": ["Add residual variance plot section"],
                "rubric_items": [{"id": "r1", "label": "Residual Plot", "status": "failed"}],
            }
        return {
            "passed": True,
            "blocking_fixes": [],
            "rubric_items": [{"id": "r1", "label": "Residual Plot", "status": "passed", "passed": True}],
        }

    def retry_handler(call: dict[str, Any], _idx: int) -> LLMResponse:
        if "socratic debrief coach" in call["system_prompt"].lower():
            return LLMResponse(text="Summary [DS201 · HW2 · p.1] — Why check residual homoscedasticity?")
        last = call["messages"][-1]
        if "[Rubric Critic — Retry" in last.content:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="fix_note",
                        name="notes_save",
                        args={"course_code": "DS201", "title": "Residual Plot", "content_md": "Plot added."},
                    )
                ]
            )
        if last.role == "tool":
            return LLMResponse(text="Added residual plot section.")
        return LLMResponse(text="Initial draft complete.")

    prov = _ScriptedAssignmentProvider(retry_handler)
    cfg, mem, reg, bus, pol = _make_assignment_env(tmp_path, prov)
    rubric_events: list[dict[str, Any]] = []
    bus.subscribe(EventType.RUBRIC_UPDATED, lambda ev: rubric_events.append(ev.payload))

    sup = UniMateSupervisor(
        config=cfg,
        memory=mem,
        registry=reg,
        policy=pol,
        bus=bus,
        provider=prov,
        critic_fn=resolving_critic,
    )
    res_ok = sup.run_turn("Draft DS201 HW2 deliverable", thread_id="t_critic_pass", assist_mode="direct")
    assert res_ok.status == "completed"
    assert res_ok.critique_iter == 1
    assert res_ok.blocking_fixes == []
    assert critic_calls["n"] == 2
    assert len(rubric_events) == 2
    assert rubric_events[0]["passed"] is False and rubric_events[1]["passed"] is True
    sup.close()

    # 2. Unresolved rubric/execution failures terminate deterministically at critique_iter == 2
    exec_passes = {"n": 0}

    def always_fail_handler(call: dict[str, Any], _idx: int) -> LLMResponse:
        if "socratic debrief coach" not in call["system_prompt"].lower():
            exec_passes["n"] += 1
        return LLMResponse(text=f"Attempt #{exec_passes['n']}")

    prov_fail = _ScriptedAssignmentProvider(always_fail_handler)
    sup_fail = UniMateSupervisor(
        config=cfg,
        memory=mem,
        registry=reg,
        policy=pol,
        bus=bus,
        provider=prov_fail,
        max_critique_iters=DEFAULT_MAX_CRITIQUE_ITERS,
    )
    res_cap = sup_fail.run_turn(
        "Check my DS201 assignment submission against the rubric",
        thread_id="t_critic_cap",
        assist_mode="direct",
        initial_state={
            "rubric_items": [
                {"id": "r_test", "label": "Unit tests pass", "status": "failed", "fix": "Fix test_regression"},
            ],
            "last_exec_result": {"tool": "sandbox_execute", "ok": False, "exit_code": 1, "stderr": "AssertionError"},
        },
    )
    assert res_cap.status == "completed"
    assert res_cap.critique_iter == 2
    assert exec_passes["n"] == 3  # 1 initial + 2 retries
    assert any("Fix test_regression" in f for f in res_cap.blocking_fixes)
    assert any(a["tool_name"] == "rubric_critic" and a["status"] == "max_critique_iters" for a in mem.list_audit(limit=20))

    sup_fail.close()
    mem.close()


def test_assist_mode_preferences_socratic_withholding_and_direct_skip(tmp_path: Path) -> None:
    def handler(call: dict[str, Any], _idx: int) -> LLMResponse:
        last = call["messages"][-1]
        if last.role == "user" and "hallucinate upload" in last.content.lower():
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="bad_up",
                        name="moodle_submit_draft",
                        args={"assign_id": "10", "file_path": "/tmp/x.pdf"},
                    )
                ]
            )
        if last.role == "tool":
            return LLMResponse(text=f"Tool returned: {last.content}")
        return LLMResponse(text="Guided next step.")

    prov = _ScriptedAssignmentProvider(handler)
    cfg, mem, reg, bus, pol = _make_assignment_env(tmp_path, prov)

    # Default preference in SQLite is "do_then_teach"
    assert mem.get_pref("assist_mode") == "do_then_teach"
    assert mem.get_assist_mode() == "do_then_teach"

    # Switch persisted preference to "socratic": authoring/upload tools are withheld
    mem.set_assist_mode("socratic")
    sup = UniMateSupervisor(config=cfg, memory=mem, registry=reg, policy=pol, bus=bus, provider=prov)

    res_soc = sup.run_turn("Help me with assignment HW2", thread_id="t_mode_soc")
    assert res_soc.assist_mode == "socratic"
    bound_names = set(prov.calls[-1]["tool_names"])
    assert not (bound_names & SOCRATIC_WITHHELD_ASSIGNMENT_TOOLS)
    assert "moodle_submit_draft" not in bound_names
    assert "notes_save" not in bound_names
    assert "document_read_pages" in bound_names

    # Even if an LLM hallucinates a withheld authoring tool call, tools_node blocks execution
    res_guard = sup.run_turn("Assignment hallucinate upload test", thread_id="t_mode_soc_guard")
    assert "withheld in socratic assist_mode" in res_guard.reply

    # Switch persisted preference to "direct": full tools bound AND socratic_debrief skipped
    mem.set_assist_mode("direct")
    steps_direct: list[str] = []
    unsub = bus.subscribe(EventType.STEP_PROGRESS, lambda ev: steps_direct.append(ev.payload["node"]))
    res_dir = sup.run_turn(
        "Check assignment rubric",
        thread_id="t_mode_dir",
        initial_state={"artifacts": {"hw2.py": {"status": "verified"}}},
    )
    unsub()
    assert res_dir.assist_mode == "direct"
    assert set(prov.calls[-1]["tool_names"]) == (set(SUBGRAPH_TOOLS["assignment"]) & set(reg.names()))
    assert "assignment.socratic_debrief" not in steps_direct

    sup.close()
    mem.close()


def test_soft_intent_override_logs_audit_and_keeps_saved_pref(tmp_path: Path) -> None:
    def handler(call: dict[str, Any], _idx: int) -> LLMResponse:
        if "socratic debrief coach" in call["system_prompt"].lower():
            return LLMResponse(text="Debrief [DS201 · Lecture 1 · p.2] — What is gradient descent?")
        last = call["messages"][-1]
        if last.role == "user" and "Normal assignment" in last.content:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="n_norm",
                        name="notes_save",
                        args={"course_code": "DS201", "title": "HW2 Notes", "content_md": "Summary"},
                    )
                ]
            )
        if last.role == "tool":
            return LLMResponse(text="Saved HW2 notes.")
        return LLMResponse(text="Response ready.")

    prov = _ScriptedAssignmentProvider(handler)
    cfg, mem, reg, bus, pol = _make_assignment_env(tmp_path, prov)
    sup = UniMateSupervisor(config=cfg, memory=mem, registry=reg, policy=pol, bus=bus, provider=prov)

    # 1. Soft override to Socratic on a single turn
    r_soc = sup.run_turn("Just quiz me, don't write code on DS201 HW2", thread_id="t_override")
    assert r_soc.assist_mode == "socratic"
    assert r_soc.override_reason
    assert "moodle_submit_draft" not in prov.calls[-1]["tool_names"]
    assert mem.get_pref("assist_mode") == "do_then_teach"  # unchanged!

    # 2. Next turn on SAME thread reverts back to saved "do_then_teach"
    r_norm = sup.run_turn("Normal assignment draft note for DS201 HW2", thread_id="t_override")
    assert r_norm.assist_mode == "do_then_teach"
    assert r_norm.override_reason == ""
    assert (set(SUBGRAPH_TOOLS["assignment"]) & set(reg.names())) <= set(prov.calls[1]["tool_names"])

    # 3. Soft override to Direct on a single turn skips socratic_debrief
    steps_ov: list[str] = []
    unsub = bus.subscribe(EventType.STEP_PROGRESS, lambda ev: steps_ov.append(ev.payload["node"]))
    r_dir = sup.run_turn(
        "Only fix syntax, no explanation on my DS201 assignment script",
        thread_id="t_override",
        initial_state={"artifacts": {"script.py": {"status": "verified"}}},
    )
    unsub()
    assert r_dir.assist_mode == "direct"
    assert r_dir.override_reason
    assert "assignment.socratic_debrief" not in steps_ov
    assert mem.get_pref("assist_mode") == "do_then_teach"

    # Both overrides logged with override_reason in audit_log
    override_audits = [a for a in mem.list_audit(limit=20) if a["tool_name"] == "assist_mode_override"]
    assert len(override_audits) == 2
    assert all(a["result"].get("override_reason") for a in override_audits)

    sup.close()
    mem.close()


def test_socratic_debrief_in_do_then_teach_outputs_summary_citations_and_questions(tmp_path: Path) -> None:
    def handler(call: dict[str, Any], _idx: int) -> LLMResponse:
        if "socratic debrief coach" in call["system_prompt"].lower():
            # Intentionally return minimal stub text to also exercise deterministic debrief enrichment
            return LLMResponse(text="Debrief ready.")
        last = call["messages"][-1]
        if last.role == "user":
            return LLMResponse(
                tool_calls=[
                    ToolCall(id="cs_hw", name="course_search", args={"query": "SVD", "course_code": "DS201"}),
                    ToolCall(
                        id="ns_hw",
                        name="notes_save",
                        args={"course_code": "DS201", "title": "HW2 SVD", "content_md": "A = U S V^T"},
                    ),
                ]
            )
        return LLMResponse(text="Executed assignment research and saved draft note.")

    prov = _ScriptedAssignmentProvider(handler)
    cfg, mem, reg, bus, pol = _make_assignment_env(tmp_path, prov)
    mem.index_chunk(
        source_type="material",
        source_id="slides_w3",
        course_code="DS201",
        title="Lecture03_SVD.pdf",
        locator="p.12",
        content="Singular Value Decomposition factors A into U, Sigma, and V^T.",
    )

    steps_seen: list[str] = []
    tokens_seen: list[str] = []
    bus.subscribe(EventType.STEP_PROGRESS, lambda ev: steps_seen.append(ev.payload["node"]))
    bus.subscribe(EventType.TOKEN_DELTA, lambda ev: tokens_seen.append(ev.payload["text"]))

    sup = UniMateSupervisor(config=cfg, memory=mem, registry=reg, policy=pol, bus=bus, provider=prov)
    res = sup.run_turn("Research SVD and save draft notes for DS201 HW2", thread_id="t_debrief")

    assert res.status == "completed"
    assert res.assist_mode == "do_then_teach"
    assert steps_seen == [
        "supervisor.prepare",
        "supervisor.route",
        "assignment.policy_scanner",
        "assignment.agent",
        "assignment.tools",
        "assignment.agent",
        "assignment.rubric_critic",
        "assignment.socratic_debrief",
    ]
    assert "Verified Artifact Summary" in res.reply
    assert "[DS201 · Lecture03_SVD.pdf · p.12]" in res.reply
    assert "?" in res.reply
    assert "".join(tokens_seen)

    sup.close()
    mem.close()
