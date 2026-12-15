"""Unit & integration tests for UniMate core brain, dynamic fallback, safety gate & Qt bridge."""

from __future__ import annotations

import ctypes
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if sys.platform == "win32":
    _sys32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
    for _dll in ("icudt.dll", "icuuc.dll", "icuin.dll"):
        _p = os.path.join(_sys32, _dll)
        if os.path.exists(_p):
            try:
                ctypes.WinDLL(_p)
            except OSError:
                pass
    os.environ.setdefault("QT_LOGGING_RULES", "qt.gui.icc.warning=false")

from core.agent import AgentLoop
from core.config import UniMateConfig
from core.events import EventBus
from core.llm import (
    DynamicFallbackProvider,
    LLMNotConfiguredError,
    LLMProvider,
    LLMResponse,
    ToolCall,
    build_llm_provider,
    classify_llm_error,
)
from core.memory import MemoryStore
from core.moodle import MoodleService
from core.policy import PolicyEngine
from core.runtime import create_runtime
from core.tools import RiskTier, ToolRegistry, ToolResult, ToolSpec
from tools import build_moodle_tools, build_workspace_tools


class _ScriptedStubProvider(LLMProvider):
    provider_id = "test-stub"
    model_name = "stub-v1"

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self._idx = 0

    def generate(self, system_prompt, messages, registry, *, allow_tools=True):
        sys_low = (system_prompt or "").lower()
        if "supervisor router" in sys_low:
            txt = (messages[-1].content if messages else "").lower()
            route = "assignment" if ("upload" in txt or "draft" in txt or "assignment" in txt) else "course"
            return LLMResponse(text=f'{{"route": "{route}", "assist_mode_override": "", "override_reason": ""}}')
        if "academic integrity policy scanner" in sys_low:
            return LLMResponse(text='{"ai_restricted": false, "snippet": ""}')
        if "socratic debrief coach" in sys_low:
            return LLMResponse(text="**Verified Artifact Summary:** Completed.\n\n**Socratic Check:** Why?")
        if self._idx < len(self._responses):
            r = self._responses[self._idx]
            self._idx += 1
            return r
        return LLMResponse(text="Done.")


def _tmp_cfg(tmp_dir: Path, **overrides) -> UniMateConfig:
    defaults = dict(
        root_dir=ROOT,
        data_dir=tmp_dir,
        db_path=tmp_dir / "test_unimate.db",
        provider="unconfigured",
        max_steps=6,
        socratic_default=True,
    )
    defaults.update(overrides)
    return UniMateConfig(**defaults)


def test_fresh_db_has_zero_demo_data() -> None:
    with tempfile.TemporaryDirectory() as td:
        rt = create_runtime(_tmp_cfg(Path(td)), provider=_ScriptedStubProvider([]))
        assert rt.memory.list_courses() == []
        assert rt.memory.list_deadlines() == []
        assert rt.memory.list_materials() == []
        assert rt.memory.list_calendar_events() == []
        assert rt.memory.list_notes() == []
        rt.shutdown()
    print("[PASS] test_fresh_db_has_zero_demo_data")


def test_unconfigured_fails_honestly() -> None:
    with tempfile.TemporaryDirectory() as td:
        prov = build_llm_provider(_tmp_cfg(Path(td), provider="unconfigured"))
        assert prov.provider_id == "unconfigured"
        try:
            prov.generate("sys", [], ToolRegistry())
            raise AssertionError("Expected LLMNotConfiguredError")
        except LLMNotConfiguredError:
            pass
    print("[PASS] test_unconfigured_fails_honestly")


def test_dynamic_fallback_provider() -> None:
    assert classify_llm_error(RuntimeError("503 UNAVAILABLE high demand")) == "transient"
    assert classify_llm_error(RuntimeError("429 RESOURCE_EXHAUSTED quota")) == "rate_limit"
    assert classify_llm_error(RuntimeError("402 insufficient credit balance")) == "credit"
    assert classify_llm_error(RuntimeError("404 NOT_FOUND deprecated")) == "not_found"
    assert classify_llm_error(RuntimeError("401 API_KEY_INVALID")) == "auth"

    class _FailProv(LLMProvider):
        def __init__(self, pid: str, mid: str, err: str) -> None:
            self.provider_id, self.model_name, self._err = pid, mid, err
            self.calls = 0
        def generate(self, system_prompt, messages, registry, *, allow_tools=True):
            self.calls += 1
            raise RuntimeError(self._err)

    class _OkProv(LLMProvider):
        def __init__(self, pid: str, mid: str) -> None:
            self.provider_id, self.model_name = pid, mid
            self.calls = 0
        def generate(self, system_prompt, messages, registry, *, allow_tools=True):
            self.calls += 1
            return LLMResponse(text=f"ok from {self.provider_id}:{self.model_name}")

    p1 = _FailProv("gemini", "m-503", "503 UNAVAILABLE")
    p2 = _FailProv("gemini", "m-402", "402 Payment Required: out of credits")
    p3 = _FailProv("gemini", "m-429", "429 RESOURCE_EXHAUSTED")
    p4 = _OkProv("gemini", "m-ok")
    switches: list[tuple[str, str, str, float]] = []

    router = DynamicFallbackProvider(
        [
            ("gemini", "m-503", lambda: p1),
            ("gemini", "m-402", lambda: p2),
            ("gemini", "m-429", lambda: p3),
            ("gemini", "m-ok", lambda: p4),
        ],
        auto_fallback=True,
        on_switch=lambda a, b, r, d: switches.append((a, b, r, d)),
    )
    reg = ToolRegistry()
    out1 = router.generate("sys", [], reg)
    assert out1.model_used == "m-ok"
    assert [s[2] for s in switches] == ["transient", "credit", "rate_limit"]

    out2 = router.generate("sys", [], reg)
    assert out2.model_used == "m-ok"
    assert p1.calls == 1 and p2.calls == 1 and p3.calls == 1 and p4.calls == 2

    g1 = _FailProv("gemini", "g1", "401 API_KEY_INVALID")
    g2 = _FailProv("gemini", "g2", "401 API_KEY_INVALID")
    cross = DynamicFallbackProvider([
        ("gemini", "g1", lambda: g1),
        ("gemini", "g2", lambda: g2),
        ("groq", "llama", lambda: _OkProv("groq", "llama")),
    ])
    assert cross.generate("sys", [], reg).provider_used == "groq"
    assert g1.calls == 1 and g2.calls == 0
    print("[PASS] test_dynamic_fallback_provider")


def test_memory_and_fts5() -> None:
    mem = MemoryStore(":memory:")
    note = mem.save_note(course_code="DS201", title="UniqueZebraTheorem", content_md="ZebraKernel alpha=0.5 C++?!")
    hits = mem.search_chunks("ZebraKernel (C++)?!")
    assert len(hits) == 1
    assert mem.delete_note(note["id"]) is True
    assert mem.search_chunks("ZebraKernel") == []
    mem.close()
    print("[PASS] test_memory_and_fts5")


def test_tool_schemas_and_gemini_compat() -> None:
    from google.genai import types  # type: ignore[import-untyped]

    with tempfile.TemporaryDirectory() as td:
        rt = create_runtime(_tmp_cfg(Path(td)), provider=_ScriptedStubProvider([]))
        try:
            reg = rt.registry
            assert len(reg.names()) == 51, f"Expected 51 tools, got {len(reg.names())}: {reg.names()}"
            assert len(reg.openai_tools()) == 51

            decls = [
                types.FunctionDeclaration(name=s.name, description=s.description, parameters_json_schema=s.parameters)
                for s in reg.list_specs()
            ]
            assert len(decls) == 51

            sub_spec = reg.get("moodle_submit_draft")
            assert sub_spec is not None
            _, err = sub_spec.validate_and_clean({"assign_id": "10"})
            assert err is not None and "Missing required" in err

            cal_spec = reg.get("calendar_list_events")
            assert cal_spec is not None
            cleaned, err = cal_spec.validate_and_clean({"days_ahead": "5", "unknown": 99})
            assert err is None and cleaned == {"days_ahead": 5}
        finally:
            rt.shutdown()
    print("[PASS] test_tool_schemas_and_gemini_compat")


def test_policy_3_tier_and_undo() -> None:
    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(":memory:")
        row, _ = mem.upsert_deadline(course_code="DSC201", title="Report 1", due_at="2026-12-15 23:59", deadline_id="d1")
        bus = EventBus()
        reg = ToolRegistry()
        reg.register_many(build_moodle_tools(mem, MoodleService(config=_tmp_cfg(Path(td)), memory=mem)))
        reg.register_many(build_workspace_tools(mem))
        executed_confirm = {"count": 0}
        reg.register(ToolSpec(
            name="test_confirm_action",
            description="Test confirm tool",
            parameters={"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]},
            risk_tier=RiskTier.CONFIRM,
            badge_key="moodle",
            handler=lambda a: (executed_confirm.__setitem__("count", executed_confirm["count"] + 1) or ToolResult(ok=True, summary=f"Ran on {a['target']}")),
        ))
        policy = PolicyEngine(mem, reg, bus)

        r1 = policy.execute_or_queue("moodle_list_deadlines", {"course_code": "DSC201"}, run_id="r1", step=1)
        assert r1.status == "executed" and not r1.undoable

        r2 = policy.execute_or_queue(
            "deadline_upsert",
            {"deadline_id": row["id"], "course_code": "DSC201", "title": "Report 1", "due_at": "2026-12-20 23:59"},
            run_id="r1",
            step=2,
        )
        assert r2.status == "executed" and r2.undoable
        assert mem.get_deadline("d1")["due_at"] == "2026-12-20 23:59"
        assert policy.undo(r2.audit_id)[0] is True
        assert mem.get_deadline("d1")["due_at"] == "2026-12-15 23:59"
        assert policy.undo(r2.audit_id)[0] is False

        r3 = policy.execute_or_queue("test_confirm_action", {"target": "x"}, run_id="r1", step=3)
        assert r3.status == "pending_approval" and executed_confirm["count"] == 0
        aid = r3.approval["id"]
        assert policy.approve(aid).status == "executed" and executed_confirm["count"] == 1
        assert policy.approve(aid).status == "denied" and executed_confirm["count"] == 1

        r4 = policy.execute_or_queue("test_confirm_action", {"target": "y"}, run_id="r1", step=4)
        assert policy.reject(r4.approval["id"])[0] is True and executed_confirm["count"] == 1
        mem.close()
    print("[PASS] test_policy_3_tier_and_undo")


def test_agent_loop_guards() -> None:
    dup_prov = _ScriptedStubProvider([
        LLMResponse(tool_calls=[ToolCall(id="c1", name="moodle_list_deadlines", args={})]),
        LLMResponse(tool_calls=[ToolCall(id="c2", name="moodle_list_deadlines", args={})]),
        LLMResponse(text="Done."),
    ])
    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(":memory:")
        bus = EventBus()
        reg = ToolRegistry()
        reg.register_many(build_moodle_tools(mem, MoodleService(config=_tmp_cfg(Path(td)), memory=mem)))
        pol = PolicyEngine(mem, reg, bus)
        loop = AgentLoop(config=_tmp_cfg(Path(td)), provider=dup_prov, registry=reg, policy=pol, memory=mem, bus=bus)
        out = loop.run("check")
        assert out.status == "completed" and len(mem.list_audit()) == 1
        mem.close()

    class _Runaway(LLMProvider):
        provider_id = "test-stub"
        model_name = "runaway"
        def __init__(self):
            self.n = 0
        def generate(self, system_prompt, messages, registry, *, allow_tools=True):
            if not allow_tools:
                return LLMResponse(text="Stopped.")
            self.n += 1
            return LLMResponse(tool_calls=[ToolCall(id=f"r{self.n}", name="course_search", args={"query": f"q{self.n}"})])

    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(":memory:")
        bus = EventBus()
        reg = ToolRegistry()
        reg.register_many(build_workspace_tools(mem))
        pol = PolicyEngine(mem, reg, bus)
        loop = AgentLoop(config=_tmp_cfg(Path(td), max_steps=3), provider=_Runaway(), registry=reg, policy=pol, memory=mem, bus=bus)
        out = loop.run("loop")
        assert out.status == "max_steps" and out.steps == 3
        mem.close()
    print("[PASS] test_agent_loop_guards")


def test_qt_minimal_ui_lifecycle(preview_out: Path | None = None) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QPainter, QPixmap
    from PySide6.QtWidgets import QApplication

    from ui.companion_window import MascotWindow
    from ui.states import MascotState

    app = QApplication.instance() or QApplication(sys.argv)
    stub = _ScriptedStubProvider([
        LLMResponse(
            tool_calls=[
                ToolCall(id="t1", name="notes_save", args={"course_code": "DSC", "title": "Lecture Note", "content_md": "Key points."}),
                ToolCall(id="t2", name="moodle_submit_draft", args={"assign_id": "10", "file_path": "C:/nonexistent.pdf"}),
            ],
        ),
        LLMResponse(text="Saved your note. Confirm below to upload the draft."),
    ])

    with tempfile.TemporaryDirectory() as td:
        rt = create_runtime(_tmp_cfg(Path(td)), provider=stub)
        win = MascotWindow(initial_size=112, runtime=rt)
        try:
            for w in (win, win.dock, win.bubble, win.drawer):
                w.setAttribute(Qt.WA_DontShowOnScreen, True)

            assert list(win.drawer.tabs.keys()) == ["chat", "dashboard", "assignments", "settings"]
            win.drawer.select_tab("dashboard")  # renders the Dashboard from the real (empty) runtime
            assert win.drawer.stack.currentWidget() is win.drawer.dashboard_page
            win.drawer.select_tab("assignments")
            assert win.drawer.stack.currentWidget() is win.drawer.assignments_page
            win.drawer.select_tab("settings")
            assert win.drawer.stack.currentIndex() == 3

            if preview_out is not None:
                win.drawer.show()
                win.drawer.select_tab("chat")
                app.processEvents()
                pm_empty = QPixmap(win.drawer.size())
                pm_empty.fill(Qt.transparent)
                win.drawer.render(pm_empty)

                win.drawer.select_tab("settings")
                app.processEvents()
                pm_set = QPixmap(win.drawer.size())
                pm_set.fill(Qt.transparent)
                win.drawer.render(pm_set)

                win.dock.show()
                app.processEvents()
                pm_dock = QPixmap(win.dock.size())
                pm_dock.fill(Qt.transparent)
                win.dock.render(pm_dock)

            res = rt.submit_prompt("Save note and upload draft").result(timeout=10)
            assert res.status == "awaiting_approval"

            deadline = time.perf_counter() + 3.0
            while time.perf_counter() < deadline:
                app.processEvents()
                if win.drawer._current_approval_id and win.canvas.state == MascotState.NEEDS_APPROVAL:
                    break
                time.sleep(0.01)

            assert win.drawer._current_approval_id != ""
            assert win.canvas.state == MascotState.NEEDS_APPROVAL
            assert len(win.drawer._undo_buttons) == 1

            if preview_out is not None:
                win.drawer.select_tab("chat")
                app.processEvents()
                pm_active = QPixmap(win.drawer.size())
                pm_active.fill(Qt.transparent)
                win.drawer.render(pm_active)

                w_d, h_d = win.drawer.width(), win.drawer.height()
                sheet = QPixmap(w_d * 3 + 32, h_d + 24)
                sheet.fill(QColor("#1e2028"))
                p = QPainter(sheet)
                p.drawPixmap(8, 12, pm_empty)
                p.drawPixmap(16 + w_d, 12, pm_active)
                p.drawPixmap(24 + w_d * 2, 12, pm_set)
                p.drawPixmap(120, h_d - 96, pm_dock)
                p.end()
                preview_out.parent.mkdir(parents=True, exist_ok=True)
                sheet.save(str(preview_out))

            # Inline Undo works
            first_audit = next(iter(win.drawer._undo_buttons.keys()))
            assert rt.undo_async(first_audit).result(timeout=5)[0] is True
            for _ in range(25):
                app.processEvents()
                if not win.drawer._undo_buttons[first_audit].isEnabled():
                    break
                time.sleep(0.01)
            assert win.drawer._undo_buttons[first_audit].text() == "Undone"

            # Reject clears inline approval bar
            assert rt.reject_async(win.drawer._current_approval_id).result(timeout=5)[0] is True
            for _ in range(25):
                app.processEvents()
                if not win.drawer._current_approval_id:
                    break
                time.sleep(0.01)
            assert win.drawer._current_approval_id == ""
        finally:
            win.quit_app()
            app.processEvents()
    print("[PASS] test_qt_minimal_ui_lifecycle")


def main() -> int:
    preview = Path(os.environ["UNIMATE_UI_PREVIEW"]) if os.environ.get("UNIMATE_UI_PREVIEW") else None
    test_fresh_db_has_zero_demo_data()
    test_unconfigured_fails_honestly()
    test_dynamic_fallback_provider()
    test_memory_and_fts5()
    test_tool_schemas_and_gemini_compat()
    test_policy_3_tier_and_undo()
    test_agent_loop_guards()
    test_qt_minimal_ui_lifecycle(preview_out=preview)
    print("ALL PHASE 1 CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
