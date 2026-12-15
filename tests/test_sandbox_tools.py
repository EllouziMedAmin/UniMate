"""Verification tests for SPEC-02: Tier-1 Sandbox, Assignment Workspace Tools & Voice Calibrator.

Runnable via `pytest tests/test_sandbox_tools.py` or `python tests/test_sandbox_tools.py`.
"""

from __future__ import annotations

import base64
import json
import shutil
import sys
import tempfile
import unittest.mock as mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.events import Event, EventBus, EventType
from core.memory import MemoryStore
from core.policy import PolicyEngine
from core.style import (
    calibrate_markdown,
    extract_voice_fingerprint,
    lint_markdown_style,
    lock_protected_spans,
    restore_protected_spans,
)
from core.tools import RiskTier, ToolRegistry
from tools.assignment_tools import build_assignment_tools

# Minimal valid 1x1 red PNG
_TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)


def _make_env(tmp_dir: Path) -> tuple[MemoryStore, EventBus, ToolRegistry, PolicyEngine, list[Event]]:
    mem = MemoryStore(tmp_dir / "test.db")
    bus = EventBus()
    events: list[Event] = []
    bus.subscribe(None, events.append)
    reg = ToolRegistry()
    reg.register_many(build_assignment_tools(mem, data_dir=tmp_dir, bus=bus))
    pol = PolicyEngine(mem, reg, bus)
    return mem, bus, reg, pol, events


def test_workspace_file_op_jail_and_undo() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        mem, _, _, pol, events = _make_env(tmp)
        try:
            # Init workspace
            r_init = pol.execute_or_queue(
                "workspace_file_op",
                {"assign_id": "a1", "course_code": "DSC201", "op": "init"},
                run_id="r1",
                step=1,
            )
            assert r_init.status == "executed", r_init.summary

            # Path traversal attempts must be blocked
            for bad_path in ("../secret.txt", "../../etc/passwd", "sub/../../escape.py", "/abs/path.txt"):
                r_bad = pol.execute_or_queue(
                    "workspace_file_op",
                    {
                        "assign_id": "a1",
                        "course_code": "DSC201",
                        "op": "write",
                        "rel_path": bad_path,
                        "content": "hack",
                    },
                    run_id="r1",
                    step=2,
                )
                assert r_bad.status == "error"
                assert "Path escapes assignment workspace." in r_bad.llm_payload.get("error", "")

            # Write v1
            r_w1 = pol.execute_or_queue(
                "workspace_file_op",
                {
                    "assign_id": "a1",
                    "course_code": "DSC201",
                    "op": "write",
                    "rel_path": "src/main.py",
                    "content": "x = 1\nprint(x)\n",
                    "thread_id": "t_demo",
                },
                run_id="r1",
                step=3,
            )
            assert r_w1.status == "executed"
            assert r_w1.undoable is True
            arts = mem.list_artifacts(assign_id="a1", course_code="DSC201")
            assert len(arts) == 1 and arts[0]["rel_path"] == "src/main.py" and len(arts[0]["sha256"]) == 64
            assert any(e.type == EventType.ARTIFACT_UPDATED for e in events)

            # Patch v1 -> v2
            r_p = pol.execute_or_queue(
                "workspace_file_op",
                {
                    "assign_id": "a1",
                    "course_code": "DSC201",
                    "op": "patch",
                    "rel_path": "src/main.py",
                    "target": "x = 1",
                    "replacement": "x = 42",
                },
                run_id="r1",
                step=4,
            )
            assert r_p.status == "executed"
            r_read = pol.execute_or_queue(
                "workspace_file_op",
                {"assign_id": "a1", "course_code": "DSC201", "op": "read", "rel_path": "src/main.py"},
                run_id="r1",
                step=5,
            )
            assert "x = 42" in r_read.llm_payload["data"]["content"]

            # Undo patch -> restores v1
            ok_u1, _ = pol.undo(r_p.audit_id)
            assert ok_u1
            r_read2 = pol.execute_or_queue(
                "workspace_file_op",
                {"assign_id": "a1", "course_code": "DSC201", "op": "read", "rel_path": "src/main.py"},
                run_id="r1",
                step=6,
            )
            assert "x = 1" in r_read2.llm_payload["data"]["content"]

            # Undo initial write -> removes file & artifact
            ok_u2, _ = pol.undo(r_w1.audit_id)
            assert ok_u2
            assert mem.list_artifacts(assign_id="a1", course_code="DSC201") == []
        finally:
            mem.close()


def test_sandbox_python_ipynb_sql_timeout_missing_and_confirm() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        mem, _, _, pol, _ = _make_env(tmp)
        try:
            # Detect runtimes (READ)
            r_det = pol.execute_or_queue(
                "sandbox_execute",
                {"assign_id": "a2", "course_code": "DSC201", "mode": "detect"},
                run_id="r2",
                step=1,
            )
            assert r_det.status == "executed"
            assert r_det.risk_tier == RiskTier.READ
            assert r_det.llm_payload["data"]["runtimes"]["python"]["available"] is True

            # Python script generating an output file
            pol.execute_or_queue(
                "workspace_file_op",
                {
                    "assign_id": "a2",
                    "course_code": "DSC201",
                    "op": "write",
                    "rel_path": "calc.py",
                    "content": (
                        "from pathlib import Path\n"
                        "Path('result.txt').write_text('sum=55\\n', encoding='utf-8')\n"
                        "print('hello_python')\n"
                    ),
                },
                run_id="r2",
                step=2,
            )
            r_py = pol.execute_or_queue(
                "sandbox_execute",
                {"assign_id": "a2", "course_code": "DSC201", "mode": "python", "entry_file": "calc.py"},
                run_id="r2",
                step=3,
            )
            assert r_py.status == "executed", r_py.summary
            assert "hello_python" in r_py.llm_payload["data"]["stdout"]
            assert "result.txt" in r_py.llm_payload["data"]["generated_files"]

            # Jupyter notebook (.ipynb) execution
            nb = {
                "cells": [
                    {"cell_type": "code", "metadata": {}, "source": ["val = 6 * 7\n"], "outputs": [], "execution_count": None},
                    {"cell_type": "code", "metadata": {}, "source": ["print(f'nb_ans={val}')\n"], "outputs": [], "execution_count": None},
                ],
                "metadata": {},
                "nbformat": 4,
                "nbformat_minor": 5,
            }
            pol.execute_or_queue(
                "workspace_file_op",
                {
                    "assign_id": "a2",
                    "course_code": "DSC201",
                    "op": "write",
                    "rel_path": "analysis.ipynb",
                    "content": json.dumps(nb),
                },
                run_id="r2",
                step=4,
            )
            r_nb = pol.execute_or_queue(
                "sandbox_execute",
                {"assign_id": "a2", "course_code": "DSC201", "mode": "ipynb", "entry_file": "analysis.ipynb"},
                run_id="r2",
                step=5,
            )
            assert r_nb.status == "executed", r_nb.summary
            assert "nb_ans=42" in r_nb.llm_payload["data"]["stdout"]

            # SQLite script execution
            pol.execute_or_queue(
                "workspace_file_op",
                {
                    "assign_id": "a2",
                    "course_code": "DSC201",
                    "op": "write",
                    "rel_path": "query.sql",
                    "content": (
                        "CREATE TABLE scores(name TEXT, pts INT);\n"
                        "INSERT INTO scores VALUES ('Ada', 98), ('Linus', 95);\n"
                        "SELECT name, pts FROM scores ORDER BY pts DESC;\n"
                    ),
                },
                run_id="r2",
                step=6,
            )
            r_sql = pol.execute_or_queue(
                "sandbox_execute",
                {"assign_id": "a2", "course_code": "DSC201", "mode": "sql", "entry_file": "query.sql"},
                run_id="r2",
                step=7,
            )
            assert r_sql.status == "executed", r_sql.summary
            assert '"name": "Ada"' in r_sql.llm_payload["data"]["stdout"]

            # Infinite loop killed cleanly on timeout
            pol.execute_or_queue(
                "workspace_file_op",
                {
                    "assign_id": "a2",
                    "course_code": "DSC201",
                    "op": "write",
                    "rel_path": "hang.py",
                    "content": "import time\nwhile True:\n    time.sleep(0.1)\n",
                },
                run_id="r2",
                step=8,
            )
            r_to = pol.execute_or_queue(
                "sandbox_execute",
                {
                    "assign_id": "a2",
                    "course_code": "DSC201",
                    "mode": "python",
                    "entry_file": "hang.py",
                    "timeout_s": 2,
                },
                run_id="r2",
                step=9,
            )
            assert r_to.status == "error"
            assert r_to.llm_payload["data"]["timed_out"] is True

            # Missing runtime honesty (octave-cli mocked absent)
            pol.execute_or_queue(
                "workspace_file_op",
                {
                    "assign_id": "a2",
                    "course_code": "DSC201",
                    "op": "write",
                    "rel_path": "sim.m",
                    "content": "disp(1+1);\n",
                },
                run_id="r2",
                step=10,
            )
            orig_which = shutil.which
            with mock.patch("core.sandbox.shutil.which", side_effect=lambda name: None if "octave" in name else orig_which(name)):
                r_oct = pol.execute_or_queue(
                    "sandbox_execute",
                    {"assign_id": "a2", "course_code": "DSC201", "mode": "octave", "entry_file": "sim.m"},
                    run_id="r2",
                    step=11,
                )
            assert r_oct.status == "error"
            assert r_oct.llm_payload["data"]["missing_runtime"] is True
            assert "octave-cli" in r_oct.llm_payload["data"]["install_hint"]

            # Custom mode MUST pause for CONFIRM approval
            r_custom = pol.execute_or_queue(
                "sandbox_execute",
                {
                    "assign_id": "a2",
                    "course_code": "DSC201",
                    "mode": "custom",
                    "command": f'"{sys.executable}" -c "print(\'approved_custom\')"',
                },
                run_id="r2",
                step=12,
            )
            assert r_custom.status == "pending_approval"
            assert r_custom.risk_tier == RiskTier.CONFIRM
            assert r_custom.approval is not None
            r_app = pol.approve(r_custom.approval["id"])
            assert r_app.status == "executed", r_app.summary
            assert "approved_custom" in r_app.llm_payload["data"]["stdout"]
        finally:
            mem.close()


def test_rubric_manage_and_report_builder() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        mem, _, _, pol, events = _make_env(tmp)
        try:
            # Rubric set -> update_status -> undo
            items = [
                {"id": "r1", "criterion": "Implement regression", "points": 50, "target_file": "calc.py", "check_type": "test"},
                {"id": "r2", "criterion": "Write report with plot", "points": 50, "target_file": "report.md", "check_type": "report"},
            ]
            r_set = pol.execute_or_queue(
                "rubric_manage",
                {"assign_id": "a3", "course_code": "DSC201", "op": "set", "items": items},
                run_id="r3",
                step=1,
            )
            assert r_set.status == "executed"
            assert len(r_set.llm_payload["data"]["rubric"]) == 2
            assert any(e.type == EventType.RUBRIC_UPDATED for e in events)

            r_upd = pol.execute_or_queue(
                "rubric_manage",
                {"assign_id": "a3", "course_code": "DSC201", "op": "update_status", "items": [{"id": "r1", "status": "passed"}]},
                run_id="r3",
                step=2,
            )
            assert r_upd.status == "executed"
            assert r_upd.llm_payload["data"]["rubric"][0]["status"] == "passed"

            ok_undo, _ = pol.undo(r_upd.audit_id)
            assert ok_undo
            r_get = pol.execute_or_queue(
                "rubric_manage",
                {"assign_id": "a3", "course_code": "DSC201", "op": "get"},
                run_id="r3",
                step=3,
            )
            assert r_get.llm_payload["data"]["rubric"][0]["status"] == "pending"

            # Prepare Markdown report + embedded PNG plot
            pol.execute_or_queue(
                "workspace_file_op",
                {"assign_id": "a3", "course_code": "DSC201", "op": "init"},
                run_id="r3",
                step=4,
            )
            ws_dir = tmp / "workspaces" / "DSC201" / "a3"
            (ws_dir / "plots").mkdir(parents=True, exist_ok=True)
            (ws_dir / "plots" / "loss.png").write_bytes(base64.b64decode(_TINY_PNG_B64))

            pol.execute_or_queue(
                "workspace_file_op",
                {
                    "assign_id": "a3",
                    "course_code": "DSC201",
                    "op": "write",
                    "rel_path": "report.md",
                    "content": (
                        "# Lab 3 Report\n\n"
                        "## Methodology\n\n"
                        "- Trained ridge regression on standardized features.\n"
                        "- Evaluated cross-validation RMSE.\n\n"
                        "![Training Loss](plots/loss.png)\n\n"
                        "```python\nprint('ok')\n```\n"
                    ),
                },
                run_id="r3",
                step=5,
            )

            # Build DOCX
            r_docx = pol.execute_or_queue(
                "report_build_document",
                {
                    "assign_id": "a3",
                    "course_code": "DSC201",
                    "source_md_path": "report.md",
                    "output_format": "docx",
                    "output_name": "lab3_report",
                },
                run_id="r3",
                step=6,
            )
            assert r_docx.status == "executed", r_docx.summary
            docx_path = Path(r_docx.llm_payload["data"]["output_path"])
            assert docx_path.exists() and docx_path.stat().st_size > 1000

            # Build PDF (when PyMuPDF is installed)
            try:
                import pymupdf  # noqa: F401
                has_fitz = True
            except ImportError:
                try:
                    import fitz  # noqa: F401
                    has_fitz = True
                except ImportError:
                    has_fitz = False

            if has_fitz:
                r_pdf = pol.execute_or_queue(
                    "report_build_document",
                    {
                        "assign_id": "a3",
                        "course_code": "DSC201",
                        "source_md_path": "report.md",
                        "output_format": "pdf",
                        "output_name": "lab3_report",
                    },
                    run_id="r3",
                    step=7,
                )
                assert r_pdf.status == "executed", r_pdf.summary
                pdf_path = Path(r_pdf.llm_payload["data"]["output_path"])
                assert pdf_path.exists() and pdf_path.read_bytes().startswith(b"%PDF")
        finally:
            mem.close()


def test_voice_calibrator_lock_integrity_and_revert() -> None:
    with tempfile.TemporaryDirectory() as td:
        samples_dir = Path(td) / "voice_samples"
        samples_dir.mkdir()
        (samples_dir / "essay1.md").write_text(
            "I tested two models on the dataset. First, I scaled the features cleanly. "
            "Then I compared validation errors across folds, and ridge won by a clear margin.",
            encoding="utf-8",
        )
        fp = extract_voice_fingerprint(samples_dir)
        assert fp.sample_count == 1 and fp.avg_sentence_len > 0

        draft = (
            "# Results\n\n"
            "In today's fast-paced world, it is important to note that we delve into the intricate tapestry of "
            "regularization — furthermore, we utilize $L_2 = \\lambda \\|w\\|_2^2$ as shown in [DSC201 · Week4.pdf · Page 14]. "
            "Our accuracy reached 94.2% on https://example.edu/data.\n\n"
            "```python\nalpha = 0.01\n```\n"
        )

        # Deterministic linter detects clichés & em-dash
        lint = lint_markdown_style(draft)
        assert lint.cliche_count >= 4
        assert "delve" in lint.ai_cliche_hits
        assert lint.em_dash_count >= 1
        assert lint.needs_calibration is True

        # Lock/restore roundtrip
        locked, locks = lock_protected_spans(draft)
        assert len(locks) >= 5
        restored, ok, issues = restore_protected_spans(locked, locks)
        assert ok and not issues and restored == draft

        # Good rewriter: replaces prose while keeping every <<LOCK_n>> token intact
        def _good_rewriter(_sys: str, user_prompt: str) -> str:
            body = user_prompt.split("tokens intact:\n\n", 1)[1]
            return (
                body.replace("In today's fast-paced world, it is important to note that we delve into the intricate tapestry of", "We evaluate")
                .replace("— furthermore, we utilize", "using")
            )

        res_ok = calibrate_markdown(draft, voice_fingerprint=fp, rewriter=_good_rewriter)
        assert res_ok.changed is True
        assert res_ok.reverted is False
        assert res_ok.locked_spans_preserved == res_ok.locked_spans_total
        assert "$L_2 = \\lambda \\|w\\|_2^2$" in res_ok.text
        assert "[DSC201 · Week4.pdf · Page 14]" in res_ok.text
        assert "94.2%" in res_ok.text
        assert "```python\nalpha = 0.01\n```" in res_ok.text
        assert res_ok.after_report.cliche_count < res_ok.before_report.cliche_count

        # Tampered rewriter: drops <<LOCK_0>> -> MUST auto-revert to original draft
        def _bad_rewriter(_sys: str, user_prompt: str) -> str:
            body = user_prompt.split("tokens intact:\n\n", 1)[1]
            return body.replace("<<LOCK_0>>", "DROPPED_CODE_BLOCK")

        res_bad = calibrate_markdown(draft, voice_fingerprint=fp, rewriter=_bad_rewriter)
        assert res_bad.reverted is True
        assert res_bad.changed is False
        assert res_bad.text == draft
        assert res_bad.locked_spans_preserved == res_bad.locked_spans_total


def test_style_calibrate_text_tool_lint_and_calibrate() -> None:
    from core.llm import LLMProvider, LLMResponse

    class _StyleStubProvider(LLMProvider):
        provider_id = "stub"
        model_name = "stub-style"

        def generate(self, system_prompt, messages, registry, *, allow_tools=True):
            body = messages[-1].content.split("tokens intact:\n\n", 1)[1]
            rewritten = body.replace(
                "In today's fast-paced world, it is important to note that we delve into",
                "We analyze",
            )
            return LLMResponse(text=rewritten)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        mem = MemoryStore(tmp / "test.db")
        try:
            bus = EventBus()
            reg = ToolRegistry()
            reg.register_many(build_assignment_tools(mem, data_dir=tmp, bus=bus, provider=_StyleStubProvider()))
            pol = PolicyEngine(mem, reg, bus)
            pol.execute_or_queue(
                "workspace_file_op",
                {
                    "assign_id": "a_style",
                    "course_code": "DSC201",
                    "op": "write",
                    "rel_path": "draft.md",
                    "content": (
                        "In today's fast-paced world, it is important to note that we delve into "
                        "ridge regression with `alpha = 0.1`.\n"
                    ),
                },
                run_id="r_st",
                step=1,
            )
            r_lint = pol.execute_or_queue(
                "style_calibrate_text",
                {"action": "lint", "assign_id": "a_style", "course_code": "DSC201", "rel_path": "draft.md"},
                run_id="r_st",
                step=2,
            )
            assert r_lint.status == "executed"
            assert r_lint.risk_tier == RiskTier.READ
            assert r_lint.llm_payload["data"]["report"]["needs_calibration"] is True

            r_cal = pol.execute_or_queue(
                "style_calibrate_text",
                {"action": "calibrate", "assign_id": "a_style", "course_code": "DSC201", "rel_path": "draft.md"},
                run_id="r_st",
                step=3,
            )
            assert r_cal.status == "executed"
            assert r_cal.risk_tier == RiskTier.REVERSIBLE
            assert r_cal.undoable is True
            assert "We analyze ridge regression" in r_cal.llm_payload["data"]["text"]
            assert "`alpha = 0.1`" in r_cal.llm_payload["data"]["text"]
            sub = mem.get_submission_by_assign("a_style", "DSC201")
            assert sub is not None and sub["style_report"]["changed"] is True
            ok_undo, _ = pol.undo(r_cal.audit_id)
            assert ok_undo is True
        finally:
            mem.close()


if __name__ == "__main__":
    for fn in (
        test_workspace_file_op_jail_and_undo,
        test_sandbox_python_ipynb_sql_timeout_missing_and_confirm,
        test_rubric_manage_and_report_builder,
        test_voice_calibrator_lock_integrity_and_revert,
        test_style_calibrate_text_tool_lint_and_calibrate,
    ):
        fn()
        print(f"PASS {fn.__name__}")
    print("ALL SPEC-02 TESTS PASSED")
