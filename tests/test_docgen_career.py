"""Real end-to-end tests for HTML->PDF, LaTeX->PDF (TinyTeX), PPTX decks, and career_workspace_op."""

from __future__ import annotations

import tempfile
from pathlib import Path

import fitz  # type: ignore[import-untyped]
from PIL import Image
from pptx import Presentation  # type: ignore[import-untyped]

from core.docgen import find_latex_binary
from core.events import EventBus
from core.memory import MemoryStore
from core.policy import PolicyEngine
from core.tools import RiskTier, ToolRegistry
from tools.assignment_tools import build_assignment_tools


def test_real_html_latex_and_pptx_deliverables() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        mem = MemoryStore(tmp / "test.db")
        try:
            bus = EventBus()
            reg = ToolRegistry()
            reg.register_many(build_assignment_tools(mem, data_dir=tmp, bus=bus))
            pol = PolicyEngine(mem, reg, bus)

            # Create a real PNG chart in workspace
            ws = tmp / "workspaces" / "CS101" / "A1"
            ws.mkdir(parents=True, exist_ok=True)
            chart_path = ws / "chart.png"
            Image.new("RGB", (320, 200), (56, 189, 248)).save(chart_path, "PNG")

            # 1. HTML -> PDF (real Chromium / Edge render)
            html_content = (
                "<!doctype html><html><head><style>"
                "body{font-family:Arial;padding:24px;} h1{color:#1d4ed8;}"
                "</style></head><body><h1>Experiment Report</h1>"
                "<p>Accuracy reached 95.4%.</p><img src='chart.png' width='200'/></body></html>"
            )
            pol.execute_or_queue(
                "workspace_file_op",
                {"assign_id": "A1", "course_code": "CS101", "op": "write", "rel_path": "report.html", "content": html_content},
                run_id="r1",
                step=1,
            )
            r_html = pol.execute_or_queue(
                "report_build_document",
                {"assign_id": "A1", "course_code": "CS101", "source_md_path": "report.html", "output_format": "pdf", "output_name": "html_out.pdf"},
                run_id="r1",
                step=2,
            )
            assert r_html.status == "executed", r_html.summary
            html_pdf = Path(r_html.llm_payload["data"]["output_path"])
            assert html_pdf.is_file() and html_pdf.read_bytes()[:5] == b"%PDF-"
            with fitz.open(str(html_pdf)) as doc:
                assert len(doc) >= 1 and "Experiment Report" in doc[0].get_text()

            # 2. Markdown -> PPTX (native multi-slide deck with table & local image)
            slides_md = (
                "# AI Project Deck\n### Group 1\nNotes: Opening remarks.\n\n---\n\n"
                "## Results Summary\n"
                "- Baseline: 81.0%\n"
                "- Tuned Model: 95.4%\n\n---\n\n"
                "## Metrics Table\n"
                "| Model | F1 |\n|---|---|\n| Ridge | 0.89 |\n| MLP | 0.95 |\n\n---\n\n"
                "## Loss Curve\n"
                "- Converged smoothly in 12 epochs\n"
                "![Chart](chart.png)\n"
            )
            pol.execute_or_queue(
                "workspace_file_op",
                {"assign_id": "A1", "course_code": "CS101", "op": "write", "rel_path": "deck.md", "content": slides_md},
                run_id="r1",
                step=3,
            )
            r_pptx = pol.execute_or_queue(
                "report_build_document",
                {
                    "assign_id": "A1",
                    "course_code": "CS101",
                    "source_md_path": "deck.md",
                    "output_format": "pptx",
                    "output_name": "project_deck.pptx",
                    "theme": "academic_navy",
                },
                run_id="r1",
                step=4,
            )
            assert r_pptx.status == "executed", r_pptx.summary
            pptx_path = Path(r_pptx.llm_payload["data"]["output_path"])
            prs = Presentation(str(pptx_path))
            assert len(prs.slides) == 4
            assert prs.slides[0].notes_slide.notes_text_frame.text == "Opening remarks."
            assert any(sh.has_table for sh in prs.slides[2].shapes)
            assert any(sh.shape_type == 13 for sh in prs.slides[3].shapes)  # PICTURE

            # 3. LaTeX -> PDF via real TinyTeX (if available on machine)
            if find_latex_binary("pdflatex"):
                good_tex = (
                    r"\documentclass{article}" + "\n"
                    r"\begin{document}" + "\n"
                    r"\section*{Hello LaTeX}" + "\n"
                    r"Linear regression loss: $L(w) = \|Xw - y\|_2^2$." + "\n"
                    r"\end{document}" + "\n"
                )
                pol.execute_or_queue(
                    "workspace_file_op",
                    {"assign_id": "A1", "course_code": "CS101", "op": "write", "rel_path": "paper.tex", "content": good_tex},
                    run_id="r1",
                    step=5,
                )
                r_tex = pol.execute_or_queue(
                    "report_build_document",
                    {"assign_id": "A1", "course_code": "CS101", "source_md_path": "paper.tex", "output_format": "pdf", "output_name": "paper.pdf"},
                    run_id="r1",
                    step=6,
                )
                assert r_tex.status == "executed", r_tex.summary
                tex_pdf = Path(r_tex.llm_payload["data"]["output_path"])
                assert tex_pdf.is_file() and tex_pdf.read_bytes()[:5] == b"%PDF-"
                with fitz.open(str(tex_pdf)) as doc:
                    assert "Hello LaTeX" in doc[0].get_text()

                # Broken LaTeX returns structured compiler log for self-correction
                bad_tex = r"\documentclass{article}\begin{document}\undefinedmacro\end{document}"
                pol.execute_or_queue(
                    "workspace_file_op",
                    {"assign_id": "A1", "course_code": "CS101", "op": "write", "rel_path": "broken.tex", "content": bad_tex},
                    run_id="r1",
                    step=7,
                )
                r_bad = pol.execute_or_queue(
                    "report_build_document",
                    {"assign_id": "A1", "course_code": "CS101", "source_md_path": "broken.tex", "output_format": "pdf", "output_name": "broken.pdf"},
                    run_id="r1",
                    step=8,
                )
                assert r_bad.status == "error"
                assert "Undefined control sequence" in r_bad.llm_payload.get("data", {}).get("log", "") or "Undefined" in r_bad.summary
        finally:
            mem.close()


def test_career_workspace_op_cv_tailor_compile_and_jail() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        mem = MemoryStore(tmp / "career.db")
        try:
            bus = EventBus()
            reg = ToolRegistry()
            reg.register_many(build_assignment_tools(mem, data_dir=tmp, bus=bus))
            pol = PolicyEngine(mem, reg, bus)

            r_init = pol.execute_or_queue("career_workspace_op", {"op": "init"}, run_id="rc", step=1)
            assert r_init.status == "executed"

            r_esc = pol.execute_or_queue(
                "career_workspace_op",
                {"op": "read", "rel_path": "../../etc/passwd"},
                run_id="rc",
                step=2,
            )
            assert r_esc.status == "error"

            cv_html = "<html><body><h1>Alex Tan</h1><p>Python, PyTorch, LangGraph</p></body></html>"
            r_w = pol.execute_or_queue(
                "career_workspace_op",
                {"op": "write", "rel_path": "cv_ai.html", "content": cv_html},
                run_id="rc",
                step=3,
            )
            assert r_w.status == "executed" and r_w.risk_tier == RiskTier.REVERSIBLE

            r_r = pol.execute_or_queue(
                "career_workspace_op",
                {"op": "read", "rel_path": "cv_ai.html"},
                run_id="rc",
                step=4,
            )
            assert r_r.status == "executed" and r_r.risk_tier == RiskTier.READ
            assert "Alex Tan" in r_r.llm_payload["data"]["content"]

            r_cmp = pol.execute_or_queue(
                "career_workspace_op",
                {"op": "compile_cv", "rel_path": "cv_ai.html", "output_name": "Alex_AI_CV.pdf"},
                run_id="rc",
                step=5,
            )
            assert r_cmp.status == "executed", r_cmp.summary
            cv_pdf = Path(r_cmp.llm_payload["data"]["abs_path"])
            assert cv_pdf.is_file() and cv_pdf.read_bytes()[:5] == b"%PDF-"

            ok_undo, _ = pol.undo(r_cmp.audit_id)
            assert ok_undo is True and not cv_pdf.exists()
        finally:
            mem.close()
