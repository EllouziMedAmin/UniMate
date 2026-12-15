"""Real end-to-end tests for HTML->PDF, LaTeX->PDF (TinyTeX), PPTX decks, and career_workspace_op."""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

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



def test_career_md_to_pdf_and_report_inline_and_career_lookup() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        mem = MemoryStore(tmp / "career_pdf.db")
        try:
            bus = EventBus()
            reg = ToolRegistry()
            reg.register_many(build_assignment_tools(mem, data_dir=tmp, bus=bus))
            pol = PolicyEngine(mem, reg, bus)

            # 1. career_workspace_op write .md -> compile_cv -> PDF directly
            r_w = pol.execute_or_queue(
                "career_workspace_op",
                {"op": "write", "rel_path": "resume_template.md", "content": "# Alex Tan\n\n- Python, PyTorch, SQL\n"},
                run_id="r_cmd",
                step=1,
            )
            assert r_w.status == "executed"

            r_cmp = pol.execute_or_queue(
                "career_workspace_op",
                {"op": "compile_cv", "rel_path": "resume_template.md", "output_name": "Alex_Resume.pdf"},
                run_id="r_cmd",
                step=2,
            )
            assert r_cmp.status == "executed", r_cmp.summary
            pdf1 = Path(r_cmp.llm_payload["data"]["abs_path"])
            assert pdf1.is_file() and pdf1.read_bytes()[:5] == b"%PDF-"

            # 2. report_build_document resolves data/career/*.md AND supports inline source_content without assign_id
            r_rep1 = pol.execute_or_queue(
                "report_build_document",
                {"source_md_path": "data/career/resume_template.md", "output_format": "pdf", "output_name": "Alex_Via_Report.pdf"},
                run_id="r_cmd",
                step=3,
            )
            assert r_rep1.status == "executed", r_rep1.summary
            pdf2 = Path(r_rep1.llm_payload["data"]["output_path"])
            assert pdf2.is_file() and pdf2.read_bytes()[:5] == b"%PDF-"

            r_rep2 = pol.execute_or_queue(
                "report_build_document",
                {"source_content": "# Inline One-Step Report\n\nGenerated cleanly.", "output_format": "pdf", "output_name": "OneStep.pdf"},
                run_id="r_cmd",
                step=4,
            )
            assert r_rep2.status == "executed", r_rep2.summary
            pdf3 = Path(r_rep2.llm_payload["data"]["output_path"])
            assert pdf3.is_file() and pdf3.read_bytes()[:5] == b"%PDF-"
        finally:
            mem.close()


def test_local_file_access_confirm_gate_security_and_import() -> None:
    import fitz

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        ext_dir = tmp / "user_downloads"
        ext_dir.mkdir()
        sample_pdf = ext_dir / "Sample_Resume.pdf"
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Mohamed Amine Ellouzi - Data Science Student - Python PyTorch SQL")
        doc.save(str(sample_pdf))
        doc.close()

        mem = MemoryStore(tmp / "local_access.db")
        try:
            bus = EventBus()
            reg = ToolRegistry()
            reg.register_many(build_assignment_tools(mem, data_dir=tmp / "data", bus=bus))
            pol = PolicyEngine(mem, reg, bus)

            # Security blocklist rejects sensitive files/dirs immediately before queueing approval
            for bad in (
                str(tmp / ".env"),
                str(tmp / "moodle_config.json"),
                str(tmp / ".ssh" / "id_rsa"),
                r"C:\Windows\System32\drivers\etc\hosts",
            ):
                r_bad = pol.execute_or_queue("local_file_access", {"op": "read", "path": bad}, run_id="r_sec", step=1)
                assert r_bad.status == "denied"
                assert mem.list_approvals(status="pending") == []

            # Safe user file queues CONFIRM approval first (quotes stripped transparently)
            r_q = pol.execute_or_queue(
                "local_file_access",
                {"op": "read", "path": f'"{sample_pdf}"'},
                run_id="r_lfa",
                step=1,
            )
            assert r_q.status == "pending_approval"
            assert r_q.risk_tier == RiskTier.CONFIRM
            assert r_q.approval is not None
            assert "Sample_Resume.pdf" in r_q.approval["title"]

            out = pol.approve(r_q.approval["id"])
            assert out.status == "executed"
            assert "Mohamed Amine Ellouzi" in out.llm_payload["data"]["content"]

            # Folder list after approval
            r_list_q = pol.execute_or_queue("local_file_access", {"op": "list", "path": str(ext_dir)}, run_id="r_lfa", step=2)
            assert r_list_q.status == "pending_approval"
            out_list = pol.approve(r_list_q.approval["id"])
            assert out_list.status == "executed"
            assert any(e["name"] == "Sample_Resume.pdf" for e in out_list.llm_payload["data"]["entries"])

            # Import to career copies to data/career/ AND returns extracted text
            r_imp_q = pol.execute_or_queue(
                "local_file_access",
                {"op": "import_to_career", "path": str(sample_pdf)},
                run_id="r_lfa",
                step=3,
            )
            assert r_imp_q.status == "pending_approval"
            out_imp = pol.approve(r_imp_q.approval["id"])
            assert out_imp.status == "executed"
            copied = Path(out_imp.llm_payload["data"]["abs_path"])
            assert copied.is_file()
            assert "Data Science Student" in out_imp.llm_payload["data"]["content"]
        finally:
            mem.close()


def test_long_term_memory_threads_and_ui_preview_attach() -> None:
    import fitz
    from PySide6.QtWidgets import QApplication, QPushButton
    from tools.workspace_tools import build_workspace_tools
    from ui.companion_window import MascotWindow, _FilePreviewDialog

    _app = QApplication.instance() or QApplication([])

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        mem = MemoryStore(tmp / "mem_threads.db")
        try:
            # 1. Long-term memory tools + formatting
            reg = ToolRegistry()
            reg.register_many(build_workspace_tools(mem))
            pol = PolicyEngine(mem, reg, EventBus())

            r_rem = pol.execute_or_queue(
                "memory_remember",
                {"category": "skills", "key": "core_stack", "value": "Python, PyTorch, LangGraph, R"},
                run_id="r_m",
                step=1,
            )
            assert r_rem.status == "executed"
            block = mem.format_long_term_memory_block()
            assert "<long_term_memory>" in block
            assert "core_stack: Python, PyTorch, LangGraph, R" in block

            ok_undo, _ = pol.undo(r_rem.audit_id)
            assert ok_undo is True
            assert mem.list_user_memories() == []

            mem.upsert_user_memory(category="profile", key="name", value="Amine")

            # 2. Multi-conversation themed threads isolation + auto-title
            c1 = mem.create_conversation(title="New conversation", theme="Career & CV")
            c2 = mem.create_conversation(title="New conversation", theme="Coursework")
            mem.add_message(role="user", content="Help me draft my DS internship CV", thread_id=c1["id"])
            mem.add_message(role="assistant", content="Sure, let's check your resume.", thread_id=c1["id"])
            mem.add_message(role="user", content="Explain CS301 backtracking", thread_id=c2["id"])

            assert len(mem.list_messages(limit=20, thread_id=c1["id"])) == 2
            assert len(mem.list_messages(limit=20, thread_id=c2["id"])) == 1
            assert mem.get_conversation(c1["id"])["title"].startswith("Help me draft my DS")

            # 3. Offscreen Qt: Preview/Open/Folder buttons, _FilePreviewDialog PDF render, attach & threads
            sample_pdf = tmp / "Preview_CV.pdf"
            doc = fitz.open()
            doc.new_page().insert_text((72, 72), "CV Preview Page 1")
            doc.save(str(sample_pdf))
            doc.close()

            win = MascotWindow(initial_size=112, runtime=None)
            win.runtime = SimpleNamespace(
                memory=mem,
                config=SimpleNamespace(root_dir=tmp, data_dir=tmp),
                registry=reg,
                provider=SimpleNamespace(provider_id="test", model_name="fake"),
                speech=SimpleNamespace(is_loaded=False),
                watcher=SimpleNamespace(enabled=True),
                lecture_mgr=SimpleNamespace(is_recording=False),
                tts=SimpleNamespace(is_speaking=False, default_voice="Kore"),
                get_moodle_status=lambda: {"configured": False},
                get_active_thread_id=lambda: c1["id"],
                list_conversations=lambda: mem.list_conversations(),
                switch_conversation=lambda tid: mem.list_messages(limit=30, thread_id=tid),
                list_long_term_memories=lambda: mem.list_user_memories(),
            )
            d = win.drawer
            d.refresh_conversations()
            assert d.cmb_thread.count() >= 2
            d._insert_attached_path(str(sample_pdf))
            assert str(sample_pdf) in d.input_box.text()

            d.add_chat_message("assistant", f"Your CV PDF is ready at `{sample_pdf}`.")
            btn_texts = {b.text() for b in d.chat_scroll.widget().findChildren(QPushButton)}
            assert {"Preview", "Open", "Folder"} <= btn_texts

            dlg = _FilePreviewDialog(sample_pdf, d)
            assert dlg.body_area.widget() is not None
            dlg.close()

            d.refresh_hub_settings()
            assert "1 remembered fact(s)" in d.lbl_mem_summary.text()
            win.close()
        finally:
            mem.close()



def test_latex_cv_template_compiles_with_tinytex_and_nonblocking_ui() -> None:
    import shutil
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from tools.assignment_tools import _markdown_to_html
    from ui.companion_window import MascotWindow

    _app = QApplication.instance() or QApplication([])

    # 1. Markdown links render as proper anchor tags (never raw [label](url)) in cv_style HTML
    html_cv = _markdown_to_html(
        "# Jane Doe\n[LinkedIn](https://linkedin.com/in/janedoe) | [GitHub](https://github.com/janedoe)\n\n### SKILLS\n- Python\n",
        Path("."),
        cv_style=True,
    )
    assert '<a href="https://linkedin.com/in/janedoe">LinkedIn</a>' in html_cv
    assert "[LinkedIn](" not in html_cv

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        mem = MemoryStore(tmp / "cv_tmpl.db")
        try:
            bus = EventBus()
            reg = ToolRegistry()
            reg.register_many(build_assignment_tools(mem, data_dir=tmp, bus=bus))
            pol = PolicyEngine(mem, reg, bus)

            # 2. get_cv_template returns verified TinyTeX LaTeX free of missing/broken packages
            has_latex = find_latex_binary("auto") is not None
            pdf_out = tmp / "dummy.pdf"
            if not has_latex:
                pdf_out.write_bytes(b"%PDF-1.4\n")
            step_idx = 1
            for style in ("classic", "academic", "modern"):
                r_tmpl = pol.execute_or_queue(
                    "career_workspace_op", {"op": "get_cv_template", "style": style}, run_id="r_tpl", step=step_idx
                )
                step_idx += 1
                assert r_tmpl.status == "executed"
                data = r_tmpl.llm_payload["data"]
                assert data["style"] == style
                assert set(data["available_styles"]) == {"classic", "academic", "modern"}
                tex = data["template"]
                assert "\\documentclass" in tex
                assert "fontawesome5" not in tex and "microtype" not in tex and "titlesec" not in tex

                if has_latex:
                    rel_tex = f"{style}_cv.tex"
                    r_w = pol.execute_or_queue(
                        "career_workspace_op",
                        {"op": "write", "rel_path": rel_tex, "content": tex},
                        run_id="r_tpl",
                        step=step_idx,
                    )
                    step_idx += 1
                    assert r_w.status == "executed"
                    r_cmp = pol.execute_or_queue(
                        "career_workspace_op",
                        {"op": "compile_cv", "rel_path": rel_tex, "output_name": f"{style}_CV.pdf"},
                        run_id="r_tpl",
                        step=step_idx,
                    )
                    step_idx += 1
                    assert r_cmp.status == "executed", f"{style} failed: {r_cmp.summary}"
                    pdf_out = Path(r_cmp.llm_payload["data"]["abs_path"])
                    assert pdf_out.is_file() and pdf_out.read_bytes()[:5] == b"%PDF-"
                    assert r_cmp.llm_payload["data"]["page_count"] == 1

            # 3. Inline New Conversation card & non-modal side-by-side preview window never freeze UI
            win = MascotWindow(initial_size=112, runtime=None)
            win.runtime = SimpleNamespace(
                memory=mem,
                config=SimpleNamespace(root_dir=tmp, data_dir=tmp),
                registry=reg,
                provider=SimpleNamespace(provider_id="test", model_name="fake"),
                speech=SimpleNamespace(is_loaded=False),
                watcher=SimpleNamespace(enabled=True),
                lecture_mgr=SimpleNamespace(is_recording=False),
                tts=SimpleNamespace(is_speaking=False, default_voice="Kore"),
                get_moodle_status=lambda: {"configured": False},
                get_active_thread_id=lambda: str(mem.get_pref("active_thread_id", "default") or "default"),
                list_conversations=lambda: mem.list_conversations(),
                new_conversation=lambda title="New conversation", theme="General": (
                    mem.set_pref("active_thread_id", mem.create_conversation(title=title, theme=theme)["id"])
                ),
                switch_conversation=lambda tid: mem.list_messages(limit=30, thread_id=tid),
                list_long_term_memories=lambda: mem.list_user_memories(),
            )
            d = win.drawer
            d.show()
            assert d.new_thread_bar.isHidden()
            d.btn_new_thread.click()
            assert not d.new_thread_bar.isHidden()
            d.inp_new_title.setText("LaTeX Resume")
            d.cmb_new_theme.setCurrentIndex(max(0, d.cmb_new_theme.findData("Career & CV")))
            d.btn_nt_create.click()
            assert d.new_thread_bar.isHidden()
            assert "LaTeX Resume" in d.cmb_thread.currentText()

            if pdf_out.name != "dummy.pdf":
                prev_win = d._open_file_preview(pdf_out)
                assert prev_win.isModal() is False
                assert bool(prev_win.windowFlags() & Qt.WindowStaysOnTopHint)
                assert prev_win in d._preview_windows
                prev_win.close()

            win.close()
        finally:
            mem.close()


def test_rich_html_report_templates_and_inline_html_autodetect() -> None:
    import fitz  # type: ignore[import-untyped]
    from core.docgen import get_latex_cv_template

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        mem = MemoryStore(tmp / "html_reports.db")
        try:
            bus = EventBus()
            reg = ToolRegistry()
            reg.register_many(build_assignment_tools(mem, data_dir=tmp, bus=bus))
            pol = PolicyEngine(mem, reg, bus)

            step_idx = 1
            for style, expected_text in (
                ("executive", "System Architecture"),
                ("academic", "Analytical Findings"),
            ):
                r_tpl = pol.execute_or_queue(
                    "report_build_document",
                    {"get_template": style},
                    run_id="r_html",
                    step=step_idx,
                )
                step_idx += 1
                assert r_tpl.status == "executed"
                assert not r_tpl.undoable
                tpl_data = r_tpl.llm_payload["data"]
                assert tpl_data["style"] == style
                assert tpl_data["available_styles"] == ["executive", "academic"]
                html_str = tpl_data["template"]
                assert "@page" in html_str and "<svg" in html_str

                # One-step inline compilation WITHOUT source_md_path
                r_pdf = pol.execute_or_queue(
                    "report_build_document",
                    {
                        "source_content": html_str,
                        "output_format": "pdf",
                        "output_name": f"{style}_Report.pdf",
                    },
                    run_id="r_html",
                    step=step_idx,
                )
                step_idx += 1
                assert r_pdf.status == "executed", r_pdf.summary
                pdf_path = Path(r_pdf.llm_payload["data"]["output_path"])
                assert pdf_path.is_file() and pdf_path.read_bytes()[:5] == b"%PDF-"
                if style == "executive":
                    assert r_pdf.llm_payload["data"]["page_count"] >= 2
                with fitz.open(str(pdf_path)) as doc:
                    extracted = "\n".join(page.get_text("text") for page in doc)
                assert expected_text in extracted
                assert "<!DOCTYPE" not in extracted and "<style>" not in extracted

            # HTML written under an accidental .md path must still render natively via Chromium
            r_write = pol.execute_or_queue(
                "workspace_file_op",
                {
                    "assign_id": "general",
                    "course_code": "GEN",
                    "op": "write",
                    "rel_path": "accidental.md",
                    "content": (
                        "<!DOCTYPE html><html><head><style>@page{size:A4;margin:12mm;}"
                        ".hero{background:#0f766e;color:#fff;padding:12px;}</style></head>"
                        "<body><div class='hero'><h1>Rendered Banner</h1></div></body></html>"
                    ),
                },
                run_id="r_html",
                step=step_idx,
            )
            step_idx += 1
            assert r_write.status == "executed"

            r_acc = pol.execute_or_queue(
                "report_build_document",
                {
                    "source_md_path": "accidental.md",
                    "output_format": "pdf",
                    "output_name": "Accidental_HTML.pdf",
                },
                run_id="r_html",
                step=step_idx,
            )
            step_idx += 1
            assert r_acc.status == "executed", r_acc.summary
            acc_pdf = Path(r_acc.llm_payload["data"]["output_path"])
            assert acc_pdf.is_file() and acc_pdf.read_bytes()[:5] == b"%PDF-"
            with fitz.open(str(acc_pdf)) as doc:
                acc_text = "\n".join(page.get_text("text") for page in doc)
            assert "Rendered Banner" in acc_text
            assert "<div" not in acc_text and "<style>" not in acc_text

            # Inline LaTeX WITHOUT source_md_path must auto-detect .tex and compile via TinyTeX
            if find_latex_binary("auto") is not None:
                r_tex = pol.execute_or_queue(
                    "report_build_document",
                    {
                        "source_content": get_latex_cv_template("classic"),
                        "output_format": "pdf",
                        "output_name": "Inline_Classic_CV.pdf",
                    },
                    run_id="r_html",
                    step=step_idx,
                )
                assert r_tex.status == "executed", r_tex.summary
                tex_pdf = Path(r_tex.llm_payload["data"]["output_path"])
                assert tex_pdf.is_file() and tex_pdf.read_bytes()[:5] == b"%PDF-"
                assert r_tex.llm_payload["data"]["page_count"] == 1
        finally:
            mem.close()
