"""Unit and Qt widget tests for Markdown + LaTeX RichText chat rendering."""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel

from core.memory import MemoryStore
from core.notifications import build_turn_notification, format_notification_preview, strip_markdown_for_plain
from core.tools import ToolRegistry
from ui.rich_text import render_latex_to_data_uri, render_markdown_latex_html, render_notification_html


def test_markdown_formatting_and_code_protection() -> None:
    sample = (
        "Here are your deadlines:\n\n"
        "* **MAT314 Project 2**: Due 2026-12-22 12:00\n"
        "* Saved to `C:\\Users\\X1\\mail_123.eml`\n\n"
        "> Dear Professor,\n>\n> I hope this finds you well.\n\n"
        "```python\nprice = '$100'\nx = a + b\n```\n\n"
        "Budget is $100 and `$HOME` stays literal."
    )
    out = render_markdown_latex_html(sample)
    assert "<strong>MAT314 Project 2</strong>" in out
    assert "<ul>" in out and "<li>" in out
    assert "<blockquote>" in out
    assert "<code>C:\\Users\\X1\\mail_123.eml</code>" in out
    assert "<pre>" in out
    assert "$100" in out
    assert "<code>$HOME</code>" in out
    assert "data:image/png;base64," not in out


def test_latex_inline_display_and_fallback() -> None:
    uri, w, h = render_latex_to_data_uri(r"E = mc^2", display=False)
    assert uri is not None and uri.startswith("data:image/png;base64,")
    assert w > 0 and h > 0

    msg = (
        "Inline $E = mc^2$ and parens \\(\\alpha + \\beta\\).\n\n"
        "$$\\int_0^1 x^2\\,dx = \\frac{1}{3}$$\n\n"
        "\\[\\sum_{i=1}^n x_i\\]\n\n"
        "Matrix fallback: $$\\begin{bmatrix}1 & 0\\\\0 & 1\\end{bmatrix}$$"
    )
    out = render_markdown_latex_html(msg)
    assert out.count("data:image/png;base64,") >= 4
    # Matrix environment degrades cleanly without crashing
    assert "1" in out and "0" in out


def test_companion_drawer_renders_assistant_richtext_and_user_plaintext() -> None:
    from ui.companion_window import MascotWindow

    _app = QApplication.instance() or QApplication([])

    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "ui_rich.db")
        try:
            win = MascotWindow(initial_size=112, runtime=None)
            win.runtime = SimpleNamespace(
                memory=mem,
                config=SimpleNamespace(root_dir=Path(td), data_dir=Path(td)),
                registry=ToolRegistry(),
                provider=SimpleNamespace(provider_id="test", model_name="fake"),
                speech=SimpleNamespace(is_loaded=False),
                watcher=SimpleNamespace(enabled=True),
                lecture_mgr=SimpleNamespace(is_recording=False),
                get_moodle_status=lambda: {"configured": False},
            )
            d = win.drawer
            d.add_chat_message("user", "Explain **this** $x^2$")
            d.add_chat_message("assistant", "**Answer:** $x^2 + y^2 = r^2$")

            labels = d.chat_scroll.widget().findChildren(QLabel)
            user_lbl = [lb for lb in labels if lb.textFormat() == Qt.PlainText]
            bot_lbl = [lb for lb in labels if lb.textFormat() == Qt.RichText]
            assert any("Explain **this**" in lb.text() for lb in user_lbl)
            assert any("<strong>Answer:</strong>" in lb.text() and "data:image/png;base64," in lb.text() for lb in bot_lbl)
            win.close()
        finally:
            mem.close()



def test_notification_preview_formats_long_reply_cleanly() -> None:
    long_reply = (
        "Here are your upcoming deadlines and drafted email:\n\n"
        "* **MAT314 Project 2**: Due 2026-12-22 12:00\n"
        "* **SWE309 Part 2: Final Report**: Due 2026-12-24 00:00\n"
        "* **MAT314 Assignment 4**: Due 2026-12-29 12:00\n\n"
        "Draft saved at `C:\\Users\\X1\\Desktop\\UniMate\\data\\emails\\mail_63312489.eml`.\n\n"
        "> Dear Professor,\n>\n> I hope this email finds you well."
    )
    note = build_turn_notification(long_reply)
    assert note["title"] == "UniMate"
    assert note["truncated"] is True
    assert "**MAT314 Project 2**" in note["body"]
    assert "Dear Professor" not in note["body"]
    # Even line counts never leave unclosed bold delimiters
    assert note["body"].count("**") % 2 == 0
    assert len(strip_markdown_for_plain(note["body"])) <= 200


def test_notification_heading_path_and_code_handling() -> None:
    latex_reply = "### Quadratic Formula\n\nThe solution is $x = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}$ for $a \\neq 0$."
    note = build_turn_notification(latex_reply)
    assert note["title"] == "Quadratic Formula"
    assert "$x = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}$" in note["body"]
    assert note["truncated"] is False

    path_reply = "Saved draft to `C:\\Users\\X1\\Desktop\\UniMate\\data\\emails\\mail_63312489.eml`."
    preview, truncated = format_notification_preview(path_reply)
    assert "`mail_63312489.eml`" in preview
    assert "C:\\Users\\X1" not in preview
    assert truncated is True

    code_only = "```python\nprint('hello world')\n```"
    code_note = build_turn_notification(code_only)
    assert "```" not in code_note["body"]
    assert code_note["truncated"] is True


def test_render_notification_html_and_speech_bubble_sizing() -> None:
    from ui.companion_window import MascotWindow

    _app = QApplication.instance() or QApplication([])

    html_out = render_notification_html("Here are your tasks:\n\n- **MAT314**: Due soon\n- Formula $E = mc^2$")
    assert "<strong>MAT314</strong>" in html_out
    assert "<ul>" in html_out and "<li>" in html_out
    assert "data:image/png;base64," in html_out

    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "ui_bubble.db")
        try:
            win = MascotWindow(initial_size=112, runtime=None)
            win.runtime = SimpleNamespace(
                memory=mem,
                config=SimpleNamespace(root_dir=Path(td), data_dir=Path(td)),
                registry=ToolRegistry(),
                provider=SimpleNamespace(provider_id="test", model_name="fake"),
                speech=SimpleNamespace(is_loaded=False),
                watcher=SimpleNamespace(enabled=True),
                lecture_mgr=SimpleNamespace(is_recording=False),
                get_moodle_status=lambda: {"configured": False},
            )

            # 1. Truncated multi-line notification shows RichText, non-cropped height, and Read full reply button
            note = build_turn_notification(
                "Upcoming deadlines:\n\n"
                "* **MAT314 Project 2**: Due 2026-12-22\n"
                "* **SWE309 Report**: Due 2026-12-24\n"
                "* **CS301 Lab**: Due 2026-12-28\n"
                "Extra details omitted here."
            )
            win.show_bubble(
                "",
                note["title"],
                note["body"],
                auto_hide_ms=0,
                open_chat=True,
                truncated=note["truncated"],
            )
            b = win.bubble
            assert b.lbl_body.textFormat() == Qt.RichText
            assert "<strong>MAT314 Project 2</strong>" in b.lbl_body.text()
            assert b.open_row.isVisible() is True
            assert b.btn_row.isVisible() is False
            assert b._body_scroll.height() <= 210
            assert b.height() >= b._body_scroll.height()
            doc_h = b.lbl_body.heightForWidth(b.lbl_body.width())
            assert b._body_scroll.height() >= doc_h

            # Clicking Read full reply opens the Chat drawer
            assert not win.drawer.isVisible()
            b.btn_open.click()
            assert win.drawer.isVisible()
            assert not b.isVisible()

            # 2. Short non-truncated notice hides Read full reply
            win.drawer.hide()
            win.show_bubble("", "UniMate", "Saved **note.md**.", auto_hide_ms=0, open_chat=True, truncated=False)
            assert b.open_row.isVisible() is False
            assert b.lbl_body.textFormat() == Qt.RichText

            # 3. Very long overflow body caps scroll viewport height and enables vertical scrollbar
            huge_body = "\n".join(f"- **Item {i}**: Long description line to test scrolling behavior cleanly." for i in range(1, 25))
            win.show_bubble("", "Summary", huge_body, auto_hide_ms=0, open_chat=True, truncated=True)
            assert b._body_scroll.height() == 210
            assert b._body_scroll.verticalScrollBarPolicy() == Qt.ScrollBarAsNeeded

            win.close()
        finally:
            mem.close()



def test_long_path_soft_breaks_no_right_edge_clipping_and_career_scope() -> None:
    from langchain_core.messages import AIMessage, HumanMessage, ToolCall, ToolMessage
    from PySide6.QtWidgets import QApplication, QFrame

    from core.assignment_debrief import should_run_socratic_debrief
    from core.graph_state import SUBGRAPH_TOOLS

    long_path = r"C:\Users\X1\Desktop\UniMate\data\emails\mail_63312489.eml"
    md = (
        f"Saved draft at `{long_path}` and checked [https://example.com/jobs/internships/2026?q=ai&loc=my](https://example.com/jobs/internships/2026?q=ai&loc=my).\n\n"
        "```text\nC:\\Keep\\Pre\\Block\\Untouched\\Without\\ZeroWidth\\Breaks\n```"
    )
    html_out = render_markdown_latex_html(md)
    assert "&#8203;" in html_out
    assert "<code>C:\\&#8203;Users\\&#8203;" in html_out
    assert "q=ai&amp;&#8203;loc=my" in html_out
    # Fenced <pre> blocks stay exact without zero-width breaks
    assert "C:\\Keep\\Pre\\Block\\Untouched" in html_out

    # Career/CV document tools live in general companion ("course") subgraph and skip assignment debrief
    assert "report_build_document" in SUBGRAPH_TOOLS["course"]
    assert "style_calibrate_text" in SUBGRAPH_TOOLS["course"]
    assert "career_workspace_op" in SUBGRAPH_TOOLS["course"]

    career_state = {
        "assist_mode": "do_then_teach",
        "pending_approval_id": "",
        "active_assign_id": "",
        "rubric_items": [],
        "tool_steps": 2,
        "run_id": "r_cv",
        "artifacts": {},
        "last_exec_result": {"run_id": "r_cv", "tool": "career_workspace_op", "ok": True},
        "messages": [
            HumanMessage(content="Draft my CV for a Data Science internship."),
            AIMessage(content="", tool_calls=[ToolCall(id="c1", name="career_workspace_op", args={"op": "list"})]),
            ToolMessage(content='{"ok": true}', tool_call_id="c1", name="career_workspace_op"),
        ],
    }
    assert should_run_socratic_debrief(career_state) is False

    assign_state = {
        **career_state,
        "active_assign_id": "a_hw2",
        "messages": [
            HumanMessage(content="Run my HW2 script."),
            AIMessage(content="", tool_calls=[ToolCall(id="c2", name="sandbox_execute", args={})]),
            ToolMessage(content='{"ok": true}', tool_call_id="c2", name="sandbox_execute"),
        ],
    }
    assert should_run_socratic_debrief(assign_state) is True

    # Offscreen drawer card does not clip long paths past the viewport width
    from ui.companion_window import MascotWindow

    _app = QApplication.instance() or QApplication([])

    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "ui_clip.db")
        try:
            win = MascotWindow(initial_size=112, runtime=None)
            win.runtime = SimpleNamespace(
                memory=mem,
                config=SimpleNamespace(root_dir=Path(td), data_dir=Path(td)),
                registry=ToolRegistry(),
                provider=SimpleNamespace(provider_id="test", model_name="fake"),
                speech=SimpleNamespace(is_loaded=False),
                watcher=SimpleNamespace(enabled=True),
                lecture_mgr=SimpleNamespace(is_recording=False),
                get_moodle_status=lambda: {"configured": False},
            )
            d = win.drawer
            d.show()
            d.add_chat_message("assistant", f"Draft saved at `{long_path}`.")
            QApplication.processEvents()
            cards = d.findChildren(QFrame, "botMsg")
            assert len(cards) == 1
            vp_w = d.chat_scroll.viewport().width()
            assert cards[0].width() <= vp_w + 2
            assert cards[0].height() >= 24
            win.close()
        finally:
            mem.close()
