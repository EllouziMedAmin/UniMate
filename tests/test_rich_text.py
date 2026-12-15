"""Unit and Qt widget tests for Markdown + LaTeX RichText chat rendering."""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel

from core.memory import MemoryStore
from core.tools import ToolRegistry
from ui.rich_text import render_latex_to_data_uri, render_markdown_latex_html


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
