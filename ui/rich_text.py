"""Markdown and LaTeX to Qt RichText HTML renderer for UniMate chat cards."""

from __future__ import annotations

import base64
import functools
import html
import io
import re
import struct
from typing import Optional

try:
    import markdown as _md  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    _md = None

_FENCED_CODE_RE = re.compile(r"```[^\n]*\n[\s\S]*?```|```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")

_DISPLAY_DOLLAR_RE = re.compile(r"\$\$([\s\S]+?)\$\$")
_DISPLAY_BRACKET_RE = re.compile(r"\\\[([\s\S]+?)\\\]")
_INLINE_PAREN_RE = re.compile(r"\\\((.+?)\\\)")
_INLINE_DOLLAR_RE = re.compile(r"(?<!\\)\$(?!\s)((?:\\.|[^$\n\\])+?)(?<!\s)\$")

_CURRENCY_ONLY_RE = re.compile(r"^\d+(?:[.,]\d+)?(?:\s*(?:%|k|m|b|rm|usd|myr))?$", re.IGNORECASE)

_UNICODE_GREEK_AND_SYMBOLS: tuple[tuple[str, str], ...] = (
    (r"\alpha", "α"),
    (r"\beta", "β"),
    (r"\gamma", "γ"),
    (r"\delta", "δ"),
    (r"\epsilon", "ε"),
    (r"\varepsilon", "ε"),
    (r"\zeta", "ζ"),
    (r"\eta", "η"),
    (r"\theta", "θ"),
    (r"\lambda", "λ"),
    (r"\mu", "μ"),
    (r"\nu", "ν"),
    (r"\xi", "ξ"),
    (r"\pi", "π"),
    (r"\rho", "ρ"),
    (r"\sigma", "σ"),
    (r"\tau", "τ"),
    (r"\phi", "φ"),
    (r"\varphi", "φ"),
    (r"\chi", "χ"),
    (r"\psi", "ψ"),
    (r"\omega", "ω"),
    (r"\Gamma", "Γ"),
    (r"\Delta", "Δ"),
    (r"\Theta", "Θ"),
    (r"\Lambda", "Λ"),
    (r"\Sigma", "Σ"),
    (r"\Phi", "Φ"),
    (r"\Psi", "Ψ"),
    (r"\Omega", "Ω"),
    (r"\times", "×"),
    (r"\cdot", "·"),
    (r"\pm", "±"),
    (r"\mp", "∓"),
    (r"\leq", "≤"),
    (r"\le", "≤"),
    (r"\geq", "≥"),
    (r"\ge", "≥"),
    (r"\neq", "≠"),
    (r"\ne", "≠"),
    (r"\approx", "≈"),
    (r"\equiv", "≡"),
    (r"\propto", "∝"),
    (r"\infty", "∞"),
    (r"\partial", "∂"),
    (r"\nabla", "∇"),
    (r"\sum", "∑"),
    (r"\prod", "∏"),
    (r"\int", "∫"),
    (r"\sqrt", "√"),
    (r"\forall", "∀"),
    (r"\exists", "∃"),
    (r"\in", "∈"),
    (r"\notin", "∉"),
    (r"\subset", "⊂"),
    (r"\subseteq", "⊆"),
    (r"\cup", "∪"),
    (r"\cap", "∩"),
    (r"\to", "→"),
    (r"\rightarrow", "→"),
    (r"\leftarrow", "←"),
    (r"\Rightarrow", "⇒"),
    (r"\implies", "⇒"),
    (r"\iff", "⇔"),
    (r"\leftrightarrow", "↔"),
    (r"\dots", "…"),
    (r"\ldots", "…"),
    (r"\cdots", "⋯"),
)

_CHAT_CSS = """
<style>
body { color: #f4f4f5; font-family: "Segoe UI", sans-serif; font-size: 9pt; }
p { margin: 3px 0; }
ul, ol { margin: 3px 0 3px 16px; padding-left: 0; }
li { margin: 1px 0; }
h1, h2, h3, h4 { color: #ffffff; margin: 6px 0 3px 0; font-weight: 600; }
h1 { font-size: 11pt; }
h2 { font-size: 10.2pt; }
h3, h4 { font-size: 9.5pt; }
code {
    font-family: "Consolas", "Courier New", monospace;
    font-size: 8.4pt;
    background-color: #1e293b;
    color: #93c5fd;
    padding: 1px 4px;
}
pre {
    font-family: "Consolas", "Courier New", monospace;
    font-size: 8.2pt;
    background-color: #111827;
    color: #e2e8f0;
    border: 1px solid #2b3446;
    padding: 6px 8px;
    margin: 5px 0;
    white-space: pre-wrap;
}
pre code { background-color: transparent; color: #e2e8f0; padding: 0; }
blockquote {
    margin: 4px 0;
    padding: 2px 0 2px 8px;
    border-left: 3px solid #38bdf8;
    color: #cbd5e1;
}
table { border-collapse: collapse; margin: 5px 0; }
th, td { border: 1px solid #3f3f46; padding: 3px 6px; }
th { background-color: #1e293b; color: #ffffff; font-weight: 600; }
a { color: #38bdf8; text-decoration: none; }
</style>
""".strip()

_BUBBLE_CSS = """
<style>
body { color: #e4e4e7; font-family: "Segoe UI", sans-serif; font-size: 8.5pt; }
p { margin: 2px 0; }
ul, ol { margin: 2px 0 2px 15px; padding-left: 0; }
li { margin: 1px 0; }
strong, b { color: #ffffff; }
h1, h2, h3, h4 { color: #ffffff; margin: 3px 0 2px 0; font-weight: 600; font-size: 8.8pt; }
code {
    font-family: "Consolas", "Courier New", monospace;
    font-size: 8.0pt;
    background-color: #1e293b;
    color: #93c5fd;
    padding: 0 3px;
}
pre {
    font-family: "Consolas", "Courier New", monospace;
    font-size: 7.9pt;
    background-color: #111827;
    color: #e2e8f0;
    border: 1px solid #2b3446;
    padding: 4px 6px;
    margin: 3px 0;
    white-space: pre-wrap;
}
pre code { background-color: transparent; color: #e2e8f0; padding: 0; }
blockquote {
    margin: 3px 0;
    padding: 1px 0 1px 7px;
    border-left: 2px solid #38bdf8;
    color: #cbd5e1;
}
a { color: #38bdf8; text-decoration: none; }
</style>
""".strip()


def _normalize_latex_for_mathtext(formula: str) -> str:
    """Adapt common LaTeX macros into matplotlib mathtext-compatible syntax."""
    s = (formula or "").strip()
    if s.startswith("$$") and s.endswith("$$") and len(s) >= 4:
        s = s[2:-2].strip()
    elif s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    elif s.startswith(r"\[") and s.endswith(r"\]") and len(s) >= 4:
        s = s[2:-2].strip()
    elif s.startswith(r"\(") and s.endswith(r"\)") and len(s) >= 4:
        s = s[2:-2].strip()

    replacements = (
        (r"\text{", r"\mathrm{"),
        (r"\textbf{", r"\mathbf{"),
        (r"\textit{", r"\mathit{"),
        (r"\operatorname{", r"\mathrm{"),
        (r"\implies", r"\Rightarrow"),
        (r"\iff", r"\Leftrightarrow"),
        (r"\gets", r"\leftarrow"),
        (r"\to", r"\rightarrow"),
        (r"\le ", r"\leq "),
        (r"\ge ", r"\geq "),
        (r"\ne ", r"\neq "),
        (r"\displaystyle", ""),
        (r"\left(", "("),
        (r"\right)", ")"),
        (r"\left[", "["),
        (r"\right]", "]"),
        (r"\left\{", r"\{"),
        (r"\right\}", r"\}"),
        (r"\left|", "|"),
        (r"\right|", "|"),
        (r"\,", " "),
        (r"\;", " "),
        (r"\:", " "),
        (r"\!", ""),
        (r"\quad", "  "),
        (r"\qquad", "    "),
    )
    for src, dst in replacements:
        s = s.replace(src, dst)
    # Collapse newlines inside display formulas so single-line mathtext parses cleanly.
    s = " ".join(s.splitlines()).strip()
    return s


def _latex_to_unicode_fallback(formula: str) -> str:
    """Best-effort plain Unicode approximation when mathtext cannot parse an environment."""
    s = (formula or "").strip()
    s = re.sub(r"\\begin\{[^}]+\}|\\end\{[^}]+\}", " ", s)
    s = s.replace(r"\\", " ; ").replace("&", "  ")
    for cmd, sym in _UNICODE_GREEK_AND_SYMBOLS:
        s = re.sub(re.escape(cmd) + r"(?![A-Za-z])", sym, s)
    s = re.sub(r"\\(?:text|mathrm|mathbf|mathit|operatorname)\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\frac\{([^}]*)\}\{([^}]*)\}", r"(\1)/(\2)", s)
    s = " ".join(s.split())
    return s


def _png_dimensions(png_bytes: bytes) -> tuple[int, int]:
    if len(png_bytes) >= 24 and png_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", png_bytes[16:24])
        return int(w), int(h)
    return 0, 0


@functools.lru_cache(maxsize=256)
def render_latex_to_data_uri(formula: str, *, display: bool = False, max_w: int = 305) -> tuple[Optional[str], int, int]:
    """Render a LaTeX math expression to a cached PNG data URI and logical display size."""
    normalized = _normalize_latex_for_mathtext(formula)
    if not normalized:
        return None, 0, 0

    try:
        import matplotlib  # type: ignore[import-untyped]

        matplotlib.use("Agg", force=False)
        from matplotlib import mathtext  # type: ignore[import-untyped]
        from matplotlib.font_manager import FontProperties  # type: ignore[import-untyped]

        buf = io.BytesIO()
        dpi = 144
        font_pt = 11.0 if display else 9.6
        mathtext.math_to_image(
            f"${normalized}$",
            buf,
            dpi=dpi,
            format="png",
            prop=FontProperties(size=font_pt),
            color="#f4f4f5",
        )
        png_bytes = buf.getvalue()
        px_w, px_h = _png_dimensions(png_bytes)
        # Scale down from 144 DPI to ~96 DPI logical pixels while capping width to fit cards/bubbles.
        scale = 96.0 / dpi
        log_w = max(1, int(round(px_w * scale))) if px_w else 0
        log_h = max(1, int(round(px_h * scale))) if px_h else 0
        cap_w = max(80, int(max_w))
        if log_w > cap_w and log_h > 0:
            ratio = cap_w / log_w
            log_w = cap_w
            log_h = max(1, int(round(log_h * ratio)))
        uri = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
        return uri, log_w, log_h
    except Exception:
        return None, 0, 0


def _render_math_html(formula: str, *, display: bool, max_w: int = 305) -> str:
    uri, w, h = render_latex_to_data_uri(formula, display=display, max_w=max_w)
    if uri:
        size_attrs = f' width="{w}" height="{h}"' if (w and h) else ""
        if display:
            return f'<div align="center" style="margin:6px 0;"><img src="{uri}"{size_attrs}/></div>'
        return f'<img src="{uri}"{size_attrs} style="vertical-align:middle;"/>'

    fallback = html.escape(_latex_to_unicode_fallback(formula))
    if display:
        return (
            '<div align="center" style="margin:5px 0; padding:4px 8px; '
            'background-color:#111827; color:#e2e8f0; font-family:Consolas, monospace;">'
            f"{fallback}</div>"
        )
    return (
        '<span style="background-color:#1e293b; color:#e2e8f0; '
        f'font-family:Consolas, monospace; padding:0 3px;">{fallback}</span>'
    )


_PRE_HTML_RE = re.compile(r"<pre>[\s\S]*?</pre>")
_INLINE_HTML_CODE_RE = re.compile(r"<code>([^<]+)</code>")
_INLINE_HTML_LINK_RE = re.compile(r"(<a\b[^>]*>)([^<]+)(</a>)")
_BREAK_CHARS_RE = re.compile(r"(\\|/|_|[?]|&amp;)")


def _add_zws_breaks(inner: str) -> str:
    if len(inner) <= 28:
        return inner
    return _BREAK_CHARS_RE.sub(r"\1&#8203;", inner)


def _inject_soft_breaks(html_body: str) -> str:
    """Allow Qt RichText to wrap long file paths and URLs inside inline code/links without clipping."""
    if not html_body:
        return html_body
    pre_blocks: dict[str, str] = {}

    def _stash_pre(m: re.Match[str]) -> str:
        k = f"\ue000PRE{len(pre_blocks)}\ue001"
        pre_blocks[k] = m.group(0)
        return k

    out = _PRE_HTML_RE.sub(_stash_pre, html_body)
    out = _INLINE_HTML_CODE_RE.sub(lambda m: f"<code>{_add_zws_breaks(m.group(1))}</code>", out)
    out = _INLINE_HTML_LINK_RE.sub(lambda m: f"{m.group(1)}{_add_zws_breaks(m.group(2))}{m.group(3)}", out)
    for k, val in pre_blocks.items():
        out = out.replace(k, val)
    return out


def _render_markdown_latex_html(text: str, *, css: str, max_math_w: int) -> str:
    """Shared Markdown + LaTeX -> Qt RichText HTML pipeline."""
    raw = text or ""
    if not raw.strip():
        return ""

    code_tokens: dict[str, str] = {}
    math_tokens: dict[str, tuple[str, bool]] = {}

    def _stash_code(m: re.Match[str]) -> str:
        key = f"\ue000CODE{len(code_tokens)}\ue001"
        code_tokens[key] = m.group(0)
        return key

    # 1. Protect fenced code blocks first, then inline code spans.
    protected = _FENCED_CODE_RE.sub(_stash_code, raw)
    protected = _INLINE_CODE_RE.sub(_stash_code, protected)

    # 2. Extract display math, then inline math.
    def _stash_math(expr: str, *, display: bool) -> str:
        key = f"\ue000MATH{len(math_tokens)}\ue001"
        math_tokens[key] = (expr, display)
        return key

    protected = _DISPLAY_DOLLAR_RE.sub(lambda m: _stash_math(m.group(1), display=True), protected)
    protected = _DISPLAY_BRACKET_RE.sub(lambda m: _stash_math(m.group(1), display=True), protected)
    protected = _INLINE_PAREN_RE.sub(lambda m: _stash_math(m.group(1), display=False), protected)

    def _stash_inline_dollar(m: re.Match[str]) -> str:
        expr = m.group(1)
        if _CURRENCY_ONLY_RE.match(expr.strip()):
            return m.group(0)
        return _stash_math(expr, display=False)

    protected = _INLINE_DOLLAR_RE.sub(_stash_inline_dollar, protected)

    # 3. Restore code blocks/spans so Markdown parses them cleanly.
    for key, val in code_tokens.items():
        protected = protected.replace(key, val)

    # 4. Render Markdown -> HTML.
    if _md is not None:
        html_body = _md.markdown(
            protected,
            extensions=["fenced_code", "tables", "nl2br", "sane_lists"],
        )
    else:  # pragma: no cover
        html_body = "<p>" + html.escape(protected).replace("\n", "<br/>") + "</p>"

    html_body = _inject_soft_breaks(html_body)

    # 5. Substitute rendered LaTeX images / Unicode fallbacks.
    for key, (expr, display) in math_tokens.items():
        rendered = _render_math_html(expr, display=display, max_w=max_math_w)
        if display:
            # Avoid wrapping block <div> inside <p>...</p> if display math stood on its own line.
            html_body = html_body.replace(f"<p>{key}</p>", rendered)
        html_body = html_body.replace(key, rendered)

    return f"<html><head>{css}</head><body>{html_body}</body></html>"


def render_markdown_latex_html(text: str) -> str:
    """Convert Markdown + LaTeX into dark-themed Qt RichText HTML for chat cards."""
    return _render_markdown_latex_html(text, css=_CHAT_CSS, max_math_w=305)


def render_notification_html(text: str, *, max_math_w: int = 260) -> str:
    """Convert Markdown + LaTeX into compact dark-themed Qt RichText HTML for speech bubbles."""
    return _render_markdown_latex_html(text, css=_BUBBLE_CSS, max_math_w=max_math_w)
