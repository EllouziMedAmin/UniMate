"""Production document compilers: HTML->PDF (Chromium/Edge), LaTeX->PDF (TinyTeX), and PPTX decks."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import fitz  # type: ignore[import-untyped]

from .sandbox import PathEscapeError, resolve_jailed_path

log = logging.getLogger(__name__)

_PPTX_THEMES: dict[str, dict[str, tuple[int, int, int]]] = {
    "modern_dark": {
        "bg": (15, 23, 42),
        "card": (30, 41, 59),
        "accent": (56, 189, 248),
        "title": (248, 250, 252),
        "body": (226, 232, 240),
        "muted": (148, 163, 184),
        "table_hdr": (30, 58, 138),
        "table_row": (23, 33, 51),
    },
    "clean_light": {
        "bg": (248, 250, 252),
        "card": (255, 255, 255),
        "accent": (37, 99, 235),
        "title": (15, 23, 42),
        "body": (30, 41, 59),
        "muted": (100, 116, 139),
        "table_hdr": (37, 99, 235),
        "table_row": (241, 245, 249),
    },
    "academic_navy": {
        "bg": (17, 24, 39),
        "card": (24, 34, 56),
        "accent": (250, 204, 21),
        "title": (255, 255, 255),
        "body": (229, 231, 235),
        "muted": (156, 163, 175),
        "table_hdr": (30, 58, 138),
        "table_row": (28, 39, 64),
    },
}


@dataclass(frozen=True)
class DocBuildResult:
    ok: bool
    output_path: str = ""
    engine: str = ""
    size_kb: int = 0
    page_count: int = 0
    log: str = ""
    error: str = ""


def _count_pdf_pages(pdf_path: Path) -> int:
    try:
        with fitz.open(str(pdf_path)) as doc:
            return len(doc)
    except Exception:
        return 0


def _verify_pdf_file(pdf_path: Path) -> bool:
    try:
        if not pdf_path.is_file() or pdf_path.stat().st_size < 32:
            return False
        with pdf_path.open("rb") as f:
            return f.read(5) == b"%PDF-"
    except OSError:
        return False


def _find_edge_or_chrome() -> Optional[str]:
    candidates = (
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    )
    for c in candidates:
        if Path(c).is_file():
            return c
    for name in ("msedge", "google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _html_has_at_page(html_source: Path | str, *, is_file: bool) -> bool:
    try:
        if is_file:
            p = Path(html_source)
            if p.is_file():
                return "@page" in p.read_text(encoding="utf-8", errors="ignore")[:65536].lower()
            return False
        return "@page" in str(html_source)[:65536].lower()
    except OSError:
        return False


def compile_html_to_pdf(
    html_source: Path | str,
    out_pdf: Path,
    *,
    is_file: bool = True,
    landscape: bool = False,
    timeout_s: int = 45,
) -> DocBuildResult:
    """Render HTML/CSS to a real PDF via Playwright Chromium, with headless Edge/Chrome fallback."""
    out_pdf = Path(out_pdf).resolve()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    margins = (
        {"top": "0", "bottom": "0", "left": "0", "right": "0"}
        if _html_has_at_page(html_source, is_file=is_file)
        else {"top": "12mm", "bottom": "12mm", "left": "12mm", "right": "12mm"}
    )
    use_css_page = margins["top"] == "0"
    pw_error = ""

    # 1. Primary: Playwright Chromium
    try:
        from playwright.sync_api import sync_playwright  # type: ignore[import-untyped]

        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            try:
                page = browser.new_page()
                if is_file:
                    src_path = Path(html_source).resolve()
                    page.goto(src_path.as_uri(), wait_until="load", timeout=timeout_s * 1000)
                else:
                    page.set_content(str(html_source), wait_until="load", timeout=timeout_s * 1000)
                page.pdf(
                    path=str(out_pdf),
                    format="A4",
                    print_background=True,
                    landscape=landscape,
                    margin=margins,
                    prefer_css_page_size=use_css_page,
                )
            finally:
                browser.close()
        if _verify_pdf_file(out_pdf):
            return DocBuildResult(
                ok=True,
                output_path=str(out_pdf),
                engine="playwright-chromium",
                size_kb=max(1, round(out_pdf.stat().st_size / 1024)),
                page_count=_count_pdf_pages(out_pdf),
            )
    except Exception as exc:
        pw_error = str(exc)
        log.warning("Playwright HTML->PDF failed, trying browser CLI fallback: %s", exc)

    # 2. Fallback: Headless Edge / Chrome
    browser_bin = _find_edge_or_chrome()
    if browser_bin:
        tmp_html: Optional[Path] = None
        try:
            if is_file:
                target_uri = Path(html_source).resolve().as_uri()
            else:
                fd, raw_tmp = tempfile.mkstemp(suffix=".html", prefix="unimate_pdf_")
                os.close(fd)
                tmp_html = Path(raw_tmp)
                tmp_html.write_text(str(html_source), encoding="utf-8")
                target_uri = tmp_html.resolve().as_uri()
            cmd = [
                browser_bin,
                "--headless",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={out_pdf}",
                target_uri,
            ]
            subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
            if _verify_pdf_file(out_pdf):
                return DocBuildResult(
                    ok=True,
                    output_path=str(out_pdf),
                    engine="headless-browser",
                    size_kb=max(1, round(out_pdf.stat().st_size / 1024)),
                    page_count=_count_pdf_pages(out_pdf),
                )
        except Exception as exc:
            pw_error = f"{pw_error}; browser CLI fallback failed: {exc}".strip("; ")
        finally:
            if tmp_html and tmp_html.exists():
                try:
                    tmp_html.unlink()
                except OSError:
                    pass

    return DocBuildResult(
        ok=False,
        error=f"HTML-to-PDF failed: {pw_error or 'no Chromium/Edge PDF renderer available.'}",
    )


def find_latex_binary(preferred: str = "pdflatex") -> Optional[str]:
    """Locate pdflatex or xelatex on PATH or inside Windows TinyTeX."""
    candidates = [preferred] if preferred in {"pdflatex", "xelatex"} else ["pdflatex", "xelatex"]
    for alt in ("pdflatex", "xelatex"):
        if alt not in candidates:
            candidates.append(alt)

    tiny_dir = Path(os.environ.get("APPDATA", "")) / "TinyTeX" / "bin" / "windows"
    for name in candidates:
        found = shutil.which(name)
        if found:
            return found
        if tiny_dir.is_dir():
            exe = tiny_dir / f"{name}.exe"
            if exe.is_file():
                return str(exe)
    return None


def _extract_latex_errors(log_text: str) -> str:
    lines = (log_text or "").splitlines()
    picked: list[str] = []
    for i, ln in enumerate(lines):
        if ln.startswith("!") or "Fatal error" in ln or "Undefined control sequence" in ln:
            picked.extend(lines[i : min(len(lines), i + 4)])
    if not picked:
        picked = [ln for ln in lines[-18:] if ln.strip()]
    return "\n".join(picked)[:1800]


def compile_latex_to_pdf(
    tex_path: Path,
    out_pdf: Path,
    *,
    engine: str = "auto",
    timeout_s: int = 45,
) -> DocBuildResult:
    """Compile a local .tex file into a PDF using TinyTeX (xelatex / pdflatex) with -no-shell-escape."""
    tex_path = Path(tex_path).resolve()
    out_pdf = Path(out_pdf).resolve()
    if not tex_path.is_file():
        return DocBuildResult(ok=False, error=f"LaTeX source not found: {tex_path}")

    tex_src = tex_path.read_text(encoding="utf-8", errors="replace")
    pref = engine.strip().lower()
    if pref not in {"pdflatex", "xelatex"}:
        needs_xe = any(tok in tex_src for tok in (r"\usepackage{fontspec}", r"\setmainfont", r"\usepackage{xeCJK}"))
        if not needs_xe and any(ord(ch) > 127 for ch in tex_src):
            needs_xe = any(ord(ch) > 0x2E80 for ch in tex_src)
        pref = "xelatex" if needs_xe else "pdflatex"

    bin_path = find_latex_binary(pref)
    if not bin_path:
        return DocBuildResult(
            ok=False,
            error="No LaTeX compiler (pdflatex/xelatex) found on PATH or in TinyTeX.",
        )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    work_dir = tex_path.parent
    stem = tex_path.stem
    built_pdf = work_dir / f"{stem}.pdf"
    if built_pdf.exists() and built_pdf.resolve() != out_pdf:
        try:
            built_pdf.unlink()
        except OSError:
            pass

    cmd = [
        bin_path,
        "-interaction=nonstopmode",
        "-halt-on-error",
        "-no-shell-escape",
        tex_path.name,
    ]
    combined_logs: list[str] = []
    try:
        proc = subprocess.run(cmd, cwd=str(work_dir), capture_output=True, text=True, timeout=timeout_s, check=False)
        combined_logs.append(proc.stdout or "")
        if proc.returncode == 0 and ("Rerun to get" in proc.stdout or "Label(s) may have changed" in proc.stdout):
            proc2 = subprocess.run(cmd, cwd=str(work_dir), capture_output=True, text=True, timeout=timeout_s, check=False)
            combined_logs.append(proc2.stdout or "")
            proc = proc2
    except subprocess.TimeoutExpired:
        return DocBuildResult(ok=False, engine=Path(bin_path).stem, error=f"LaTeX compilation timed out after {timeout_s}s.")
    except Exception as exc:
        return DocBuildResult(ok=False, engine=Path(bin_path).stem, error=f"LaTeX execution failed: {exc}")

    full_log = "\n".join(combined_logs)
    if proc.returncode != 0 or not _verify_pdf_file(built_pdf):
        err_excerpt = _extract_latex_errors(full_log or proc.stderr or "")
        return DocBuildResult(
            ok=False,
            engine=Path(bin_path).stem,
            log=err_excerpt,
            error=f"LaTeX compile failed ({Path(bin_path).stem}):\n{err_excerpt}",
        )

    if built_pdf.resolve() != out_pdf:
        shutil.copy2(built_pdf, out_pdf)
        try:
            built_pdf.unlink()
        except OSError:
            pass

    for ext in (".aux", ".log", ".out", ".toc", ".fls", ".fdb_latexmk", ".nav", ".snm"):
        aux = work_dir / f"{stem}{ext}"
        if aux.exists():
            try:
                aux.unlink()
            except OSError:
                pass

    return DocBuildResult(
        ok=True,
        output_path=str(out_pdf),
        engine=Path(bin_path).stem,
        size_kb=max(1, round(out_pdf.stat().st_size / 1024)),
        page_count=_count_pdf_pages(out_pdf),
        log="Compiled cleanly.",
    )


# -- PPTX Builder (JSON spec or Markdown slides) -----------------------------

_MD_IMG_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


def _parse_markdown_slides(md_text: str) -> dict[str, Any]:
    raw_chunks = re.split(r"(?m)^\s*---\s*$", (md_text or "").strip())
    slides: list[dict[str, Any]] = []
    deck_title = ""
    deck_sub = ""

    for idx, chunk in enumerate(raw_chunks):
        lines = [ln.rstrip() for ln in chunk.strip().splitlines()]
        if not any(ln.strip() for ln in lines):
            continue
        title = ""
        subtitle = ""
        bullets: list[str] = []
        table: list[list[str]] = []
        image_path = ""
        notes_lines: list[str] = []
        in_notes = False

        for ln in lines:
            st = ln.strip()
            if not st:
                continue
            if st.lower().startswith("notes:"):
                in_notes = True
                rest = st[6:].strip()
                if rest:
                    notes_lines.append(rest)
                continue
            if in_notes:
                notes_lines.append(st)
                continue
            if st.startswith("# ") and not title:
                title = st[2:].strip()
                continue
            if st.startswith("## ") and not title:
                title = st[3:].strip()
                continue
            if st.startswith("### ") and not subtitle:
                subtitle = st[4:].strip()
                continue
            img_m = _MD_IMG_RE.search(st)
            if img_m and not image_path:
                image_path = img_m.group(2).strip()
                continue
            if st.startswith("|") and st.endswith("|"):
                cells = [c.strip() for c in st.strip("|").split("|")]
                if all(re.fullmatch(r":?-{2,}:?", c or "") for c in cells):
                    continue
                table.append(cells)
                continue
            if st.startswith(("- ", "* ")):
                bullets.append(st[2:].strip())
                continue
            bullets.append(st)

        if idx == 0 and not bullets and not table and not image_path:
            deck_title = title or subtitle or "Presentation"
            deck_sub = subtitle if title else ""
            slides.append({"layout": "title", "title": deck_title, "subtitle": deck_sub, "notes": "\n".join(notes_lines)})
        else:
            layout = "bullets"
            if table:
                layout = "table"
            elif image_path:
                layout = "image_text"
            slides.append({
                "layout": layout,
                "title": title or f"Slide {len(slides) + 1}",
                "subtitle": subtitle,
                "bullets": bullets,
                "table": table,
                "image_path": image_path,
                "notes": "\n".join(notes_lines),
            })

    return {"title": deck_title, "subtitle": deck_sub, "slides": slides}


def build_pptx_deck(
    source_path: Path,
    out_pptx: Path,
    *,
    workspace_dir: Path,
    theme: str = "modern_dark",
) -> DocBuildResult:
    """Build a 16:9 PowerPoint deck (.pptx) from a JSON slide spec or Markdown slide file."""
    source_path = Path(source_path).resolve()
    out_pptx = Path(out_pptx).resolve()
    if not source_path.is_file():
        return DocBuildResult(ok=False, error=f"Slide source file not found: {source_path}")

    raw_text = source_path.read_text(encoding="utf-8", errors="replace")
    if source_path.suffix.lower() == ".json":
        try:
            spec = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            return DocBuildResult(ok=False, error=f"Invalid slide JSON: {exc}")
        if not isinstance(spec, dict) or not isinstance(spec.get("slides"), list):
            return DocBuildResult(ok=False, error="Slide JSON must be an object with a 'slides' array.")
    else:
        spec = _parse_markdown_slides(raw_text)

    slides_data = list(spec.get("slides") or [])
    if not slides_data:
        return DocBuildResult(ok=False, error="No slides found in source file.")

    try:
        from pptx import Presentation  # type: ignore[import-untyped]
        from pptx.dml.color import RGBColor  # type: ignore[import-untyped]
        from pptx.enum.text import PP_ALIGN  # type: ignore[import-untyped]
        from pptx.util import Inches, Pt  # type: ignore[import-untyped]
    except ImportError as exc:
        return DocBuildResult(ok=False, error=f"python-pptx unavailable: {exc}")

    chosen_theme = str(spec.get("theme") or theme or "modern_dark").strip().lower()
    pal = _PPTX_THEMES.get(chosen_theme, _PPTX_THEMES["modern_dark"])
    c_bg = RGBColor(*pal["bg"])
    c_card = RGBColor(*pal["card"])
    c_acc = RGBColor(*pal["accent"])
    c_title = RGBColor(*pal["title"])
    c_body = RGBColor(*pal["body"])
    c_muted = RGBColor(*pal["muted"])
    c_thdr = RGBColor(*pal["table_hdr"])
    c_trow = RGBColor(*pal["table_row"])

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    def _paint_bg(slide) -> None:
        fill = slide.background.fill
        fill.solid()
        fill.fore_color.rgb = c_bg

    def _add_accent_header(slide, title_txt: str, num: int, total: int) -> None:
        bar = slide.shapes.add_shape(1, Inches(0.65), Inches(0.48), Inches(0.12), Inches(0.55))
        bar.fill.solid()
        bar.fill.fore_color.rgb = c_acc
        bar.line.fill.background()

        tb = slide.shapes.add_textbox(Inches(0.9), Inches(0.42), Inches(11.4), Inches(0.7))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = title_txt
        r.font.size = Pt(28)
        r.font.bold = True
        r.font.color.rgb = c_title

        ft = slide.shapes.add_textbox(Inches(11.8), Inches(6.95), Inches(0.9), Inches(0.35))
        fp = ft.text_frame.paragraphs[0]
        fp.alignment = PP_ALIGN.RIGHT
        fr = fp.add_run()
        fr.text = f"{num} / {total}"
        fr.font.size = Pt(11)
        fr.font.color.rgb = c_muted

    def _write_bullets(slide, items: list[str], left: float, top: float, width: float, height: float) -> None:
        tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
        tf = tb.text_frame
        tf.word_wrap = True
        for i, item in enumerate(items[:10]):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(10)
            r = p.add_run()
            r.text = f"•  {str(item).strip()}"
            r.font.size = Pt(18 if len(items) <= 6 else 15)
            r.font.color.rgb = c_body

    total_slides = len(slides_data)
    for idx, sdata in enumerate(slides_data, start=1):
        if not isinstance(sdata, dict):
            continue
        slide = prs.slides.add_slide(blank_layout)
        _paint_bg(slide)
        layout = str(sdata.get("layout") or "bullets").strip().lower()
        stitle = str(sdata.get("title") or spec.get("title") or f"Slide {idx}").strip()
        ssub = str(sdata.get("subtitle") or "").strip()
        bullets = [str(b) for b in (sdata.get("bullets") or []) if str(b).strip()]

        if layout == "title":
            bar = slide.shapes.add_shape(1, Inches(1.0), Inches(2.2), Inches(1.4), Inches(0.1))
            bar.fill.solid()
            bar.fill.fore_color.rgb = c_acc
            bar.line.fill.background()

            tb = slide.shapes.add_textbox(Inches(1.0), Inches(2.45), Inches(11.3), Inches(1.6))
            tf = tb.text_frame
            tf.word_wrap = True
            r = tf.paragraphs[0].add_run()
            r.text = stitle
            r.font.size = Pt(42)
            r.font.bold = True
            r.font.color.rgb = c_title

            sub_txt = ssub or str(spec.get("subtitle") or "")
            if sub_txt:
                sb = slide.shapes.add_textbox(Inches(1.0), Inches(4.2), Inches(11.0), Inches(1.2))
                stf = sb.text_frame
                stf.word_wrap = True
                sr = stf.paragraphs[0].add_run()
                sr.text = sub_txt
                sr.font.size = Pt(20)
                sr.font.color.rgb = c_muted
        else:
            _add_accent_header(slide, stitle, idx, total_slides)
            top_y = 1.4
            if ssub:
                sb = slide.shapes.add_textbox(Inches(0.9), Inches(1.15), Inches(11.5), Inches(0.4))
                sr = sb.text_frame.paragraphs[0].add_run()
                sr.text = ssub
                sr.font.size = Pt(15)
                sr.font.color.rgb = c_muted
                top_y = 1.65

            if layout == "two_column":
                left_b = [str(b) for b in (sdata.get("left_bullets") or bullets[: len(bullets) // 2])]
                right_b = [str(b) for b in (sdata.get("right_bullets") or bullets[len(bullets) // 2 :])]
                for box_x in (0.75, 6.85):
                    card = slide.shapes.add_shape(1, Inches(box_x), Inches(top_y), Inches(5.7), Inches(5.1))
                    card.fill.solid()
                    card.fill.fore_color.rgb = c_card
                    card.line.fill.background()
                _write_bullets(slide, left_b, 1.0, top_y + 0.25, 5.2, 4.6)
                _write_bullets(slide, right_b, 7.1, top_y + 0.25, 5.2, 4.6)

            elif layout == "table" and isinstance(sdata.get("table"), list) and sdata["table"]:
                rows_data = [[str(c) for c in row] for row in sdata["table"] if isinstance(row, list)]
                n_rows = min(len(rows_data), 10)
                n_cols = max((len(r) for r in rows_data[:n_rows]), default=1)
                tbl_shape = slide.shapes.add_table(n_rows, n_cols, Inches(0.85), Inches(top_y), Inches(11.6), Inches(4.9))
                tbl = tbl_shape.table
                for ri in range(n_rows):
                    for ci in range(n_cols):
                        cell = tbl.cell(ri, ci)
                        cell.text = rows_data[ri][ci] if ci < len(rows_data[ri]) else ""
                        cell.fill.solid()
                        cell.fill.fore_color.rgb = c_thdr if ri == 0 else (c_trow if ri % 2 == 1 else c_card)
                        for para in cell.text_frame.paragraphs:
                            for run in para.runs:
                                run.font.size = Pt(14 if ri == 0 else 13)
                                run.font.bold = ri == 0
                                run.font.color.rgb = RGBColor(255, 255, 255) if ri == 0 else c_body

            elif layout == "image_text" and sdata.get("image_path"):
                img_placed = False
                try:
                    img_file = resolve_jailed_path(workspace_dir, str(sdata["image_path"]))
                    if img_file.is_file():
                        slide.shapes.add_picture(str(img_file), Inches(6.9), Inches(top_y), width=Inches(5.6))
                        img_placed = True
                except PathEscapeError:
                    img_placed = False
                _write_bullets(slide, bullets, 0.85, top_y, 5.7 if img_placed else 11.5, 5.1)
            else:
                _write_bullets(slide, bullets, 0.85, top_y, 11.5, 5.2)

        notes_txt = str(sdata.get("notes") or "").strip()
        if notes_txt:
            slide.notes_slide.notes_text_frame.text = notes_txt

    out_pptx.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_pptx))
    return DocBuildResult(
        ok=True,
        output_path=str(out_pptx),
        engine="python-pptx",
        size_kb=max(1, round(out_pptx.stat().st_size / 1024)),
        page_count=len(prs.slides),
        log=f"Built {len(prs.slides)} slide(s) with theme '{chosen_theme}'.",
    )


TINYTEX_VERIFIED_PACKAGES: tuple[str, ...] = (
    "geometry",
    "enumitem",
    "xcolor",
    "hyperref",
    "tabularx",
    "lmodern",
    "helvet",
    "parskip",
    "fancyhdr",
)

_CLASSIC_CV_TEMPLATE: str = r"""\documentclass[10.5pt,a4paper]{article}

\usepackage[top=12mm, bottom=12mm, left=14mm, right=14mm]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{xcolor}
\usepackage{enumitem}
\usepackage{tabularx}
\usepackage{parskip}
\usepackage[hidelinks]{hyperref}

\pagestyle{empty}
\setlength{\parindent}{0pt}
\setlength{\parskip}{1.5pt}

\newcommand{\rSection}[1]{%
  \par\addvspace{7pt}%
  \noindent{\fontsize{10.5}{12}\selectfont\bfseries\MakeUppercase{#1}}\par
  \vspace{2pt}\hrule height 0.6pt\vspace{4pt}%
}

\newcommand{\cvitemrow}[2]{%
  \noindent\begin{tabularx}{\textwidth}{@{}X r@{}}
    \textbf{#1} & \textit{\small #2} \\
  \end{tabularx}\vspace{-2pt}%
}

\newenvironment{cvbullets}{%
  \begin{itemize}[leftmargin=13pt, itemsep=1.2pt, parsep=0pt, topsep=1.5pt]%
  \small%
}{%
  \end{itemize}\vspace{2pt}%
}

\begin{document}

% -------------------- HEADER --------------------
\begin{center}
  {\LARGE\bfseries YOUR FULL NAME}\\[4pt]
  {\small
    City, Country $\diamond$ +60 12 345 6789 $\diamond$
    \href{mailto:you@example.com}{you@example.com} $\diamond$
    \href{https://linkedin.com/in/yourprofile}{linkedin.com/in/yourprofile} $\diamond$
    \href{https://github.com/yourhandle}{github.com/yourhandle}%
  }
\end{center}
\vspace{1pt}

% -------------------- EDUCATION --------------------
\rSection{Education}
\cvitemrow{Xiamen University Malaysia, Sepang, Malaysia}{Sep 2024 -- Present}
{\small B.Eng. in Data Science \& Engineering \textbar{} CGPA: X.XX / 4.00}\\[1pt]
{\small\textbf{Relevant Coursework:} Statistical Programming (R), Data Mining, Deep Learning, Regression Analysis, Cloud Computing.}

% -------------------- EXPERIENCE --------------------
\rSection{Experience}
\cvitemrow{Data Science Intern -- Example Tech, Kuala Lumpur}{Jan 2026 -- Mar 2026}
\begin{cvbullets}
  \item Built automated ETL and model evaluation pipelines in Python and SQL, cutting weekly reporting turnaround by 40\%.
  \item Trained and validated predictive models (PyTorch, scikit-learn) and delivered stakeholder KPI dashboards.
\end{cvbullets}

% -------------------- PROJECTS --------------------
\rSection{Projects}
\cvitemrow{UniMate Desktop AI Study Agent (Team Size: 4)}{\href{https://github.com/yourhandle}{GitHub}}
\begin{cvbullets}
  \item Engineered a multi-agent desktop assistant in Python, LangGraph, and PySide6 with offline speech recognition and PDF/LaTeX compilation.
  \item Designed structured career document tooling supporting LaTeX and CSS-paged HTML exports with live desktop preview.
\end{cvbullets}

\cvitemrow{Predictive Analytics Capstone}{\href{https://github.com/yourhandle}{Repository}}
\begin{cvbullets}
  \item Processed 250k+ records with feature engineering and gradient boosting, improving F1-score by 11\% over baseline.
\end{cvbullets}

% -------------------- TECHNICAL SKILLS --------------------
\rSection{Technical Skills}
{\small
\textbf{Languages:} Python, R, SQL, C++, LaTeX \quad $\diamond$ \quad
\textbf{ML \& Data:} PyTorch, scikit-learn, pandas, NumPy\\[2pt]
\textbf{Frameworks \& Tools:} LangGraph, FastAPI, Docker, Git, PySide6, Linux
}

\end{document}
"""

_ACADEMIC_CV_TEMPLATE: str = r"""\documentclass[10pt,a4paper]{article}

\usepackage[top=12mm, bottom=12mm, left=14mm, right=14mm]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{xcolor}
\usepackage{enumitem}
\usepackage{tabularx}
\usepackage{parskip}
\usepackage[hidelinks]{hyperref}

\definecolor{BannerBg}{HTML}{D9DCE1}
\definecolor{InkDark}{HTML}{111827}
\definecolor{MutedGray}{HTML}{374151}

\pagestyle{empty}
\setlength{\parindent}{0pt}
\setlength{\parskip}{2pt}

\newcommand{\cvbanner}[1]{%
  \par\addvspace{7pt}%
  \noindent\colorbox{BannerBg}{%
    \makebox[\dimexpr\textwidth-2\fboxsep\relax][l]{\fontsize{10}{11.5}\selectfont\bfseries\color{InkDark}\MakeUppercase{#1}}%
  }\par\vspace{3pt}%
}

\newenvironment{cvbullets}{%
  \begin{itemize}[leftmargin=14pt, itemsep=1.5pt, parsep=0pt, topsep=1.5pt]%
  \small\color{InkDark}%
}{%
  \end{itemize}\vspace{1.5pt}%
}

\begin{document}

% -------------------- HEADER --------------------
\noindent
\begin{tabularx}{\textwidth}{@{}p{34mm} X@{}}
  \textbf{\large YOUR FULL NAME} & \textbf{Contact Details} \\
  \textbf{Email-id} & \href{mailto:you@example.com}{you@example.com} \\
  \textbf{Mobile No.} & +60 12 345 6789 \\
  \textbf{Location} & Sepang, Selangor, Malaysia \\
  \textbf{Profiles} & \href{https://linkedin.com/in/yourprofile}{linkedin.com/in/yourprofile} \textbar{} \href{https://github.com/yourhandle}{github.com/yourhandle} \\
\end{tabularx}

% -------------------- OBJECTIVE --------------------
\cvbanner{Career Objective}
{\small Motivated Data Science \& Engineering undergraduate seeking a research or engineering internship to apply statistical modeling, machine learning, and reliable software systems to real-world problems.}

% -------------------- SKILLS --------------------
\cvbanner{Technical \& Research Skills}
\begin{cvbullets}
  \item \textbf{Programming Languages:} Python, R, SQL, C++, \LaTeX
  \item \textbf{Machine Learning \& Analytics:} PyTorch, scikit-learn, XGBoost, pandas, NumPy, Statistical Modeling
  \item \textbf{Engineering \& Tooling:} Git, Docker, FastAPI, SQLite, Linux, PySide6
  \item \textbf{Languages:} English (Fluent), [Additional Languages]
\end{cvbullets}

% -------------------- ACADEMIC DETAILS --------------------
\cvbanner{Academic Details}
\noindent{\small
\begin{tabularx}{\textwidth}{@{}p{28mm} X p{44mm} c c@{}}
  \hline
  \textbf{Qualification} & \textbf{Specialization} & \textbf{Institute / University} & \textbf{Year} & \textbf{Result} \\
  \hline
  B.Eng. (Hons) & Data Science \& Engineering & Xiamen University Malaysia & 2024--2028 & X.XX/4.00 \\
  Foundation / Pre-U & Science & [Institution Name] & 2023--2024 & X.XX/4.00 \\
  High School & Science Stream & [School Name] & 2023 & [Grade] \\
  \hline
\end{tabularx}}

% -------------------- INTERESTS --------------------
\cvbanner{Fields of Interest}
{\small Applied Machine Learning, Natural Language Processing, Distributed AI Systems, Data Engineering.}

% -------------------- ACHIEVEMENTS & PROJECTS --------------------
\cvbanner{Research Projects, Achievements \& Awards}
\begin{cvbullets}
  \item \textbf{UniMate Desktop AI Study Agent:} Architected a LangGraph multi-agent system with offline speech recognition and LaTeX/HTML document generation.
  \item \textbf{AI Innovation Competition:} Developed full-stack desktop workflows tested end-to-end with verified tool execution.
  \item \textbf{Academic Distinction:} Dean's List / Scholarship recipient for consistent academic performance.
\end{cvbullets}

\end{document}
"""

_MODERN_CV_TEMPLATE: str = r"""\documentclass[10.5pt,a4paper]{article}

\usepackage[top=13mm, bottom=13mm, left=15mm, right=15mm]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[scaled=0.95]{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{xcolor}
\usepackage{enumitem}
\usepackage{tabularx}
\usepackage{parskip}
\usepackage[hidelinks]{hyperref}

\definecolor{NavyAccent}{HTML}{1E3A8A}
\definecolor{InkDark}{HTML}{111827}
\definecolor{MutedGray}{HTML}{4B5563}

\pagestyle{empty}
\setlength{\parindent}{0pt}
\setlength{\parskip}{2pt}

\newcommand{\cvsection}[1]{%
  \par\addvspace{8pt}%
  \noindent{\fontsize{10.5}{12}\selectfont\bfseries\color{NavyAccent}\MakeUppercase{#1}}\par
  \vspace{1.5pt}{\color{NavyAccent}\hrule height 0.8pt}\vspace{4pt}%
}

\newcommand{\cvheading}[2]{%
  \noindent\begin{tabularx}{\textwidth}{@{}X r@{}}
    \textbf{\color{InkDark}#1} & {\small\color{MutedGray}#2} \\
  \end{tabularx}\vspace{-2pt}
}

\newcommand{\cvsubheading}[2]{%
  \noindent\begin{tabularx}{\textwidth}{@{}X r@{}}
    \textit{\small\color{InkDark}#1} & \textit{\small\color{MutedGray}#2} \\
  \end{tabularx}\vspace{1pt}
}

\newenvironment{cvbullets}{%
  \begin{itemize}[leftmargin=12pt, itemsep=1.5pt, parsep=0pt, topsep=1.5pt]%
  \small\color{InkDark}%
}{%
  \end{itemize}\vspace{2pt}%
}

\begin{document}

% -------------------- HEADER --------------------
\begin{center}
  {\LARGE\bfseries\color{InkDark} YOUR FULL NAME}\\[4pt]
  {\small\color{MutedGray}
    Sepang, Malaysia \;\textbar{}\; +60 12 345 6789 \;\textbar{}\;
    \href{mailto:you@example.com}{you@example.com} \;\textbar{}\;
    \href{https://linkedin.com/in/yourprofile}{linkedin.com/in/yourprofile} \;\textbar{}\;
    \href{https://github.com/yourhandle}{github.com/yourhandle}%
  }
\end{center}
\vspace{2pt}

% -------------------- SUMMARY --------------------
\cvsection{Profile Summary}
{\small Concise 2--3 sentence summary highlighting your degree, core technical strengths, measurable project outcomes, and target role.}

% -------------------- EDUCATION --------------------
\cvsection{Education}
\cvheading{Xiamen University Malaysia}{Sep 2024 -- Present}
\cvsubheading{B.Eng. in Data Science \& Engineering}{Sepang, Malaysia}
\begin{cvbullets}
  \item \textbf{Relevant Coursework:} Statistical Programming (R), Data Mining, Deep Learning, Regression Analysis, Cloud Computing.
\end{cvbullets}

% -------------------- EXPERIENCE --------------------
\cvsection{Experience}
\cvheading{Data Science Intern, Example Tech}{Jan 2026 -- Mar 2026}
\cvsubheading{Kuala Lumpur, Malaysia}{Remote / Hybrid}
\begin{cvbullets}
  \item Built end-to-end ETL and evaluation pipelines in Python and SQL, reducing reporting turnaround by 40\%.
  \item Trained and validated predictive models (PyTorch, scikit-learn) and presented KPI insights to stakeholders.
\end{cvbullets}

% -------------------- PROJECTS --------------------
\cvsection{Selected Projects}
\cvheading{UniMate Desktop AI Study Agent}{\href{https://github.com/yourhandle}{GitHub}}
\begin{cvbullets}
  \item Engineered a multi-agent desktop assistant in Python, LangGraph, and PySide6 with offline speech recognition and PDF/LaTeX compilation.
\end{cvbullets}

% -------------------- SKILLS --------------------
\cvsection{Technical Skills}
{\small
\textbf{Languages:} Python, R, SQL, C++, LaTeX \quad\textbar{}\quad
\textbf{ML \& Data:} PyTorch, scikit-learn, pandas, NumPy\\[2pt]
\textbf{Frameworks \& Tools:} LangGraph, FastAPI, Docker, Git, PySide6, Linux
}

\end{document}
"""

LATEX_CV_TEMPLATES: dict[str, str] = {
    "classic": _CLASSIC_CV_TEMPLATE,
    "academic": _ACADEMIC_CV_TEMPLATE,
    "modern": _MODERN_CV_TEMPLATE,
}

LATEX_CV_TEMPLATE: str = LATEX_CV_TEMPLATES["classic"]


def get_latex_cv_template(style: str = "classic") -> str:
    """Return a verified 1-page TinyTeX LaTeX CV template ('classic', 'academic', or 'modern')."""
    key = str(style or "classic").strip().lower()
    return LATEX_CV_TEMPLATES.get(key, LATEX_CV_TEMPLATES["classic"])
