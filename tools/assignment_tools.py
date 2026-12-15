"""Consolidated assignment workspace, sandbox, rubric, and report builder tools (SPEC-02)."""

from __future__ import annotations

import base64
import html
import json
import re
import shutil
from pathlib import Path
from typing import Any, Optional

from core.docgen import (
    HTML_REPORT_TEMPLATES,
    LATEX_CV_TEMPLATES,
    TINYTEX_VERIFIED_PACKAGES,
    build_pptx_deck,
    compile_html_to_pdf,
    compile_latex_to_pdf,
    get_html_report_template,
    get_latex_cv_template,
)
from core.events import EventBus, EventType
from core.memory import MemoryStore
from core.style import (
    calibrate_markdown,
    extract_voice_fingerprint,
    lint_markdown_style,
)
from core.sandbox import (
    PathEscapeError,
    Tier1Sandbox,
    file_sha256,
    resolve_jailed_path,
    resolve_workspace_dir,
)
from core.tools import RiskTier, ToolResult, ToolSpec

_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


def _detect_source_ext(content: str, output_format: str = "pdf") -> str:
    """Detect whether inline/plain document text is JSON slides, full HTML, LaTeX, or Markdown."""
    stripped = (content or "").lstrip()
    head_lower = stripped[:4096].lower()
    if output_format == "pptx" and stripped.startswith("{"):
        return ".json"
    if (
        head_lower.startswith("<!doctype html")
        or head_lower.startswith("<html")
        or ("<style" in head_lower and "<body" in head_lower)
    ):
        return ".html"
    if "\\documentclass" in stripped[:1500]:
        return ".tex"
    return ".md"

_MAX_LOCAL_FILE_BYTES = 25 * 1024 * 1024

_SENSITIVE_LOCAL_FILENAMES = frozenset({
    ".env",
    "moodle_config.json",
    "unimate.db",
    "unimate_checkpoints.db",
    "credentials.json",
    "token.json",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
    "ntuser.dat",
    "sam",
})

_SENSITIVE_LOCAL_EXTS = frozenset({".pem", ".key", ".pfx", ".p12", ".kdbx", ".ppk"})

_SENSITIVE_DIR_FRAGMENTS = (
    "/.ssh/",
    "/.aws/",
    "/.gnupg/",
    "/.kube/",
    "/windows/system32/",
    "/windows/syswow64/",
    "/program files/",
    "/program files (x86)/",
    "/appdata/local/google/chrome/",
    "/appdata/local/microsoft/edge/",
    "/appdata/roaming/mozilla/",
    "/appdata/roaming/microsoft/protect/",
    "/appdata/roaming/microsoft/credentials/",
)

_OPAQUE_BINARY_EXTS = frozenset({
    ".exe", ".dll", ".so", ".dylib", ".bin", ".zip", ".7z", ".rar", ".tar", ".gz",
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".mp3", ".wav", ".mp4",
    ".mkv", ".avi", ".db", ".sqlite", ".sqlite3", ".onnx", ".gguf", ".safetensors",
})


def _check_local_path_allowed(raw_path: str) -> tuple[Optional[Path], Optional[str]]:
    """Validate and resolve a user-supplied PC path while blocking sensitive/system locations."""
    cleaned = (raw_path or "").strip().strip('"').strip("'")
    if not cleaned:
        return None, "Provide a local file or folder path."
    try:
        resolved = Path(cleaned).expanduser().resolve()
    except OSError as exc:
        return None, f"Invalid path '{cleaned}': {exc}"

    name = resolved.name.lower()
    ext = resolved.suffix.lower()
    if name in _SENSITIVE_LOCAL_FILENAMES or name.startswith(".env.") or ext in _SENSITIVE_LOCAL_EXTS:
        return None, f"Blocked sensitive credential or database file '{resolved.name}'."

    norm_dir = resolved.as_posix().lower().rstrip("/") + "/"
    for frag in _SENSITIVE_DIR_FRAGMENTS:
        if frag in norm_dir:
            return None, f"Blocked restricted system or browser directory containing '{frag.strip('/')}'."
    return resolved, None


def _extract_local_document_text(path: Path, *, max_chars: int = 16_000) -> tuple[str, bool, int]:
    """Extract clean readable text from local PDF, DOCX, PPTX, IPYNB, code, or text files."""
    size = path.stat().st_size
    if size > _MAX_LOCAL_FILE_BYTES:
        raise ValueError(f"File '{path.name}' exceeds 25 MB limit ({size / (1024 * 1024):.1f} MB).")

    ext = path.suffix.lower()
    if ext == ".pdf":
        import fitz  # type: ignore[import-untyped]

        parts: list[str] = []
        with fitz.open(str(path)) as doc:
            for idx, page in enumerate(doc, start=1):
                txt = (page.get_text("text") or "").strip()
                if txt:
                    parts.append(f"[Page {idx}]\n{txt}")
        full_text = "\n\n".join(parts)
    elif ext == ".docx":
        from docx import Document  # type: ignore[import-untyped]

        doc = Document(str(path))
        blocks: list[str] = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
        for tbl in doc.tables:
            for row in tbl.rows:
                cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
                if cells:
                    blocks.append(" | ".join(cells))
        full_text = "\n".join(blocks)
    elif ext == ".pptx":
        from pptx import Presentation  # type: ignore[import-untyped]

        prs = Presentation(str(path))
        slides_txt: list[str] = []
        for idx, slide in enumerate(prs.slides, start=1):
            chunks: list[str] = []
            for shape in slide.shapes:
                if getattr(shape, "has_text_frame", False) and shape.text_frame:
                    t = shape.text_frame.text.strip()
                    if t:
                        chunks.append(t)
            if chunks:
                slides_txt.append(f"[Slide {idx}]\n" + "\n".join(chunks))
        full_text = "\n\n".join(slides_txt)
    elif ext == ".ipynb":
        nb = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        cells = nb.get("cells") or []
        nb_parts: list[str] = []
        for i, cell in enumerate(cells, start=1):
            ctype = str(cell.get("cell_type") or "code")
            src = cell.get("source") or ""
            body = "".join(src) if isinstance(src, list) else str(src)
            if body.strip():
                nb_parts.append(f"[Cell {i} ({ctype})]\n{body.strip()}")
        full_text = "\n\n".join(nb_parts)
    elif ext in _OPAQUE_BINARY_EXTS:
        raise ValueError(f"Unsupported binary file type '{ext}'.")
    else:
        raw = path.read_bytes()
        if b"\x00" in raw[:2048]:
            raise ValueError(f"File '{path.name}' appears to be binary and cannot be read as text.")
        full_text = raw.decode("utf-8", errors="replace")

    total = len(full_text)
    limit = max(500, min(40_000, int(max_chars)))
    truncated = total > limit
    return full_text[:limit], truncated, total


def _emit(bus: Optional[EventBus], event_type: EventType, **payload: Any) -> None:
    if bus is not None:
        bus.publish(event_type, **payload)


# -- Markdown -> HTML / DOCX / PDF helpers -----------------------------------

def _markdown_to_html(md_text: str, workspace_dir: Path, *, cv_style: bool = False) -> str:
    """Convert Markdown (headings, links, tables, lists, rules, code blocks, images) to clean print HTML."""
    lines = (md_text or "").splitlines()
    if cv_style:
        css = (
            "@page { size: A4; margin: 13mm 15mm; }\n"
            "body { font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; font-size: 9.8pt; line-height: 1.38; color: #111827; margin: 0; }\n"
            "h1 { font-size: 19pt; margin: 0 0 3pt 0; text-align: center; color: #0f172a; letter-spacing: 0.3px; }\n"
            "h1 + p { text-align: center; color: #475569; font-size: 9.2pt; margin: 0 0 10pt 0; }\n"
            "h2, h3 { font-size: 10.5pt; text-transform: uppercase; letter-spacing: 0.8px; color: #1e3a8a; border-bottom: 1.2pt solid #1e3a8a; padding-bottom: 2pt; margin: 10pt 0 5pt 0; }\n"
            "p { margin: 2pt 0 4pt 0; }\n"
            "ul { margin: 2pt 0 6pt 14pt; padding: 0; }\n"
            "li { margin: 1.5pt 0; }\n"
            "a { color: #1d4ed8; text-decoration: none; }\n"
            "hr { border: none; border-top: 1px solid #cbd5e1; margin: 8pt 0; }\n"
            "table { border-collapse: collapse; width: 100%; margin: 6pt 0; }\n"
            "th, td { border: 1px solid #cbd5e1; padding: 3pt 6pt; text-align: left; font-size: 9.2pt; }\n"
            "th { background: #f1f5f9; color: #0f172a; }\n"
            "code { font-family: Consolas, monospace; font-size: 9pt; background: #f1f5f9; padding: 1pt 3pt; border-radius: 2pt; }\n"
        )
    else:
        css = (
            "@page { size: A4; margin: 15mm 16mm; }\n"
            "body { font-family: 'Segoe UI', Helvetica, Arial, sans-serif; font-size: 10.2pt; line-height: 1.48; color: #18181b; margin: 0; }\n"
            "h1 { font-size: 18pt; color: #0f172a; margin: 0 0 6pt 0; border-bottom: 1.5pt solid #e2e8f0; padding-bottom: 4pt; }\n"
            "h2 { font-size: 13.5pt; color: #1e3a8a; margin: 11pt 0 4pt 0; }\n"
            "h3 { font-size: 11.2pt; color: #1e293b; margin: 9pt 0 3pt 0; }\n"
            "p { margin: 3pt 0 6pt 0; }\n"
            "ul { margin: 3pt 0 6pt 16pt; padding: 0; }\n"
            "li { margin: 2pt 0; }\n"
            "a { color: #1d4ed8; text-decoration: none; }\n"
            "hr { border: none; border-top: 1px solid #cbd5e1; margin: 10pt 0; }\n"
            "pre { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 4pt; padding: 8pt; font-family: Consolas, monospace; font-size: 8.8pt; }\n"
            "code { font-family: Consolas, monospace; font-size: 9pt; background: #f1f5f9; padding: 1pt 3pt; border-radius: 2pt; }\n"
            "img { max-width: 100%; height: auto; margin: 8pt 0; }\n"
            "table { border-collapse: collapse; width: 100%; margin: 8pt 0; }\n"
            "th, td { border: 1px solid #d4d4d8; padding: 4pt 6pt; text-align: left; }\n"
            "th { background: #f1f5f9; font-weight: 600; }\n"
        )
    out: list[str] = ["<html><head><style>", css, "</style></head><body>"]
    in_code = False
    in_list = False
    in_table = False
    code_buf: list[str] = []

    def _close_list() -> None:
        nonlocal in_list
        if in_list:
            out.append("</ul>")
            in_list = False

    def _close_table() -> None:
        nonlocal in_table
        if in_table:
            out.append("</tbody></table>")
            in_table = False

    def _inline(text: str) -> str:
        def _img_sub(m: re.Match[str]) -> str:
            alt = html.escape(m.group(1))
            src = m.group(2).strip()
            try:
                img_path = resolve_jailed_path(workspace_dir, src)
                if img_path.exists() and img_path.is_file():
                    rel = img_path.relative_to(workspace_dir.resolve()).as_posix()
                    return f'<img src="{html.escape(rel)}" alt="{alt}"/>'
            except PathEscapeError:
                pass
            return f"<em>[Image: {alt or html.escape(src)}]</em>"

        placeholders: dict[str, str] = {}
        idx = 0

        def _stash(val: str) -> str:
            nonlocal idx
            key = f"\ue000TOK{idx}\ue001"
            idx += 1
            placeholders[key] = val
            return key

        stashed = _MD_IMAGE_RE.sub(lambda m: _stash(_img_sub(m)), text)
        stashed = re.sub(
            r"\[([^\]]+)\]\((https?://[^)\s]+|mailto:[^)\s]+)\)",
            lambda m: _stash(f'<a href="{html.escape(m.group(2), quote=True)}">{html.escape(m.group(1))}</a>'),
            stashed,
        )
        escaped = html.escape(stashed)
        escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
        escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
        escaped = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", escaped)
        for k, v in placeholders.items():
            escaped = escaped.replace(k, v)
        return escaped

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            _close_list()
            _close_table()
            if in_code:
                out.append(f"<pre>{html.escape(chr(10).join(code_buf))}</pre>")
                code_buf.clear()
                in_code = False
            else:
                in_code = True
            continue
        if in_code:
            code_buf.append(line)
            continue

        if not stripped:
            _close_list()
            _close_table()
            continue

        if re.match(r"^(?:-{3,}|\*{3,}|_{3,})$", stripped):
            _close_list()
            _close_table()
            out.append("<hr/>")
            continue

        if re.match(r"^\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?$", stripped):
            continue

        if stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2:
            _close_list()
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if not in_table:
                out.append("<table><thead><tr>" + "".join(f"<th>{_inline(c)}</th>" for c in cells) + "</tr></thead><tbody>")
                in_table = True
            else:
                out.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in cells) + "</tr>")
            continue

        _close_table()
        if stripped.startswith("### "):
            _close_list()
            out.append(f"<h3>{_inline(stripped[4:])}</h3>")
        elif stripped.startswith("## "):
            _close_list()
            out.append(f"<h2>{_inline(stripped[3:])}</h2>")
        elif stripped.startswith("# "):
            _close_list()
            out.append(f"<h1>{_inline(stripped[2:])}</h1>")
        elif stripped.startswith(("- ", "* ")) or re.match(r"^\d+[.)]\s+", stripped):
            item_txt = stripped[2:] if stripped.startswith(("- ", "* ")) else re.sub(r"^\d+[.)]\s+", "", stripped)
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{_inline(item_txt)}</li>")
        else:
            _close_list()
            out.append(f"<p>{_inline(stripped)}</p>")

    if in_code and code_buf:
        out.append(f"<pre>{html.escape(chr(10).join(code_buf))}</pre>")
    _close_list()
    _close_table()
    out.append("</body></html>")
    return "\n".join(out)


def _build_pdf_report(md_text: str, workspace_dir: Path, out_path: Path) -> None:
    try:
        import pymupdf as fitz  # type: ignore[import-not-found]
    except ImportError:
        try:
            import fitz  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("PyMuPDF (pymupdf) is required to build PDF reports.") from exc

    html_doc = _markdown_to_html(md_text, workspace_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    archive = fitz.Archive(str(workspace_dir.resolve()))
    story = fitz.Story(html=html_doc, archive=archive)
    writer = fitz.DocumentWriter(str(out_path))
    mediabox = fitz.paper_rect("a4")
    where = mediabox + (48, 48, -48, -48)

    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()


def _build_docx_report(md_text: str, workspace_dir: Path, out_path: Path) -> None:
    try:
        from docx import Document  # type: ignore[import-not-found]
        from docx.shared import Inches, Pt  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("python-docx is required to build DOCX reports.") from exc

    doc = Document()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    in_code = False
    code_buf: list[str] = []

    for line in (md_text or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            if in_code:
                p = doc.add_paragraph()
                run = p.add_run("\n".join(code_buf))
                run.font.name = "Courier New"
                run.font.size = Pt(9)
                code_buf.clear()
                in_code = False
            else:
                in_code = True
            continue
        if in_code:
            code_buf.append(line)
            continue

        if not stripped:
            continue

        # Standalone image line
        img_match = _MD_IMAGE_RE.fullmatch(stripped)
        if img_match:
            alt, src = img_match.group(1), img_match.group(2).strip()
            try:
                img_path = resolve_jailed_path(workspace_dir, src)
                if img_path.exists() and img_path.is_file():
                    doc.add_picture(str(img_path), width=Inches(5.5))
                    if alt:
                        cap = doc.add_paragraph(alt)
                        cap.italic = True
                    continue
            except PathEscapeError:
                pass

        if stripped.startswith("### "):
            doc.add_heading(stripped[4:], level=3)
        elif stripped.startswith("## "):
            doc.add_heading(stripped[3:], level=2)
        elif stripped.startswith("# "):
            doc.add_heading(stripped[2:], level=1)
        elif stripped.startswith(("- ", "* ")):
            doc.add_paragraph(stripped[2:], style="List Bullet")
        else:
            # Handle inline images embedded inside text lines if present
            img_in = _MD_IMAGE_RE.search(stripped)
            if img_in:
                text_only = _MD_IMAGE_RE.sub("", stripped).strip()
                if text_only:
                    doc.add_paragraph(text_only)
                src = img_in.group(2).strip()
                try:
                    img_path = resolve_jailed_path(workspace_dir, src)
                    if img_path.exists() and img_path.is_file():
                        doc.add_picture(str(img_path), width=Inches(5.5))
                except PathEscapeError:
                    pass
            else:
                doc.add_paragraph(stripped)

    if in_code and code_buf:
        p = doc.add_paragraph()
        run = p.add_run("\n".join(code_buf))
        run.font.name = "Courier New"
        run.font.size = Pt(9)

    doc.save(str(out_path))


# -- Tool Suite Builder ------------------------------------------------------

def build_assignment_tools(
    memory: MemoryStore,
    *,
    data_dir: Path | str,
    bus: Optional[EventBus] = None,
    provider: Optional[Any] = None,
) -> list[ToolSpec]:
    base_data_dir = Path(data_dir).resolve()
    sandbox = Tier1Sandbox(base_data_dir)

    # 1. workspace_file_op ---------------------------------------------------
    def _workspace_tier(args: dict[str, Any]) -> RiskTier:
        op = str(args.get("op", "")).strip().lower()
        return RiskTier.READ if op in {"list", "read"} else RiskTier.REVERSIBLE

    def _workspace_file_op(args: dict[str, Any]) -> ToolResult:
        assign_id = str(args["assign_id"]).strip()
        course_code = str(args["course_code"]).strip().upper()
        op = str(args["op"]).strip().lower()
        thread_id = str(args.get("thread_id", "")).strip()
        ws_dir = resolve_workspace_dir(base_data_dir, course_code, assign_id)

        if op == "get_cv_template":
            style = str(args.get("style") or "classic").strip().lower()
            chosen_style = style if style in LATEX_CV_TEMPLATES else "classic"
            return ToolResult(
                ok=True,
                summary=f"Loaded verified 1-page TinyTeX LaTeX CV template ('{chosen_style}').",
                data={
                    "template": get_latex_cv_template(chosen_style),
                    "style": chosen_style,
                    "available_styles": list(LATEX_CV_TEMPLATES.keys()),
                    "verified_packages": list(TINYTEX_VERIFIED_PACKAGES),
                },
            )

        if op == "init":
            existed = ws_dir.exists()
            ws_dir.mkdir(parents=True, exist_ok=True)
            (ws_dir / "deliverables").mkdir(exist_ok=True)
            return ToolResult(
                ok=True,
                summary=f"Initialized workspace for {course_code}/{assign_id}.",
                data={"workspace_dir": str(ws_dir), "files": []},
                undo_data={"op": "init", "workspace_dir": str(ws_dir), "existed": existed},
            )

        if op == "list":
            if not ws_dir.exists():
                return ToolResult(
                    ok=True,
                    summary=f"Workspace {course_code}/{assign_id} is empty.",
                    data={"workspace_dir": str(ws_dir), "files": []},
                )
            files = sorted(
                p.relative_to(ws_dir).as_posix()
                for p in ws_dir.rglob("*")
                if p.is_file()
            )
            return ToolResult(
                ok=True,
                summary=f"Listed {len(files)} file(s) in {course_code}/{assign_id}.",
                data={"workspace_dir": str(ws_dir), "files": files},
            )

        rel_path = str(args.get("rel_path", "")).strip()
        try:
            target_file = resolve_jailed_path(ws_dir, rel_path)
        except PathEscapeError as exc:
            return ToolResult(ok=False, summary=str(exc), error=str(exc))

        norm_rel = target_file.relative_to(ws_dir).as_posix()

        if op == "read":
            if not target_file.exists() or not target_file.is_file():
                msg = f"File not found: '{norm_rel}'."
                return ToolResult(ok=False, summary=msg, error=msg)
            text = target_file.read_text(encoding="utf-8", errors="replace")
            lines = text.splitlines()
            start_line = args.get("start_line")
            end_line = args.get("end_line")
            if start_line is not None or end_line is not None:
                s_idx = max(1, int(start_line or 1)) - 1
                e_idx = int(end_line) if end_line is not None else len(lines)
                content = "\n".join(lines[s_idx:e_idx])
            else:
                content = text
            return ToolResult(
                ok=True,
                summary=f"Read {norm_rel} ({len(lines)} lines).",
                data={"workspace_dir": str(ws_dir), "rel_path": norm_rel, "content": content},
            )

        if op in {"write", "patch"}:
            ws_dir.mkdir(parents=True, exist_ok=True)
            prev_exists = target_file.exists() and target_file.is_file()
            prev_bytes_b64 = base64.b64encode(target_file.read_bytes()).decode("ascii") if prev_exists else ""
            prev_artifacts = [
                a for a in memory.list_artifacts(assign_id=assign_id, course_code=course_code)
                if a["rel_path"] == norm_rel
            ]
            prev_artifact = prev_artifacts[0] if prev_artifacts else None

            if op == "write":
                if "content" not in args:
                    msg = "workspace_file_op(op='write') requires 'content'."
                    return ToolResult(ok=False, summary=msg, error=msg)
                new_text = str(args["content"])
            else:
                if not prev_exists:
                    msg = f"Cannot patch missing file '{norm_rel}'."
                    return ToolResult(ok=False, summary=msg, error=msg)
                target_str = str(args.get("target", ""))
                if not target_str:
                    msg = "workspace_file_op(op='patch') requires non-empty 'target'."
                    return ToolResult(ok=False, summary=msg, error=msg)
                replacement_str = str(args.get("replacement", ""))
                current_text = target_file.read_text(encoding="utf-8", errors="replace")
                if target_str not in current_text:
                    msg = f"Patch target text not found in '{norm_rel}'."
                    return ToolResult(ok=False, summary=msg, error=msg)
                new_text = current_text.replace(target_str, replacement_str)

            target_file.parent.mkdir(parents=True, exist_ok=True)
            target_file.write_text(new_text, encoding="utf-8")
            digest = file_sha256(target_file)
            art = memory.upsert_artifact(
                assign_id=assign_id,
                course_code=course_code,
                rel_path=norm_rel,
                abs_path=str(target_file),
                sha256=digest,
                produced_by="agent",
                status="draft",
                thread_id=thread_id,
            )
            _emit(
                bus,
                EventType.ARTIFACT_UPDATED,
                assign_id=assign_id,
                course_code=course_code,
                rel_path=norm_rel,
                sha256=digest,
                status=art.get("status", "draft"),
            )
            return ToolResult(
                ok=True,
                summary=f"{'Wrote' if op == 'write' else 'Patched'} {norm_rel} ({len(new_text)} chars).",
                data={
                    "workspace_dir": str(ws_dir),
                    "rel_path": norm_rel,
                    "sha256": digest,
                    "artifact_id": art.get("id", ""),
                },
                undo_data={
                    "op": op,
                    "abs_path": str(target_file),
                    "prev_exists": prev_exists,
                    "prev_bytes_b64": prev_bytes_b64,
                    "artifact_id": art.get("id", ""),
                    "prev_artifact": prev_artifact,
                    "assign_id": assign_id,
                    "course_code": course_code,
                    "rel_path": norm_rel,
                },
            )

        msg = f"Unknown workspace_file_op '{op}'. Expected init|list|read|write|patch."
        return ToolResult(ok=False, summary=msg, error=msg)

    def _undo_workspace_file_op(undo: dict[str, Any]) -> str:
        op = undo.get("op", "")
        if op == "get_cv_template":
            style = str(args.get("style") or "classic").strip().lower()
            chosen_style = style if style in LATEX_CV_TEMPLATES else "classic"
            return ToolResult(
                ok=True,
                summary=f"Loaded verified 1-page TinyTeX LaTeX CV template ('{chosen_style}').",
                data={
                    "template": get_latex_cv_template(chosen_style),
                    "style": chosen_style,
                    "available_styles": list(LATEX_CV_TEMPLATES.keys()),
                    "verified_packages": list(TINYTEX_VERIFIED_PACKAGES),
                },
            )

        if op == "init":
            return "Workspace init noted (non-destructive undo)."
        abs_path = Path(undo["abs_path"])
        rel_path = undo.get("rel_path", abs_path.name)
        if undo.get("prev_exists"):
            abs_path.parent.mkdir(parents=True, exist_ok=True)
            abs_path.write_bytes(base64.b64decode(undo.get("prev_bytes_b64", "")))
            prev_art = undo.get("prev_artifact")
            if isinstance(prev_art, dict):
                memory.upsert_artifact(
                    assign_id=prev_art["assign_id"],
                    course_code=prev_art["course_code"],
                    rel_path=prev_art["rel_path"],
                    abs_path=prev_art["abs_path"],
                    sha256=prev_art.get("sha256", ""),
                    produced_by=prev_art.get("produced_by", "agent"),
                    status=prev_art.get("status", "draft"),
                    thread_id=prev_art.get("thread_id", ""),
                )
            return f"Restored previous version of '{rel_path}'."
        if abs_path.exists():
            abs_path.unlink()
        art_id = undo.get("artifact_id", "")
        if art_id:
            memory.delete_artifact(art_id)
        return f"Removed newly created file '{rel_path}'."

    # 2. sandbox_execute -----------------------------------------------------
    def _sandbox_tier(args: dict[str, Any]) -> RiskTier:
        mode = str(args.get("mode", "")).strip().lower()
        if mode == "custom":
            return RiskTier.CONFIRM
        if mode == "detect":
            return RiskTier.READ
        return RiskTier.REVERSIBLE

    def _sandbox_preview(args: dict[str, Any]) -> tuple[str, str, str]:
        course = str(args.get("course_code", "")).upper()
        assign = str(args.get("assign_id", ""))
        cmd = str(args.get("command", "")).strip()
        return (
            f"Run custom command in {course}/{assign}",
            f"Command: {cmd}",
            "Run Command",
        )

    def _sandbox_execute(args: dict[str, Any]) -> ToolResult:
        assign_id = str(args["assign_id"]).strip()
        course_code = str(args["course_code"]).strip().upper()
        mode = str(args["mode"]).strip().lower()
        entry_file = str(args.get("entry_file", "")).strip()
        command = str(args.get("command", "")).strip()
        extra_args = args.get("args") or []
        timeout_s = args.get("timeout_s")

        res = sandbox.execute(
            course_code=course_code,
            assign_id=assign_id,
            mode=mode,
            entry_file=entry_file,
            command=command,
            args=extra_args if isinstance(extra_args, list) else [str(extra_args)],
            timeout_s=int(timeout_s) if timeout_s is not None else None,
        )

        # Register any newly generated files as workspace artifacts
        if mode != "detect" and res.generated_files:
            ws_dir = resolve_workspace_dir(base_data_dir, course_code, assign_id)
            for rel in res.generated_files:
                try:
                    fp = resolve_jailed_path(ws_dir, rel)
                    if fp.exists() and fp.is_file():
                        digest = file_sha256(fp)
                        art = memory.upsert_artifact(
                            assign_id=assign_id,
                            course_code=course_code,
                            rel_path=rel,
                            abs_path=str(fp),
                            sha256=digest,
                            produced_by="sandbox",
                            status="generated",
                        )
                        _emit(
                            bus,
                            EventType.ARTIFACT_UPDATED,
                            assign_id=assign_id,
                            course_code=course_code,
                            rel_path=rel,
                            sha256=digest,
                            status=art.get("status", "generated"),
                        )
                except PathEscapeError:
                    continue

        if mode == "detect":
            avail = [k for k, v in (res.runtimes or {}).items() if v.get("available")]
            return ToolResult(
                ok=True,
                summary=f"Detected runtimes: {', '.join(avail) or 'none'}.",
                data=res.to_dict(),
            )

        if res.missing_runtime:
            return ToolResult(
                ok=False,
                summary=res.error,
                data=res.to_dict(),
                error=res.error,
            )

        summary = (
            f"Sandbox ({mode}) succeeded in {res.duration_ms} ms."
            if res.ok
            else f"Sandbox ({mode}) failed: {res.error}"
        )
        return ToolResult(
            ok=res.ok,
            summary=summary,
            data=res.to_dict(),
            undo_data={"generated_files": res.generated_files, "workspace_dir": str(resolve_workspace_dir(base_data_dir, course_code, assign_id))} if res.generated_files else None,
            error=res.error,
        )

    def _undo_sandbox_execute(undo: dict[str, Any]) -> str:
        ws_dir = Path(undo["workspace_dir"])
        removed = 0
        for rel in undo.get("generated_files", []):
            try:
                fp = resolve_jailed_path(ws_dir, rel)
                if fp.exists() and fp.is_file():
                    fp.unlink()
                    removed += 1
            except PathEscapeError:
                continue
        return f"Removed {removed} sandbox-generated file(s)."

    # 3. rubric_manage -------------------------------------------------------
    def _rubric_tier(args: dict[str, Any]) -> RiskTier:
        op = str(args.get("op", "")).strip().lower()
        return RiskTier.READ if op == "get" else RiskTier.REVERSIBLE

    def _rubric_manage(args: dict[str, Any]) -> ToolResult:
        assign_id = str(args["assign_id"]).strip()
        course_code = str(args["course_code"]).strip().upper()
        op = str(args["op"]).strip().lower()
        assignment_title = str(args.get("assignment_title", "")).strip()
        thread_id = str(args.get("thread_id", "")).strip()

        existing = memory.get_submission_by_assign(assign_id, course_code)
        prev_rubric = list(existing["rubric"]) if existing else []

        if op == "get":
            return ToolResult(
                ok=True,
                summary=f"Loaded {len(prev_rubric)} rubric item(s) for {assign_id}.",
                data={
                    "assign_id": assign_id,
                    "rubric": prev_rubric,
                    "policy_warning": existing.get("policy_warning", "") if existing else "",
                },
            )

        raw_items = args.get("items")
        if not isinstance(raw_items, list):
            msg = f"rubric_manage(op='{op}') requires 'items' as a list."
            return ToolResult(ok=False, summary=msg, error=msg)

        if op == "set":
            normalized: list[dict[str, Any]] = []
            for idx, item in enumerate(raw_items, start=1):
                if not isinstance(item, dict):
                    continue
                normalized.append({
                    "id": str(item.get("id") or f"r{idx}"),
                    "criterion": str(item.get("criterion") or item.get("description") or "").strip(),
                    "points": float(item.get("points", 0) or 0),
                    "target_file": str(item.get("target_file", "")).strip(),
                    "check_type": str(item.get("check_type", "manual")).strip(),
                    "status": str(item.get("status", "pending")).strip(),
                })
            sub = memory.upsert_rubric(
                assign_id,
                course_code,
                normalized,
                assignment_title=assignment_title,
                thread_id=thread_id,
            )
            _emit(bus, EventType.RUBRIC_UPDATED, assign_id=assign_id, rubric=sub["rubric"])
            return ToolResult(
                ok=True,
                summary=f"Saved {len(normalized)} rubric item(s) for {course_code}/{assign_id}.",
                data={
                    "assign_id": assign_id,
                    "rubric": sub["rubric"],
                    "policy_warning": sub.get("policy_warning", ""),
                },
                undo_data={"assign_id": assign_id, "course_code": course_code, "prev_rubric": prev_rubric},
            )

        if op == "update_status":
            by_id = {str(it.get("id")): dict(it) for it in prev_rubric}
            updated_count = 0
            for patch in raw_items:
                if not isinstance(patch, dict):
                    continue
                rid = str(patch.get("id", "")).strip()
                if rid in by_id:
                    if "status" in patch:
                        by_id[rid]["status"] = str(patch["status"]).strip()
                    if "target_file" in patch:
                        by_id[rid]["target_file"] = str(patch["target_file"]).strip()
                    updated_count += 1
            merged = list(by_id.values())
            sub = memory.upsert_rubric(assign_id, course_code, merged, thread_id=thread_id)
            _emit(bus, EventType.RUBRIC_UPDATED, assign_id=assign_id, rubric=sub["rubric"])
            return ToolResult(
                ok=True,
                summary=f"Updated {updated_count} rubric item(s) for {assign_id}.",
                data={
                    "assign_id": assign_id,
                    "rubric": sub["rubric"],
                    "policy_warning": sub.get("policy_warning", ""),
                },
                undo_data={"assign_id": assign_id, "course_code": course_code, "prev_rubric": prev_rubric},
            )

        msg = f"Unknown rubric_manage op '{op}'. Expected get|set|update_status."
        return ToolResult(ok=False, summary=msg, error=msg)

    def _undo_rubric_manage(undo: dict[str, Any]) -> str:
        memory.upsert_rubric(undo["assign_id"], undo["course_code"], undo.get("prev_rubric", []))
        _emit(bus, EventType.RUBRIC_UPDATED, assign_id=undo["assign_id"], rubric=undo.get("prev_rubric", []))
        return f"Restored previous rubric for {undo['assign_id']}."

    # 4. report_build_document -----------------------------------------------
    def _report_tier(args: dict[str, Any]) -> RiskTier:
        if str(args.get("get_template") or "").strip():
            return RiskTier.READ
        return RiskTier.REVERSIBLE

    def _report_build_document(args: dict[str, Any]) -> ToolResult:
        tmpl_style = str(args.get("get_template") or "").strip().lower()
        if tmpl_style:
            chosen = tmpl_style if tmpl_style in HTML_REPORT_TEMPLATES else "executive"
            return ToolResult(
                ok=True,
                summary=f"Loaded verified A4 HTML report template ('{chosen}').",
                data={
                    "template": get_html_report_template(chosen),
                    "style": chosen,
                    "available_styles": list(HTML_REPORT_TEMPLATES.keys()),
                    "next_step": (
                        "This is ONLY a template, NOT a document. No file exists yet. Fill it with the full tailored "
                        "content, then call report_build_document(source_content=<complete html>, output_format='pdf', "
                        "output_name='<Name>.pdf') and only mention the file path that call returns."
                    ),
                },
            )

        assign_id = str(args.get("assign_id") or "general").strip() or "general"
        course_code = (str(args.get("course_code") or "GEN").strip().upper()) or "GEN"
        source_md_path = str(args.get("source_md_path") or "").strip()
        source_content = args.get("source_content")
        output_format = str(args.get("output_format") or "").strip().lower()
        output_name = str(args.get("output_name") or "").strip()
        thread_id = str(args.get("thread_id", "")).strip()
        theme = str(args.get("theme", "modern_dark")).strip().lower()
        landscape = bool(args.get("landscape", False))
        latex_engine = str(args.get("latex_engine", "auto")).strip().lower()

        if output_format not in {"pdf", "docx", "pptx"}:
            msg = f"Unsupported output_format '{output_format}'. Expected 'pdf', 'docx', or 'pptx'."
            return ToolResult(ok=False, summary=msg, error=msg)
        if not output_name:
            msg = "Provide 'output_name' when compiling a document."
            return ToolResult(ok=False, summary=msg, error=msg)

        ws_dir = resolve_workspace_dir(base_data_dir, course_code, assign_id)
        local_career_dir = (base_data_dir / "career").resolve()
        use_career_root = False
        src_path: Optional[Path] = None

        if source_content is not None and str(source_content).strip():
            # Allow one-step inline document generation without needing a prior write call.
            default_ext = _detect_source_ext(str(source_content), output_format)
            src_rel = source_md_path or f"{Path(output_name).stem or 'document'}{default_ext}"
            norm_src = src_rel.replace("\\", "/").lstrip("./")
            if norm_src.startswith("data/career/"):
                use_career_root = True
                norm_src = norm_src[len("data/career/") :]
            elif norm_src.startswith("career/"):
                use_career_root = True
                norm_src = norm_src[len("career/") :]
            elif assign_id.lower() in {"cv_draft", "career", "cv"}:
                use_career_root = True
            target_root = local_career_dir if use_career_root else ws_dir
            try:
                src_path = resolve_jailed_path(target_root, norm_src)
            except PathEscapeError as exc:
                return ToolResult(ok=False, summary=str(exc), error=str(exc))
            src_path.parent.mkdir(parents=True, exist_ok=True)
            src_path.write_text(str(source_content), encoding="utf-8")
        else:
            if not source_md_path:
                msg = "Provide 'source_md_path' or inline 'source_content'."
                return ToolResult(ok=False, summary=msg, error=msg)
            norm_src = source_md_path.replace("\\", "/").lstrip("./")
            if norm_src.startswith("data/career/"):
                use_career_root = True
                norm_src = norm_src[len("data/career/") :]
            elif norm_src.startswith("career/"):
                use_career_root = True
                norm_src = norm_src[len("career/") :]

            if use_career_root:
                try:
                    src_path = resolve_jailed_path(local_career_dir, norm_src)
                except PathEscapeError as exc:
                    return ToolResult(ok=False, summary=str(exc), error=str(exc))
            else:
                try:
                    cand_ws = resolve_jailed_path(ws_dir, source_md_path)
                except PathEscapeError as exc:
                    return ToolResult(ok=False, summary=str(exc), error=str(exc))
                if cand_ws.is_file():
                    src_path = cand_ws
                elif local_career_dir.exists():
                    try:
                        cand_car = resolve_jailed_path(local_career_dir, norm_src)
                        if cand_car.is_file():
                            src_path = cand_car
                            use_career_root = True
                    except PathEscapeError:
                        pass
                if src_path is None:
                    src_path = cand_ws

        if not src_path.exists() or not src_path.is_file():
            msg = f"Source file not found: '{source_md_path}'."
            return ToolResult(ok=False, summary=msg, error=msg)

        active_root = local_career_dir if use_career_root else ws_dir
        clean_name = Path(output_name).name
        if not clean_name.lower().endswith(f".{output_format}"):
            clean_name = f"{clean_name}.{output_format}"
        rel_out = f"tailored/{clean_name}" if use_career_root else f"deliverables/{clean_name}"
        try:
            out_path = resolve_jailed_path(active_root, rel_out)
        except PathEscapeError as exc:
            return ToolResult(ok=False, summary=str(exc), error=str(exc))
        out_path.parent.mkdir(parents=True, exist_ok=True)

        prev_exists = out_path.exists() and out_path.is_file()
        prev_b64 = base64.b64encode(out_path.read_bytes()).decode("ascii") if prev_exists else ""

        src_ext = src_path.suffix.lower()
        engine_used = output_format
        page_count = 0
        try:
            if output_format == "pptx":
                res = build_pptx_deck(src_path, out_path, workspace_dir=active_root, theme=theme)
                if not res.ok:
                    return ToolResult(ok=False, summary=res.error, error=res.error)
                engine_used = res.engine
                page_count = res.page_count
            elif output_format == "docx":
                md_text = src_path.read_text(encoding="utf-8", errors="replace")
                _build_docx_report(md_text, active_root, out_path)
                engine_used = "python-docx"
            elif src_ext == ".tex":
                res = compile_latex_to_pdf(src_path, out_path, engine=latex_engine)
                if not res.ok:
                    return ToolResult(ok=False, summary=res.error, data={"log": res.log}, error=res.error)
                engine_used = res.engine
                page_count = res.page_count
            elif src_ext in {".html", ".htm"}:
                res = compile_html_to_pdf(src_path, out_path, is_file=True, landscape=landscape)
                if not res.ok:
                    return ToolResult(ok=False, summary=res.error, error=res.error)
                engine_used = res.engine
                page_count = res.page_count
            else:
                raw_text = src_path.read_text(encoding="utf-8", errors="replace")
                sniffed = _detect_source_ext(raw_text, output_format)
                if sniffed == ".html":
                    base_href = active_root.resolve().as_uri().rstrip("/") + "/"
                    html_doc = (
                        raw_text.replace("<head>", f'<head><base href="{html.escape(base_href)}"/>', 1)
                        if "<head>" in raw_text
                        else raw_text
                    )
                    res = compile_html_to_pdf(html_doc, out_path, is_file=False, landscape=landscape)
                    if not res.ok:
                        return ToolResult(ok=False, summary=res.error, error=res.error)
                    engine_used = res.engine
                    page_count = res.page_count
                elif sniffed == ".tex":
                    tex_tmp = src_path.with_name(f".{src_path.stem}_autodetect.tex")
                    tex_tmp.write_text(raw_text, encoding="utf-8")
                    try:
                        res = compile_latex_to_pdf(tex_tmp, out_path, engine=latex_engine)
                    finally:
                        try:
                            tex_tmp.unlink()
                        except OSError:
                            pass
                    if not res.ok:
                        return ToolResult(ok=False, summary=res.error, data={"log": res.log}, error=res.error)
                    engine_used = res.engine
                    page_count = res.page_count
                else:
                    html_str = _markdown_to_html(raw_text, active_root)
                    base_href = active_root.resolve().as_uri().rstrip("/") + "/"
                    html_with_base = html_str.replace("<head>", f'<head><base href="{html.escape(base_href)}"/>', 1)
                    res = compile_html_to_pdf(html_with_base, out_path, is_file=False, landscape=landscape)
                    if res.ok:
                        engine_used = res.engine
                        page_count = res.page_count
                    else:
                        _build_pdf_report(raw_text, active_root, out_path)
                        engine_used = "reportlab"
        except Exception as exc:
            msg = f"Failed to build {output_format.upper()} deliverable: {exc}"
            return ToolResult(ok=False, summary=msg, error=msg)

        size_kb = max(1, round(out_path.stat().st_size / 1024))
        digest = file_sha256(out_path)
        art = memory.upsert_artifact(
            assign_id=assign_id,
            course_code=course_code,
            rel_path=rel_out,
            abs_path=str(out_path),
            sha256=digest,
            produced_by="report_builder",
            status="deliverable",
            thread_id=thread_id,
        )
        _emit(
            bus,
            EventType.ARTIFACT_UPDATED,
            assign_id=assign_id,
            course_code=course_code,
            rel_path=rel_out,
            sha256=digest,
            status="deliverable",
        )
        return ToolResult(
            ok=True,
            summary=f"Built {output_format.upper()} deliverable '{rel_out}' via {engine_used} ({size_kb} KB).",
            data={
                "output_path": str(out_path),
                "rel_path": rel_out,
                "size_kb": size_kb,
                "format": output_format,
                "engine": engine_used,
                "page_count": page_count,
                "sha256": digest,
                "artifact_id": art.get("id", ""),
            },
            undo_data={
                "abs_path": str(out_path),
                "prev_exists": prev_exists,
                "prev_b64": prev_b64,
                "artifact_id": art.get("id", ""),
                "rel_path": rel_out,
            },
        )

    def _undo_report_build(undo: dict[str, Any]) -> str:
        out_path = Path(undo["abs_path"])
        if undo.get("prev_exists"):
            out_path.write_bytes(base64.b64decode(undo.get("prev_b64", "")))
            return f"Restored previous report '{undo.get('rel_path', out_path.name)}'."
        if out_path.exists():
            out_path.unlink()
        if undo.get("artifact_id"):
            memory.delete_artifact(undo["artifact_id"])
        return f"Deleted generated report '{undo.get('rel_path', out_path.name)}'."

    # 5. style_calibrate_text ------------------------------------------------
    def _style_tier(args: dict[str, Any]) -> RiskTier:
        action = str(args.get("action", "lint")).strip().lower()
        return RiskTier.READ if action == "lint" else RiskTier.REVERSIBLE

    def _style_calibrate_text(args: dict[str, Any]) -> ToolResult:
        action = str(args.get("action", "lint")).strip().lower()
        if action not in {"lint", "calibrate"}:
            msg = f"Unknown action '{action}'. Expected 'lint' or 'calibrate'."
            return ToolResult(ok=False, summary=msg, error=msg)

        assign_id = str(args.get("assign_id", "")).strip()
        course_code = str(args.get("course_code", "")).strip().upper()
        rel_path = str(args.get("rel_path", "")).strip()
        thread_id = str(args.get("thread_id", "")).strip()
        raw_text = args.get("text")

        target_file: Optional[Path] = None
        norm_rel = ""
        prev_bytes_b64 = ""
        prev_artifact: Optional[dict[str, Any]] = None
        if raw_text is None or not str(raw_text).strip():
            if not (assign_id and course_code and rel_path):
                msg = "Provide either 'text' or ('assign_id', 'course_code', 'rel_path')."
                return ToolResult(ok=False, summary=msg, error=msg)
            ws_dir = resolve_workspace_dir(base_data_dir, course_code, assign_id)
            try:
                target_file = resolve_jailed_path(ws_dir, rel_path)
            except PathEscapeError as exc:
                return ToolResult(ok=False, summary=str(exc), error=str(exc))
            if not target_file.exists() or not target_file.is_file():
                msg = f"File not found in workspace: '{rel_path}'."
                return ToolResult(ok=False, summary=msg, error=msg)
            norm_rel = target_file.relative_to(ws_dir.resolve()).as_posix()
            prev_bytes = target_file.read_bytes()
            prev_bytes_b64 = base64.b64encode(prev_bytes).decode("ascii")
            source_text = prev_bytes.decode("utf-8", errors="replace")
            prev_artifact = next(
                (a for a in memory.list_artifacts(assign_id=assign_id, course_code=course_code) if a["rel_path"] == norm_rel),
                None,
            )
        else:
            source_text = str(raw_text)
            if assign_id and course_code and rel_path:
                ws_dir = resolve_workspace_dir(base_data_dir, course_code, assign_id)
                try:
                    target_file = resolve_jailed_path(ws_dir, rel_path)
                    norm_rel = target_file.relative_to(ws_dir.resolve()).as_posix()
                    if target_file.exists() and target_file.is_file():
                        prev_bytes_b64 = base64.b64encode(target_file.read_bytes()).decode("ascii")
                    prev_artifact = next(
                        (a for a in memory.list_artifacts(assign_id=assign_id, course_code=course_code) if a["rel_path"] == norm_rel),
                        None,
                    )
                except PathEscapeError as exc:
                    return ToolResult(ok=False, summary=str(exc), error=str(exc))

        if action == "lint":
            report = lint_markdown_style(source_text)
            report_dict = {
                "ai_cliche_hits": report.ai_cliche_hits,
                "cliche_count": report.cliche_count,
                "burstiness_std": report.burstiness_std,
                "em_dash_count": report.em_dash_count,
                "flagged_paragraphs": report.flagged_paragraphs,
                "needs_calibration": report.needs_calibration,
            }
            if assign_id and course_code:
                memory.update_submission_meta(
                    assign_id=assign_id,
                    course_code=course_code,
                    style_report=report_dict,
                    thread_id=thread_id,
                )
            return ToolResult(
                ok=True,
                summary=(
                    f"Style lint: {report.cliche_count} cliche(s), "
                    f"burstiness std={report.burstiness_std}, em_dashes={report.em_dash_count}, "
                    f"needs_calibration={report.needs_calibration}."
                ),
                data={"report": report_dict},
            )

        samples_path = str(args.get("samples_path", "")).strip()
        fp = extract_voice_fingerprint(samples_path if samples_path else None)
        cal = calibrate_markdown(
            source_text,
            voice_fingerprint=fp,
            provider=provider,
            force=bool(args.get("force", False)),
        )
        style_report = {
            "changed": cal.changed,
            "reverted": cal.reverted,
            "warning": cal.warning,
            "locked_spans_total": cal.locked_spans_total,
            "locked_spans_preserved": cal.locked_spans_preserved,
            "before": {
                "cliche_count": cal.before_report.cliche_count,
                "burstiness_std": cal.before_report.burstiness_std,
                "em_dash_count": cal.before_report.em_dash_count,
                "needs_calibration": cal.before_report.needs_calibration,
            },
            "after": {
                "cliche_count": cal.after_report.cliche_count,
                "burstiness_std": cal.after_report.burstiness_std,
                "em_dash_count": cal.after_report.em_dash_count,
                "needs_calibration": cal.after_report.needs_calibration,
            },
        }
        if assign_id and course_code:
            memory.update_submission_meta(
                assign_id=assign_id,
                course_code=course_code,
                style_report=style_report,
                thread_id=thread_id,
            )

        undo_data: Optional[dict[str, Any]] = None
        if cal.changed and target_file is not None and norm_rel:
            target_file.parent.mkdir(parents=True, exist_ok=True)
            target_file.write_text(cal.text, encoding="utf-8")
            digest = file_sha256(target_file)
            art = memory.upsert_artifact(
                assign_id=assign_id,
                course_code=course_code,
                rel_path=norm_rel,
                abs_path=str(target_file),
                sha256=digest,
                produced_by="style_calibrator",
                status="draft",
                thread_id=thread_id,
            )
            _emit(
                bus,
                EventType.ARTIFACT_UPDATED,
                assign_id=assign_id,
                course_code=course_code,
                rel_path=norm_rel,
                sha256=digest,
                status=art.get("status", "draft"),
            )
            if prev_bytes_b64:
                undo_data = {
                    "abs_path": str(target_file),
                    "prev_bytes_b64": prev_bytes_b64,
                    "prev_artifact": prev_artifact,
                    "rel_path": norm_rel,
                }

        summary = (
            f"Calibrated text ({cal.locked_spans_preserved}/{cal.locked_spans_total} protected spans preserved)."
            if cal.changed
            else (cal.warning or "Text already meets natural style checks; no rewrite needed.")
        )
        return ToolResult(
            ok=True,
            summary=summary,
            data={"text": cal.text, "style_report": style_report},
            undo_data=undo_data,
        )

    def _undo_style_calibrate(undo: dict[str, Any]) -> str:
        abs_path = Path(undo["abs_path"])
        rel_path = undo.get("rel_path", abs_path.name)
        abs_path.write_bytes(base64.b64decode(undo.get("prev_bytes_b64", "")))
        prev_art = undo.get("prev_artifact")
        if isinstance(prev_art, dict):
            memory.upsert_artifact(
                assign_id=prev_art["assign_id"],
                course_code=prev_art["course_code"],
                rel_path=prev_art["rel_path"],
                abs_path=prev_art["abs_path"],
                sha256=prev_art.get("sha256", ""),
                produced_by=prev_art.get("produced_by", "agent"),
                status=prev_art.get("status", "draft"),
                thread_id=prev_art.get("thread_id", ""),
            )
        return f"Restored '{rel_path}' prior to style calibration."

    # 7. local_file_access (CONFIRM-gated access to user PC files/folders) ---
    def _local_precheck(args: dict[str, Any]) -> Optional[str]:
        op = str(args.get("op") or "").strip().lower()
        if op not in {"read", "list", "import_to_career", "import_to_workspace"}:
            return f"Unsupported local_file_access op '{op}'."
        resolved, err = _check_local_path_allowed(str(args.get("path") or ""))
        if err or resolved is None:
            return err or "Blocked local path."
        if op == "list":
            if not resolved.exists() or not resolved.is_dir():
                return f"Folder not found: '{resolved}'."
        else:
            if not resolved.exists() or not resolved.is_file():
                return f"File not found: '{resolved}'."
            if resolved.stat().st_size > _MAX_LOCAL_FILE_BYTES:
                return f"File '{resolved.name}' exceeds 25 MB limit."
            if op == "import_to_workspace":
                if not str(args.get("course_code") or "").strip() or not str(args.get("assign_id") or "").strip():
                    return "import_to_workspace requires both 'course_code' and 'assign_id'."
        return None

    def _local_preview(args: dict[str, Any]) -> tuple[str, str, str]:
        op = str(args.get("op") or "read").strip().lower()
        resolved, _ = _check_local_path_allowed(str(args.get("path") or ""))
        disp = resolved if resolved is not None else Path(str(args.get("path") or "").strip().strip('"'))
        if op == "list":
            return (
                f"List local folder: {disp.name or str(disp)}",
                f"Allow UniMate to list files in '{disp}'?",
                "Allow list",
            )
        size_kb = max(1, round(disp.stat().st_size / 1024)) if disp.is_file() else 0
        size_hint = f" ({size_kb} KB)" if size_kb else ""
        if op == "import_to_career":
            return (
                f"Import to Career: {disp.name}",
                f"Copy '{disp}'{size_hint} into your Career workspace and read it?",
                "Import & read",
            )
        if op == "import_to_workspace":
            cc = str(args.get("course_code") or "").strip().upper()
            aid = str(args.get("assign_id") or "").strip()
            return (
                f"Import file: {disp.name}",
                f"Copy '{disp}'{size_hint} into workspace {cc}/{aid}?",
                "Import file",
            )
        return (
            f"Read local file: {disp.name}",
            f"Allow UniMate to read '{disp}'{size_hint}?",
            "Allow read",
        )

    def _local_file_access(args: dict[str, Any]) -> ToolResult:
        deny = _local_precheck(args)
        if deny is not None:
            return ToolResult(ok=False, summary=deny, error=deny)

        op = str(args.get("op") or "").strip().lower()
        resolved, _ = _check_local_path_allowed(str(args.get("path") or ""))
        assert resolved is not None
        max_chars = int(args.get("max_chars") or 16_000)

        if op == "list":
            entries: list[dict[str, Any]] = []
            for p in sorted(resolved.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))[:100]:
                if p.name.startswith(".env") or p.name.lower() in _SENSITIVE_LOCAL_FILENAMES:
                    continue
                entries.append({
                    "name": p.name,
                    "kind": "dir" if p.is_dir() else "file",
                    "size_kb": round(p.stat().st_size / 1024, 1) if p.is_file() else None,
                })
            return ToolResult(
                ok=True,
                summary=f"Listed {len(entries)} item(s) in '{resolved.name or str(resolved)}'.",
                data={"path": str(resolved), "entries": entries},
            )

        if op == "read":
            try:
                content, truncated, total = _extract_local_document_text(resolved, max_chars=max_chars)
            except Exception as exc:
                return ToolResult(ok=False, summary=f"Failed to read '{resolved.name}': {exc}", error=str(exc))
            return ToolResult(
                ok=True,
                summary=f"Read '{resolved.name}' ({len(content)} of {total} chars).",
                data={
                    "path": str(resolved),
                    "filename": resolved.name,
                    "content": content,
                    "char_count": total,
                    "truncated": truncated,
                },
            )

        if op == "import_to_career":
            career_dir.mkdir(parents=True, exist_ok=True)
            safe_name = Path(resolved.name).name
            dest = resolve_jailed_path(career_dir, safe_name)
            if dest != resolved:
                shutil.copy2(resolved, dest)
            content = ""
            truncated = False
            try:
                content, truncated, _total = _extract_local_document_text(dest, max_chars=max_chars)
            except Exception:
                content = ""
            norm_rel = dest.relative_to(career_dir).as_posix()
            return ToolResult(
                ok=True,
                summary=f"Imported '{resolved.name}' into Career workspace as '{norm_rel}'.",
                data={
                    "rel_path": norm_rel,
                    "abs_path": str(dest),
                    "source_path": str(resolved),
                    "content": content,
                    "truncated": truncated,
                },
            )

        course_code = str(args.get("course_code") or "").strip().upper()
        assign_id = str(args.get("assign_id") or "").strip()
        thread_id = str(args.get("thread_id") or "").strip()
        ws_dir = resolve_workspace_dir(base_data_dir, course_code, assign_id)
        ws_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(resolved.name).name
        dest = resolve_jailed_path(ws_dir, safe_name)
        if dest != resolved:
            shutil.copy2(resolved, dest)
        norm_rel = dest.relative_to(ws_dir).as_posix()
        digest = file_sha256(dest)
        art = memory.upsert_artifact(
            assign_id=assign_id,
            course_code=course_code,
            rel_path=norm_rel,
            abs_path=str(dest),
            sha256=digest,
            produced_by="user_import",
            status="imported",
            thread_id=thread_id,
        )
        _emit(
            bus,
            EventType.ARTIFACT_UPDATED,
            assign_id=assign_id,
            course_code=course_code,
            rel_path=norm_rel,
            sha256=digest,
            status=art.get("status", "imported"),
        )
        content = ""
        truncated = False
        try:
            content, truncated, _total = _extract_local_document_text(dest, max_chars=max_chars)
        except Exception:
            content = ""
        return ToolResult(
            ok=True,
            summary=f"Imported '{resolved.name}' into {course_code}/{assign_id} as '{norm_rel}'.",
            data={
                "rel_path": norm_rel,
                "abs_path": str(dest),
                "sha256": digest,
                "content": content,
                "truncated": truncated,
            },
        )

    # 6. career_workspace_op (CV, cover letter, and job-application profile) -
    career_dir = (base_data_dir / "career").resolve()

    def _career_tier(args: dict[str, Any]) -> RiskTier:
        op = str(args.get("op", "list")).strip().lower()
        return RiskTier.READ if op in {"list", "read"} else RiskTier.REVERSIBLE

    def _career_workspace_op(args: dict[str, Any]) -> ToolResult:
        op = str(args.get("op") or "").strip().lower()

        if op == "get_cv_template":
            style = str(args.get("style") or "classic").strip().lower()
            chosen_style = style if style in LATEX_CV_TEMPLATES else "classic"
            return ToolResult(
                ok=True,
                summary=f"Loaded verified 1-page TinyTeX LaTeX CV template ('{chosen_style}').",
                data={
                    "template": get_latex_cv_template(chosen_style),
                    "style": chosen_style,
                    "available_styles": list(LATEX_CV_TEMPLATES.keys()),
                    "verified_packages": list(TINYTEX_VERIFIED_PACKAGES),
                },
            )

        if op == "init":
            existed = career_dir.exists()
            career_dir.mkdir(parents=True, exist_ok=True)
            (career_dir / "tailored").mkdir(exist_ok=True)
            return ToolResult(
                ok=True,
                summary=f"Initialized career workspace at {career_dir}.",
                data={"career_dir": str(career_dir), "files": []},
                undo_data={"op": "init", "career_dir": str(career_dir), "existed": existed},
            )

        if op == "list":
            if not career_dir.exists():
                return ToolResult(ok=True, summary="Career workspace is empty (no CV/profile saved yet).", data={"career_dir": str(career_dir), "files": []})
            files = sorted(p.relative_to(career_dir).as_posix() for p in career_dir.rglob("*") if p.is_file())
            return ToolResult(ok=True, summary=f"{len(files)} file(s) in career workspace.", data={"career_dir": str(career_dir), "files": files})

        rel_path = str(args.get("rel_path") or "").strip()
        if not rel_path:
            return ToolResult(ok=False, summary="Missing required 'rel_path'.", error="missing_rel_path")
        try:
            target = resolve_jailed_path(career_dir, rel_path)
        except PathEscapeError as exc:
            return ToolResult(ok=False, summary=str(exc), error=str(exc))

        norm_rel = target.relative_to(career_dir).as_posix()

        if op == "read":
            if not target.is_file():
                return ToolResult(ok=False, summary=f"Career file not found: '{norm_rel}'.", error="not_found")
            try:
                text, truncated, _total = _extract_local_document_text(target, max_chars=16_000)
            except Exception as exc:
                return ToolResult(ok=False, summary=f"Failed to read '{norm_rel}': {exc}", error=str(exc))
            return ToolResult(
                ok=True,
                summary=f"Read career file '{norm_rel}' ({len(text)} chars).",
                data={"rel_path": norm_rel, "abs_path": str(target), "content": text, "truncated": truncated},
            )

        if op in {"write", "patch"}:
            career_dir.mkdir(parents=True, exist_ok=True)
            prev_exists = target.is_file()
            prev_b64 = base64.b64encode(target.read_bytes()).decode("ascii") if prev_exists else ""
            if op == "write":
                if "content" not in args or args["content"] is None:
                    return ToolResult(ok=False, summary="Missing 'content' for write.", error="missing_content")
                new_text = str(args["content"])
            else:
                if not prev_exists:
                    return ToolResult(ok=False, summary=f"Cannot patch missing file '{norm_rel}'.", error="not_found")
                old_text = target.read_text(encoding="utf-8", errors="replace")
                old_seg = str(args.get("target") or "")
                rep_seg = str(args.get("replacement") or "")
                if not old_seg or old_seg not in old_text:
                    return ToolResult(ok=False, summary=f"Target snippet not found in '{norm_rel}'.", error="target_not_found")
                new_text = old_text.replace(old_seg, rep_seg, 1)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(new_text, encoding="utf-8")
            return ToolResult(
                ok=True,
                summary=f"{'Wrote' if op == 'write' else 'Patched'} career file '{norm_rel}' ({len(new_text)} chars).",
                data={"rel_path": norm_rel, "abs_path": str(target)},
                undo_data={"op": op, "abs_path": str(target), "prev_exists": prev_exists, "prev_b64": prev_b64, "rel_path": norm_rel},
            )

        if op == "compile_cv":
            if not target.is_file():
                return ToolResult(ok=False, summary=f"CV source not found: '{norm_rel}'.", error="not_found")
            out_fmt = str(args.get("output_format") or "pdf").strip().lower()
            if out_fmt not in {"pdf", "docx"}:
                out_fmt = "pdf"
            out_name = Path(str(args.get("output_name") or f"{target.stem}.{out_fmt}")).name
            if not out_name.lower().endswith(f".{out_fmt}"):
                out_name = f"{out_name}.{out_fmt}"
            try:
                out_file = resolve_jailed_path(career_dir, f"tailored/{out_name}")
            except PathEscapeError as exc:
                return ToolResult(ok=False, summary=str(exc), error=str(exc))
            out_file.parent.mkdir(parents=True, exist_ok=True)

            prev_exists = out_file.is_file()
            prev_b64 = base64.b64encode(out_file.read_bytes()).decode("ascii") if prev_exists else ""
            ext = target.suffix.lower()
            engine_used = out_fmt
            page_count = 0
            if out_fmt == "docx":
                md_text = target.read_text(encoding="utf-8", errors="replace")
                _build_docx_report(md_text, career_dir, out_file)
                engine_used = "python-docx"
            elif ext == ".tex":
                res = compile_latex_to_pdf(target, out_file, engine=str(args.get("latex_engine") or "auto"))
                if not res.ok:
                    return ToolResult(ok=False, summary=res.error, data={"log": res.log}, error=res.error)
                engine_used = res.engine
                page_count = res.page_count
            elif ext in {".html", ".htm"}:
                res = compile_html_to_pdf(target, out_file, is_file=True)
                if not res.ok:
                    return ToolResult(ok=False, summary=res.error, error=res.error)
                engine_used = res.engine
                page_count = res.page_count
            elif ext in {".md", ".markdown", ".txt"}:
                md_text = target.read_text(encoding="utf-8", errors="replace")
                if _detect_source_ext(md_text, "pdf") == ".html":
                    res = compile_html_to_pdf(md_text, out_file, is_file=False)
                    if not res.ok:
                        return ToolResult(ok=False, summary=res.error, error=res.error)
                    engine_used = res.engine
                    page_count = res.page_count
                else:
                    html_str = _markdown_to_html(md_text, career_dir, cv_style=True)
                    res = compile_html_to_pdf(html_str, out_file, is_file=False)
                    if res.ok:
                        engine_used = res.engine
                        page_count = res.page_count
                    else:
                        _build_pdf_report(md_text, career_dir, out_file)
                        engine_used = "reportlab"
            else:
                return ToolResult(
                    ok=False,
                    summary="compile_cv supports .tex, .html/.htm, .md, or .txt source files.",
                    error="unsupported_ext",
                )

            size_kb = max(1, round(out_file.stat().st_size / 1024))
            rel_out = out_file.relative_to(career_dir).as_posix()
            return ToolResult(
                ok=True,
                summary=f"Compiled CV '{rel_out}' via {engine_used} ({size_kb} KB, {page_count} page(s)).",
                data={
                    "rel_path": rel_out,
                    "abs_path": str(out_file),
                    "size_kb": size_kb,
                    "page_count": page_count,
                    "engine": engine_used,
                },
                undo_data={
                    "op": "compile_cv",
                    "abs_path": str(out_file),
                    "prev_exists": prev_exists,
                    "prev_b64": prev_b64,
                    "rel_path": rel_out,
                },
            )

        return ToolResult(ok=False, summary=f"Unknown career_workspace_op '{op}'.", error="invalid_op")

    def _undo_career_op(undo: dict[str, Any]) -> str:
        if undo.get("op") == "init":
            return "Career workspace init noted."
        abs_path = Path(undo["abs_path"])
        rel_path = undo.get("rel_path", abs_path.name)
        if undo.get("prev_exists"):
            abs_path.parent.mkdir(parents=True, exist_ok=True)
            abs_path.write_bytes(base64.b64decode(undo.get("prev_b64", "")))
            return f"Restored previous '{rel_path}'."
        if abs_path.exists():
            abs_path.unlink()
        return f"Removed '{rel_path}'."

    return [
        ToolSpec(
            name="workspace_file_op",
            description=(
                "Initialize, list, read, write, or patch files strictly inside an assignment's jailed "
                "workspace (data/workspaces/<course>/<assign_id>/). Tracks SHA-256 artifacts and supports 1-click Undo."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "assign_id": {"type": "string", "description": "Assignment identifier."},
                    "course_code": {"type": "string", "description": "Course code (e.g. DSC201, CS301)."},
                    "op": {
                        "type": "string",
                        "enum": ["init", "list", "read", "write", "patch"],
                        "description": "File operation to perform.",
                    },
                    "rel_path": {"type": "string", "description": "Relative file path inside the assignment workspace."},
                    "content": {"type": "string", "description": "Full file text (for op='write')."},
                    "target": {"type": "string", "description": "Exact text block to replace (for op='patch')."},
                    "replacement": {"type": "string", "description": "Replacement text (for op='patch')."},
                    "start_line": {"type": "integer", "description": "1-based start line (optional for op='read')."},
                    "end_line": {"type": "integer", "description": "1-based end line inclusive (optional for op='read')."},
                    "thread_id": {"type": "string", "description": "Optional LangGraph thread_id for artifact tracking."},
                },
                "required": ["assign_id", "course_code", "op"],
            },
            risk_tier=RiskTier.REVERSIBLE,
            tier_resolver=_workspace_tier,
            badge_key="notes",
            handler=_workspace_file_op,
            undo_handler=_undo_workspace_file_op,
        ),
        ToolSpec(
            name="sandbox_execute",
            description=(
                "Detect available compilers/runtimes or execute assignment code safely inside the jailed "
                "workspace (python, ipynb, sql, r, cpp, java, octave, or CONFIRM-gated custom command)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "assign_id": {"type": "string", "description": "Assignment identifier."},
                    "course_code": {"type": "string", "description": "Course code."},
                    "mode": {
                        "type": "string",
                        "enum": ["detect", "python", "ipynb", "sql", "r", "cpp", "java", "octave", "custom"],
                        "description": "Execution mode.",
                    },
                    "entry_file": {"type": "string", "description": "Relative script/notebook path in workspace."},
                    "command": {"type": "string", "description": "Custom command string (required when mode='custom'; CONFIRM-gated)."},
                    "args": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional CLI arguments.",
                    },
                    "timeout_s": {"type": "integer", "description": "Optional timeout override in seconds."},
                },
                "required": ["assign_id", "course_code", "mode"],
            },
            risk_tier=RiskTier.REVERSIBLE,
            tier_resolver=_sandbox_tier,
            badge_key="notes",
            handler=_sandbox_execute,
            undo_handler=_undo_sandbox_execute,
            preview_builder=_sandbox_preview,
        ),
        ToolSpec(
            name="rubric_manage",
            description=(
                "Get, set, or update structured assignment rubric items persisted in SQLite submissions.rubric_json."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "assign_id": {"type": "string", "description": "Assignment identifier."},
                    "course_code": {"type": "string", "description": "Course code."},
                    "op": {
                        "type": "string",
                        "enum": ["get", "set", "update_status"],
                        "description": "Rubric operation.",
                    },
                    "items": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "Rubric items list (for set or update_status).",
                    },
                    "assignment_title": {"type": "string", "description": "Optional assignment title."},
                    "thread_id": {"type": "string", "description": "Optional thread_id."},
                },
                "required": ["assign_id", "course_code", "op"],
            },
            risk_tier=RiskTier.REVERSIBLE,
            tier_resolver=_rubric_tier,
            badge_key="moodle",
            handler=_rubric_manage,
            undo_handler=_undo_rubric_manage,
        ),
        ToolSpec(
            name="report_build_document",
            description=(
                "Load verified A4 HTML/CSS/SVG report templates (get_template='executive'|'academic') OR compile a "
                "document source (.html, .tex, .md, or slide .json) from a workspace or data/career/ (or inline "
                "'source_content') into .pdf, .docx, or .pptx. Prefer styled HTML->PDF (with @page, hero banner, "
                "KPI cards, tables, callouts, and inline SVG charts/diagrams) for visual reports/briefs, LaTeX (.tex) "
                "for CVs, and JSON for .pptx decks."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "get_template": {
                        "type": "string",
                        "enum": ["executive", "academic"],
                        "description": (
                            "Optional: load a verified A4 HTML/CSS/SVG report template ('executive' with hero banner, "
                            "KPI cards, inline SVG charts/diagrams, badges, tables, callouts; or 'academic') instead of compiling."
                        ),
                    },
                    "assign_id": {"type": "string", "description": "Optional workspace identifier (default 'general')."},
                    "course_code": {"type": "string", "description": "Optional course code (default 'GEN')."},
                    "source_md_path": {"type": "string", "description": "Path to existing source file (.md, .tex, .html, or .json) in workspace or data/career/."},
                    "source_content": {"type": "string", "description": "Optional inline HTML/Markdown/LaTeX/JSON content to write and compile immediately."},
                    "output_format": {
                        "type": "string",
                        "enum": ["pdf", "docx", "pptx"],
                        "description": "Target deliverable format (required when compiling).",
                    },
                    "output_name": {"type": "string", "description": "Output filename (e.g. 'Executive_Report.pdf'; required when compiling)."},
                    "theme": {
                        "type": "string",
                        "enum": ["modern_dark", "clean_light", "academic_navy"],
                        "description": "Optional slide theme for pptx output.",
                    },
                    "landscape": {"type": "boolean", "description": "Optional landscape orientation for HTML/MD PDF."},
                    "latex_engine": {
                        "type": "string",
                        "enum": ["auto", "pdflatex", "xelatex"],
                        "description": "Optional LaTeX compiler for .tex sources.",
                    },
                    "thread_id": {"type": "string", "description": "Optional thread_id."},
                },
                "required": [],
            },
            risk_tier=RiskTier.REVERSIBLE,
            tier_resolver=_report_tier,
            badge_key="notes",
            handler=_report_build_document,
            undo_handler=_undo_report_build,
        ),
        ToolSpec(
            name="career_workspace_op",
            description=(
                "Manage the student's private career/CV workspace (data/career/): use op='get_cv_template' for our "
                "verified 1-page TinyTeX LaTeX CV template, read/write/patch CV files (.tex, .md, .html, .pdf, .docx), "
                "and compile .tex (preferred for CVs), .html, or .md directly into PDF or DOCX under data/career/tailored/."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "op": {
                        "type": "string",
                        "enum": ["init", "list", "read", "write", "patch", "compile_cv", "get_cv_template"],
                        "description": "Career workspace operation.",
                    },
                    "rel_path": {"type": "string", "description": "Relative path inside data/career/."},
                    "style": {
                        "type": "string",
                        "enum": ["classic", "academic", "modern"],
                        "description": "Optional CV LaTeX template style for get_cv_template (default 'classic').",
                    },
                    "content": {"type": "string", "description": "Full text (for write)."},
                    "target": {"type": "string", "description": "Exact snippet to replace (for patch)."},
                    "replacement": {"type": "string", "description": "Replacement text (for patch)."},
                    "output_name": {"type": "string", "description": "Optional output filename under tailored/ (for compile_cv)."},
                    "output_format": {"type": "string", "enum": ["pdf", "docx"], "description": "Optional output format for compile_cv (default pdf)."},
                    "latex_engine": {"type": "string", "enum": ["auto", "pdflatex", "xelatex"], "description": "Optional LaTeX engine."},
                },
                "required": ["op"],
            },
            risk_tier=RiskTier.READ,
            tier_resolver=_career_tier,
            badge_key="notes",
            handler=_career_workspace_op,
            undo_handler=_undo_career_op,
        ),
        ToolSpec(
            name="style_calibrate_text",
            description=(
                "Lint Markdown prose for AI-cliches/burstiness or calibrate it to match the student's writing voice "
                "while strictly preserving all code blocks, math, and citations."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["lint", "calibrate"],
                        "description": "'lint' inspects style without modifying text; 'calibrate' rewrites flagged prose.",
                    },
                    "text": {"type": "string", "description": "Optional Markdown text to lint/calibrate."},
                    "assign_id": {"type": "string", "description": "Optional assignment identifier."},
                    "course_code": {"type": "string", "description": "Optional course code."},
                    "rel_path": {"type": "string", "description": "Optional relative workspace Markdown file path."},
                    "samples_path": {"type": "string", "description": "Optional path to student writing sample(s)."},
                    "force": {"type": "boolean", "description": "Force calibration even if lint threshold passes."},
                    "thread_id": {"type": "string", "description": "Optional thread_id."},
                },
                "required": ["action"],
            },
            risk_tier=RiskTier.READ,
            tier_resolver=_style_tier,
            badge_key="notes",
            handler=_style_calibrate_text,
            undo_handler=_undo_style_calibrate,
        ),
        ToolSpec(
            name="local_file_access",
            description=(
                "Permission-gated (CONFIRM) access to read a user-specified file or list a folder anywhere safe on "
                "this PC (Downloads, Desktop, Documents, etc.), or import a resume/document into data/career/ or an "
                "assignment workspace. Supports PDF, DOCX, PPTX, IPYNB, LaTeX, Markdown, and source/text files."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "op": {
                        "type": "string",
                        "enum": ["read", "list", "import_to_career", "import_to_workspace"],
                        "description": "Operation to perform once the user approves.",
                    },
                    "path": {"type": "string", "description": "Full local PC file or folder path (quotes optional)."},
                    "max_chars": {"type": "integer", "description": "Optional max characters to extract (default 16000)."},
                    "course_code": {"type": "string", "description": "Required for import_to_workspace."},
                    "assign_id": {"type": "string", "description": "Required for import_to_workspace."},
                    "thread_id": {"type": "string", "description": "Optional thread_id."},
                },
                "required": ["op", "path"],
            },
            risk_tier=RiskTier.CONFIRM,
            badge_key="notes",
            handler=_local_file_access,
            preview_builder=_local_preview,
            precheck=_local_precheck,
        ),
    ]
