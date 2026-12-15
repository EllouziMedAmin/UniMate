"""Consolidated assignment workspace, sandbox, rubric, and report builder tools (SPEC-02)."""

from __future__ import annotations

import base64
import html
import re
from pathlib import Path
from typing import Any, Optional

from core.events import EventBus, EventType
from core.memory import MemoryStore
from core.sandbox import (
    PathEscapeError,
    Tier1Sandbox,
    file_sha256,
    resolve_jailed_path,
    resolve_workspace_dir,
)
from core.tools import RiskTier, ToolResult, ToolSpec

_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


def _emit(bus: Optional[EventBus], event_type: EventType, **payload: Any) -> None:
    if bus is not None:
        bus.publish(event_type, **payload)


# -- Markdown -> HTML / DOCX / PDF helpers -----------------------------------

def _markdown_to_html(md_text: str, workspace_dir: Path) -> str:
    """Convert basic Markdown (headings, lists, code blocks, paragraphs, local images) to HTML."""
    lines = (md_text or "").splitlines()
    out: list[str] = [
        "<html><head><style>",
        "body { font-family: Helvetica, Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #18181b; }",
        "h1 { font-size: 18pt; margin-top: 12pt; margin-bottom: 6pt; }",
        "h2 { font-size: 14pt; margin-top: 10pt; margin-bottom: 4pt; }",
        "h3 { font-size: 12pt; margin-top: 8pt; margin-bottom: 4pt; }",
        "pre { background: #f4f4f5; padding: 8pt; font-family: Courier, monospace; font-size: 9pt; }",
        "code { font-family: Courier, monospace; font-size: 9.5pt; }",
        "img { max-width: 100%; height: auto; margin: 8pt 0; }",
        "table { border-collapse: collapse; width: 100%; margin: 8pt 0; }",
        "th, td { border: 1px solid #d4d4d8; padding: 4pt 6pt; text-align: left; }",
        "</style></head><body>",
    ]
    in_code = False
    in_list = False
    code_buf: list[str] = []

    def _close_list() -> None:
        nonlocal in_list
        if in_list:
            out.append("</ul>")
            in_list = False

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

        # Temporarily protect images, then escape HTML
        placeholders: dict[str, str] = {}
        idx = 0

        def _stash_img(m: re.Match[str]) -> str:
            nonlocal idx
            key = f"__IMG_{idx}__"
            idx += 1
            placeholders[key] = _img_sub(m)
            return key

        stashed = _MD_IMAGE_RE.sub(_stash_img, text)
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
            continue

        if stripped.startswith("### "):
            _close_list()
            out.append(f"<h3>{_inline(stripped[4:])}</h3>")
        elif stripped.startswith("## "):
            _close_list()
            out.append(f"<h2>{_inline(stripped[3:])}</h2>")
        elif stripped.startswith("# "):
            _close_list()
            out.append(f"<h1>{_inline(stripped[2:])}</h1>")
        elif stripped.startswith(("- ", "* ")):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{_inline(stripped[2:])}</li>")
        else:
            _close_list()
            out.append(f"<p>{_inline(stripped)}</p>")

    if in_code and code_buf:
        out.append(f"<pre>{html.escape(chr(10).join(code_buf))}</pre>")
    _close_list()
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
    def _report_build_document(args: dict[str, Any]) -> ToolResult:
        assign_id = str(args["assign_id"]).strip()
        course_code = str(args["course_code"]).strip().upper()
        source_md_path = str(args["source_md_path"]).strip()
        output_format = str(args["output_format"]).strip().lower()
        output_name = str(args["output_name"]).strip()
        thread_id = str(args.get("thread_id", "")).strip()

        if output_format not in {"pdf", "docx"}:
            msg = f"Unsupported output_format '{output_format}'. Expected 'pdf' or 'docx'."
            return ToolResult(ok=False, summary=msg, error=msg)

        ws_dir = resolve_workspace_dir(base_data_dir, course_code, assign_id)
        try:
            src_path = resolve_jailed_path(ws_dir, source_md_path)
        except PathEscapeError as exc:
            return ToolResult(ok=False, summary=str(exc), error=str(exc))
        if not src_path.exists() or not src_path.is_file():
            msg = f"Source Markdown not found: '{source_md_path}'."
            return ToolResult(ok=False, summary=msg, error=msg)

        clean_name = Path(output_name).name
        if not clean_name.lower().endswith(f".{output_format}"):
            clean_name = f"{clean_name}.{output_format}"
        rel_out = f"deliverables/{clean_name}"
        try:
            out_path = resolve_jailed_path(ws_dir, rel_out)
        except PathEscapeError as exc:
            return ToolResult(ok=False, summary=str(exc), error=str(exc))

        prev_exists = out_path.exists() and out_path.is_file()
        prev_b64 = base64.b64encode(out_path.read_bytes()).decode("ascii") if prev_exists else ""

        md_text = src_path.read_text(encoding="utf-8", errors="replace")
        try:
            if output_format == "pdf":
                _build_pdf_report(md_text, ws_dir, out_path)
            else:
                _build_docx_report(md_text, ws_dir, out_path)
        except Exception as exc:
            msg = f"Failed to build {output_format.upper()} report: {exc}"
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
            summary=f"Built {output_format.upper()} report '{rel_out}' ({size_kb} KB).",
            data={
                "output_path": str(out_path),
                "rel_path": rel_out,
                "size_kb": size_kb,
                "format": output_format,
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
                "Compile a workspace Markdown report (including local plot PNGs) into a deliverable .pdf or .docx "
                "file under deliverables/ and register it in workspace_artifacts."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "assign_id": {"type": "string", "description": "Assignment identifier."},
                    "course_code": {"type": "string", "description": "Course code."},
                    "source_md_path": {"type": "string", "description": "Relative path to source Markdown file in workspace."},
                    "output_format": {
                        "type": "string",
                        "enum": ["pdf", "docx"],
                        "description": "Target document format.",
                    },
                    "output_name": {"type": "string", "description": "Output filename (placed in deliverables/)."},
                    "thread_id": {"type": "string", "description": "Optional thread_id."},
                },
                "required": ["assign_id", "course_code", "source_md_path", "output_format", "output_name"],
            },
            risk_tier=RiskTier.REVERSIBLE,
            badge_key="notes",
            handler=_report_build_document,
            undo_handler=_undo_report_build,
        ),
    ]
