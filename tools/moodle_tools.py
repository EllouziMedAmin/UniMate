"""Real Moodle Mobile WebService & local PDF/document reader tools for UniMate."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from core.memory import MemoryStore
from core.moodle import MoodleService, extract_document_pages
from core.tools import RiskTier, ToolResult, ToolSpec


def build_moodle_tools(memory: MemoryStore, moodle: MoodleService) -> list[ToolSpec]:
    """Return 11 real Moodle WS & PyMuPDF document tools (draft upload gated by CONFIRM)."""

    def _moodle_status(_args: dict[str, Any]) -> ToolResult:
        st = moodle.status_summary()
        if not st["configured"]:
            return ToolResult(
                ok=True,
                summary="Moodle is not connected yet. Set MOODLE_URL and MOODLE_TOKEN in Settings or .env.",
                data=st,
            )
        return ToolResult(
            ok=True,
            summary=(
                f"Moodle connected ({st['site_name'] or st['moodle_url']}): "
                f"{st['synced_courses']} course(s), {st['open_deadlines']} open deadline(s), "
                f"{st['materials_downloaded']}/{st['materials_cataloged']} file(s) downloaded."
            ),
            data=st,
        )

    def _moodle_sync(args: dict[str, Any]) -> ToolResult:
        download_files = bool(args.get("download_files", False))
        course_key = (args.get("course_code") or args.get("course_id") or "").strip()
        sync_calendar = bool(args.get("sync_calendar", True))
        try:
            res = moodle.sync(
                download_files=download_files,
                index_catalog=True,
                sync_calendar=sync_calendar,
                course_key=course_key,
            )
        except Exception as exc:
            return ToolResult(ok=False, summary=f"Moodle sync failed: {exc}", error=str(exc))
        return ToolResult(
            ok=True,
            summary=(
                f"Synced {res['active_courses']} active course(s) (of {res['enrolled_courses']}), "
                f"{res['synced_assignments']} assignment(s), {res['synced_calendar_events']} calendar event(s), "
                f"{res['cataloged']} file(s) cataloged"
                + (f", {res['downloaded']} downloaded ({res['indexed_chunks']} FTS5 page chunks)." if download_files else ".")
            ),
            data=res,
        )

    def _moodle_list_courses(args: dict[str, Any]) -> ToolResult:
        active_only = bool(args.get("active_only", True))
        rows = memory.list_courses(active_only=active_only)
        items = [
            {
                "code": r["code"],
                "name": r["name"],
                "moodle_id": r.get("moodle_id", ""),
                "is_inprogress": bool(r.get("is_inprogress", 1)),
                "source": r.get("source", "demo"),
                "url": r.get("url", ""),
                "last_synced_at": r.get("last_synced_at", ""),
            }
            for r in rows
        ]
        return ToolResult(
            ok=True,
            summary=f"Found {len(items)} {'active ' if active_only else ''}course(s) in local cache.",
            data={"courses": items, "moodle_configured": moodle.is_configured},
        )

    def _moodle_list_deadlines(args: dict[str, Any]) -> ToolResult:
        cc = (args.get("course_code") or "").strip()
        include_done = bool(args.get("include_done", False))
        if bool(args.get("sync_first", False)) and moodle.is_configured:
            try:
                moodle.sync(download_files=False, index_catalog=False, sync_calendar=False)
            except Exception as exc:
                return ToolResult(ok=False, summary=f"Moodle sync failed: {exc}", error=str(exc))

        rows = memory.list_deadlines(course_code=cc, include_done=include_done)
        courses = {c["code"]: c for c in memory.list_courses()}
        enriched = [
            {
                "id": r["id"],
                "moodle_assign_id": r.get("moodle_assign_id", ""),
                "course_code": r["course_code"],
                "course_name": courses.get(r["course_code"], {}).get("name", ""),
                "title": r["title"],
                "due_at": r["due_at"],
                "status": r["status"],
                "submission_status": r.get("submission_status", ""),
                "max_grade": r.get("max_grade", ""),
                "source": r.get("source", ""),
                "notes": (r.get("notes") or "")[:400],
            }
            for r in rows
        ]
        label = f" for {cc}" if cc else ""
        return ToolResult(
            ok=True,
            summary=f"Found {len(enriched)} deadline(s){label}.",
            data={"deadlines": enriched, "moodle_configured": moodle.is_configured},
        )

    def _moodle_get_assignment_details(args: dict[str, Any]) -> ToolResult:
        aid = str(args["assign_id"]).strip()
        try:
            details = moodle.get_assignment_details(aid)
        except Exception as exc:
            return ToolResult(ok=False, summary=f"Could not read assignment status: {exc}", error=str(exc))
        # Merge cached assignment description/due date if stored
        cached = memory.get_deadline(aid if aid.startswith("mdl_a_") else f"mdl_a_{aid}")
        if cached:
            details["title"] = cached["title"]
            details["course_code"] = cached["course_code"]
            details["due_at"] = cached["due_at"]
            details["description"] = cached.get("notes", "")
            details["max_grade"] = cached.get("max_grade", "")
        return ToolResult(
            ok=True,
            summary=f"Assignment {details['moodle_assign_id']}: status={details['submission_status']}, grading={details['grading_status'] or 'n/a'}.",
            data=details,
        )

    def _moodle_list_materials(args: dict[str, Any]) -> ToolResult:
        cc = (args.get("course_code") or "").strip()
        rows = memory.list_materials(course_code=cc)
        items = [
            {
                "material_id": r["id"],
                "course_code": r["course_code"],
                "section": r.get("section_name") or r.get("slide_ref") or "General",
                "module": r.get("module_name") or r.get("title") or "",
                "filename": r["filename"],
                "file_size_kb": round(int(r.get("file_size") or 0) / 1024, 1) if r.get("file_size") else 0,
                "is_cached": bool(r.get("is_cached")),
                "indexed_in_search": bool(r.get("indexed")),
                "local_path": r.get("local_path", ""),
            }
            for r in rows
        ]
        label = f" for {cc}" if cc else ""
        return ToolResult(
            ok=True,
            summary=f"Found {len(items)} course material(s){label}.",
            data={"materials": items},
        )

    def _moodle_download_material(args: dict[str, Any]) -> ToolResult:
        mid = (args.get("material_id") or "").strip()
        course_key = (args.get("course_code") or "").strip()
        if not mid and not course_key:
            return ToolResult(
                ok=False,
                summary="Provide either material_id (single file) or course_code (all files in a course).",
                error="Missing material_id or course_code.",
            )
        try:
            if mid:
                row, chunks = moodle.download_single_material(mid)
                return ToolResult(
                    ok=True,
                    summary=f"Downloaded '{row['filename']}' and indexed {chunks} page/chunk(s) into FTS5 search.",
                    data={
                        "material_id": row["id"],
                        "filename": row["filename"],
                        "course_code": row["course_code"],
                        "local_path": row["local_path"],
                        "indexed_chunks": chunks,
                    },
                )
            stats = moodle.sync_course_materials(course_key, download_files=True)
            return ToolResult(
                ok=True,
                summary=(
                    f"Synced files for '{course_key}': {stats['downloaded']} downloaded, "
                    f"{stats['indexed_chunks']} FTS5 chunk(s) indexed, {stats['skipped_large']} skipped (>50MB)."
                ),
                data=stats,
            )
        except Exception as exc:
            return ToolResult(ok=False, summary=f"Download failed: {exc}", error=str(exc))

    def _moodle_get_announcements(args: dict[str, Any]) -> ToolResult:
        course_key = str(args["course_code"]).strip()
        limit = max(1, min(15, int(args.get("limit", 5))))
        try:
            posts = moodle.get_course_announcements(course_key, limit=limit)
        except Exception as exc:
            return ToolResult(ok=False, summary=f"Could not fetch announcements: {exc}", error=str(exc))
        return ToolResult(
            ok=True,
            summary=f"Fetched {len(posts)} announcement(s) for '{course_key}'.",
            data={"course": course_key, "announcements": posts},
        )

    def _moodle_get_grades(args: dict[str, Any]) -> ToolResult:
        course_key = str(args["course_code"]).strip()
        try:
            items = moodle.get_course_grades(course_key)
        except Exception as exc:
            return ToolResult(ok=False, summary=f"Could not fetch grades: {exc}", error=str(exc))
        return ToolResult(
            ok=True,
            summary=f"Fetched {len(items)} grade item(s) for '{course_key}'.",
            data={"course": course_key, "grades": items},
        )

    def _document_read_pages(args: dict[str, Any]) -> ToolResult:
        file_path_str = (args.get("file_path") or "").strip()
        material_id = (args.get("material_id") or "").strip()
        start_page = max(1, int(args.get("start_page", 1)))
        max_pages = max(1, min(20, int(args.get("max_pages", 6))))
        display_name = ""

        if material_id and not file_path_str:
            rec = memory.get_material_by_id(material_id)
            if rec is None:
                return ToolResult(ok=False, summary=f"Material '{material_id}' not found.", error="Not found.")
            file_path_str = rec.get("local_path") or ""
            display_name = rec.get("filename") or ""
            if not file_path_str or not Path(file_path_str).is_file():
                return ToolResult(
                    ok=False,
                    summary=f"'{display_name or material_id}' is not downloaded yet. Call moodle_download_material first.",
                    error="File not cached locally.",
                )

        if not file_path_str:
            return ToolResult(ok=False, summary="Provide file_path or material_id.", error="Missing target.")

        target = Path(file_path_str).expanduser()
        if not target.is_file():
            return ToolResult(ok=False, summary=f"File not found: {target}", error="FileNotFoundError")

        try:
            pages, total = extract_document_pages(
                target,
                filename=display_name or target.name,
                start_page=start_page,
                max_pages=max_pages,
                max_chars=18_000,
            )
        except Exception as exc:
            return ToolResult(ok=False, summary=f"Could not read document: {exc}", error=str(exc))

        if not pages:
            return ToolResult(
                ok=True,
                summary=f"'{display_name or target.name}' has no extractable text in pages {start_page}-{start_page + max_pages - 1} (may be scanned images).",
                data={"filename": display_name or target.name, "total_pages": total, "pages": []},
            )
        return ToolResult(
            ok=True,
            summary=f"Read {len(pages)} page(s)/section(s) of '{display_name or target.name}' (total {total}).",
            data={
                "filename": display_name or target.name,
                "file_path": str(target),
                "file_size_kb": round(target.stat().st_size / 1024, 1),
                "total_pages": total,
                "pages": [{"locator": loc, "text": txt} for loc, txt in pages],
            },
        )

    def _moodle_submit_draft(args: dict[str, Any]) -> ToolResult:
        try:
            res = moodle.submit_assignment_draft(
                assign_id=str(args["assign_id"]),
                file_path=str(args["file_path"]),
            )
        except Exception as exc:
            return ToolResult(ok=False, summary=f"Moodle draft upload failed: {exc}", error=str(exc))
        return ToolResult(
            ok=True,
            summary=f"Uploaded '{res['filename']}' as a Moodle DRAFT for assignment {res['moodle_assign_id']} (not finalized for grading).",
            data=res,
        )

    def _moodle_submit_preview(args: dict[str, Any]) -> tuple[str, str, str]:
        fp = Path(str(args.get("file_path", ""))).expanduser()
        if fp.is_file():
            size_txt = f"{round(fp.stat().st_size / 1024, 1)} KB"
        else:
            size_txt = "FILE NOT FOUND ON DISK"
        title_str = args.get("assignment_title") or f"Assignment #{args.get('assign_id', '?')}"
        cc = (args.get("course_code") or "").upper()
        header = f"Upload Moodle DRAFT ({cc})" if cc else "Upload Moodle DRAFT"
        summary = f"{title_str} (id={args.get('assign_id')})\nFile: {fp.name} ({size_txt})\nSaved as draft only (not locked)."
        return header, summary, "Upload Draft"

    return [
        ToolSpec(
            name="moodle_status",
            description="Check Moodle connection status, URL, last sync time, and cached course/assignment/file counts.",
            parameters={"type": "object", "properties": {}},
            risk_tier=RiskTier.READ,
            badge_key="moodle",
            handler=_moodle_status,
        ),
        ToolSpec(
            name="moodle_sync",
            description="Sync enrolled Moodle courses (auto-detecting active semester), assignments/deadlines, upcoming Moodle calendar events, and file catalog via Moodle Mobile API. Set download_files=true to also download and FTS5-index PDFs/notebooks.",
            parameters={
                "type": "object",
                "properties": {
                    "download_files": {"type": "boolean", "description": "If true, download files <=50MB and index text into SQLite FTS5 (default false for fast sync)."},
                    "course_code": {"type": "string", "description": "Optional course shortname or numeric Moodle ID to restrict file sync."},
                    "sync_calendar": {"type": "boolean", "description": "Also sync upcoming Moodle calendar events (default true)."},
                },
            },
            risk_tier=RiskTier.READ,
            badge_key="moodle",
            handler=_moodle_sync,
        ),
        ToolSpec(
            name="moodle_list_courses",
            description="List enrolled Moodle courses from local cache (active semester by default).",
            parameters={
                "type": "object",
                "properties": {
                    "active_only": {"type": "boolean", "description": "Only return active/in-progress semester courses (default true)."},
                },
            },
            risk_tier=RiskTier.READ,
            badge_key="moodle",
            handler=_moodle_list_courses,
        ),
        ToolSpec(
            name="moodle_list_deadlines",
            description="List upcoming Moodle assignments and tracked deadlines with their IDs, due dates, submission status, and description snippets.",
            parameters={
                "type": "object",
                "properties": {
                    "course_code": {"type": "string", "description": "Optional course code filter."},
                    "include_done": {"type": "boolean", "description": "Include completed/submitted deadlines if true."},
                    "sync_first": {"type": "boolean", "description": "Refresh live from Moodle API before listing if true."},
                },
            },
            risk_tier=RiskTier.READ,
            badge_key="moodle",
            handler=_moodle_list_deadlines,
        ),
        ToolSpec(
            name="moodle_get_assignment_details",
            description="Fetch live Moodle submission status (new/draft/submitted, locked, uploaded files, grade) and full spec for a Moodle assignment ID.",
            parameters={
                "type": "object",
                "properties": {
                    "assign_id": {"type": "string", "description": "Numeric Moodle assignment ID (or mdl_a_<id>) from moodle_list_deadlines."},
                },
                "required": ["assign_id"],
            },
            risk_tier=RiskTier.READ,
            badge_key="moodle",
            handler=_moodle_get_assignment_details,
        ),
        ToolSpec(
            name="moodle_list_materials",
            description="List synced Moodle course slides, PDFs, notebooks, and files with section names, download status, and material_id.",
            parameters={
                "type": "object",
                "properties": {
                    "course_code": {"type": "string", "description": "Optional course code filter."},
                },
            },
            risk_tier=RiskTier.READ,
            badge_key="moodle",
            handler=_moodle_list_materials,
        ),
        ToolSpec(
            name="moodle_download_material",
            description="Download one Moodle file (by material_id) or all files for a course (by course_code) via Moodle token and index every PDF page / notebook cell into SQLite FTS5.",
            parameters={
                "type": "object",
                "properties": {
                    "material_id": {"type": "string", "description": "Specific material_id from moodle_list_materials."},
                    "course_code": {"type": "string", "description": "Course shortname or numeric Moodle ID to download all files <=50MB."},
                },
            },
            risk_tier=RiskTier.READ,
            badge_key="moodle",
            handler=_moodle_download_material,
        ),
        ToolSpec(
            name="moodle_get_announcements",
            description="Fetch recent professor forum announcements for a Moodle course.",
            parameters={
                "type": "object",
                "properties": {
                    "course_code": {"type": "string", "description": "Course shortname, name substring, or numeric Moodle ID."},
                    "limit": {"type": "integer", "description": "Maximum announcements to return (default 5)."},
                },
                "required": ["course_code"],
            },
            risk_tier=RiskTier.READ,
            badge_key="moodle",
            handler=_moodle_get_announcements,
        ),
        ToolSpec(
            name="moodle_get_grades",
            description="Fetch student grade items, percentages, weights, and instructor feedback for a Moodle course.",
            parameters={
                "type": "object",
                "properties": {
                    "course_code": {"type": "string", "description": "Course shortname, name substring, or numeric Moodle ID."},
                },
                "required": ["course_code"],
            },
            risk_tier=RiskTier.READ,
            badge_key="moodle",
            handler=_moodle_get_grades,
        ),
        ToolSpec(
            name="document_read_pages",
            description="Extract and read actual text pages from a downloaded Moodle file (by material_id) or any local PDF / Jupyter notebook / text / code file (by file_path). Use this for real rubric pre-flight checks, reading assignment specs, or explaining exercises.",
            parameters={
                "type": "object",
                "properties": {
                    "material_id": {"type": "string", "description": "Optional material_id of a downloaded Moodle file."},
                    "file_path": {"type": "string", "description": "Optional absolute local path to a PDF, .ipynb, .md, .txt, or code file."},
                    "start_page": {"type": "integer", "description": "1-based starting page/cell number (default 1)."},
                    "max_pages": {"type": "integer", "description": "Max pages/cells to read in one call (1-20, default 6)."},
                },
            },
            risk_tier=RiskTier.READ,
            badge_key="search",
            handler=_document_read_pages,
        ),
        ToolSpec(
            name="moodle_submit_draft",
            description="Upload a real local file to a Moodle assignment as an unlocked DRAFT submission (webservice/upload.php + mod_assign_save_submission). ALWAYS pauses for explicit user approval first. Inspect the file with document_read_pages before proposing upload when checking against a rubric.",
            parameters={
                "type": "object",
                "properties": {
                    "assign_id": {"type": "string", "description": "Numeric Moodle assignment ID from moodle_list_deadlines."},
                    "file_path": {"type": "string", "description": "Absolute local file path on disk to upload."},
                    "course_code": {"type": "string", "description": "Optional course code for the approval card."},
                    "assignment_title": {"type": "string", "description": "Optional assignment name for the approval card."},
                },
                "required": ["assign_id", "file_path"],
            },
            risk_tier=RiskTier.CONFIRM,
            badge_key="moodle",
            handler=_moodle_submit_draft,
            preview_builder=_moodle_submit_preview,
        ),
    ]
