"""Grounded Outlook email drafting (cloud LLM API key + .eml/mailto) and multimodal Screen Snip tools."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import urllib.parse
import webbrowser
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Callable, Optional

from core.config import UniMateConfig
from core.desktop_io import get_foreground_window_info, get_window_title, paste_text_to_window
from core.llm import LLMMessage, LLMProvider
from core.memory import MemoryStore
from core.retrieval import hybrid_search
from core.tools import RiskTier, ToolRegistry, ToolResult, ToolSpec

log = logging.getLogger(__name__)

_EMAIL_SYSTEM_PROMPT = (
    "You are UniMate drafting a concise, polite university email from a student to a professor or TA. "
    "Use ONLY the grounded course, deadline, announcement, and slide/note citations provided. "
    "Return valid JSON with exactly two string keys: {\"subject\": \"...\", \"body\": \"...\"}. "
    "Keep the email respectful, clear, and well-structured."
)

_SNIP_SYSTEM_PROMPT = (
    "You are UniMate's multimodal study assistant analyzing a student's screen snip (slide, equation, "
    "diagram, code, or assignment prompt). Provide a clear, accurate explanation and transcribe any "
    "key formulas, definitions, or error messages visible in the image."
)


def _detect_image_mime(data: bytes, path: Path) -> Optional[str]:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    ext = path.suffix.lower()
    if ext == ".png" and len(data) > 0:
        return "image/png"
    if ext in {".jpg", ".jpeg"} and len(data) > 0:
        return "image/jpeg"
    return None


def _parse_email_json(raw_text: str, *, fallback_subject: str) -> tuple[str, str]:
    txt = (raw_text or "").strip()
    if not txt:
        return fallback_subject, ""
    try:
        parsed = json.loads(txt)
        if isinstance(parsed, dict):
            subj = str(parsed.get("subject") or fallback_subject).strip()
            body = str(parsed.get("body") or "").strip()
            if body:
                return subj, body
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", txt, re.S)
        if m:
            try:
                parsed = json.loads(m.group(0))
                if isinstance(parsed, dict):
                    subj = str(parsed.get("subject") or fallback_subject).strip()
                    body = str(parsed.get("body") or "").strip()
                    if body:
                        return subj, body
            except json.JSONDecodeError:
                pass
    return fallback_subject, txt


def _write_eml_file(emails_dir: Path, *, email_id: str, recipient: str, subject: str, body: str) -> Path:
    """Write an RFC-822 ``.eml`` draft with ``X-Unsent: 1`` so Outlook opens it in Compose mode."""
    emails_dir.mkdir(parents=True, exist_ok=True)
    eml_path = emails_dir / f"{email_id}.eml"
    msg = EmailMessage()
    msg["To"] = recipient
    msg["Subject"] = subject
    msg["X-Unsent"] = "1"
    msg.set_content(body, subtype="plain", charset="utf-8")
    eml_path.write_bytes(msg.as_bytes())
    return eml_path


def _launch_outlook_draft(eml_path: Path, *, recipient: str, subject: str, body: str) -> str:
    """Open the saved ``.eml`` draft in the local mail client (Outlook), falling back to ``mailto:``."""
    if sys.platform == "win32" and eml_path.is_file():
        try:
            os.startfile(str(eml_path))  # type: ignore[attr-defined]
            return "eml"
        except Exception as exc:
            log.warning("os.startfile(.eml) failed, falling back to mailto: %s", exc)

    params = urllib.parse.urlencode({"subject": subject, "body": body[:1400]}, quote_via=urllib.parse.quote)
    mailto = f"mailto:{urllib.parse.quote(recipient)}?{params}"
    webbrowser.open(mailto)
    return "mailto"


def build_capture_tools(
    memory: MemoryStore,
    provider: LLMProvider,
    *,
    config: Optional[UniMateConfig] = None,
    moodle: Any = None,
    emails_dir: Optional[Path] = None,
    open_outlook_fn: Optional[Callable[[Path, str, str, str], str]] = None,
    get_target_hwnd: Optional[Callable[[], int]] = None,
    paste_fn: Optional[Callable[[str, int], tuple[bool, str]]] = None,
) -> list[ToolSpec]:
    """Return ``email_draft``, ``screen_snip_analyze``, and ``paste_to_active_window`` ToolSpecs."""
    resolved_emails_dir = emails_dir or ((config.data_dir / "emails") if config is not None else Path("data/emails"))

    def _resolve_email_tier(args: dict[str, Any]) -> RiskTier:
        action = str(args.get("action") or "save_draft").strip().lower()
        return RiskTier.CONFIRM if action == "open_outlook" else RiskTier.REVERSIBLE

    def _email_preview(args: dict[str, Any]) -> tuple[str, str, str]:
        cc = str(args.get("course_code") or "").strip().upper()
        topic = str(args.get("topic") or "").strip()
        recipient = str(args.get("recipient") or "").strip() or "(course TA/professor)"
        return (
            f"Open Outlook draft for {cc or 'course'}",
            f"To: {recipient} | Topic: {topic[:140]}",
            "Open in Outlook (.eml)",
        )

    def _email_draft(args: dict[str, Any]) -> ToolResult:
        course_code = str(args.get("course_code") or "").strip().upper()
        topic = str(args.get("topic") or "").strip()
        recipient = str(args.get("recipient") or "").strip()
        action = str(args.get("action") or "save_draft").strip().lower()
        if action not in {"save_draft", "open_outlook"}:
            return ToolResult(ok=False, summary=f"Invalid action '{action}'. Use 'save_draft' or 'open_outlook'.", error="invalid_action")

        # 1. Gather grounded context from MemoryStore (+ optional Moodle announcements)
        course_info = next(
            (c for c in memory.list_courses() if str(c.get("code", "")).upper() == course_code),
            None,
        )
        if not recipient and course_info:
            recipient = str(course_info.get("ta_email") or "").strip()
        professor = str(course_info.get("professor") or "").strip() if course_info else ""
        course_name = str(course_info.get("name") or course_code).strip() if course_info else course_code

        deadlines = memory.list_deadlines(course_code=course_code, include_done=False)[:5]
        hits = hybrid_search(memory, topic or course_code, course_code=course_code, limit=4, config=config)

        announcements: list[dict[str, Any]] = []
        if moodle is not None and hasattr(moodle, "get_announcements"):
            try:
                announcements = moodle.get_announcements(course_code=course_code, limit=3) or []
            except Exception as exc:
                log.debug("Skipping Moodle announcements for email_draft: %s", exc)

        context_lines = [
            f"Course: {course_code} ({course_name})",
            f"Professor: {professor or 'Unknown'}",
            f"Recipient: {recipient or 'Course Instructor / TA'}",
            f"Topic / Request: {topic}",
        ]
        if deadlines:
            dl_str = "; ".join(f"{d['title']} (due {d['due_at']})" for d in deadlines[:3])
            context_lines.append(f"Upcoming deadlines: {dl_str}")
        if announcements:
            ann_str = "; ".join(str(a.get("subject") or a.get("title") or "") for a in announcements[:3])
            context_lines.append(f"Recent announcements: {ann_str}")
        if hits:
            context_lines.append("Grounded course citations:")
            for h in hits:
                context_lines.append(f"- {h['citation']}: {h['content'][:350]}")

        fallback_subject = f"[{course_code}] Question regarding {topic[:64]}" if course_code else f"Question regarding {topic[:64]}"
        user_prompt = "\n".join(context_lines) + "\n\nDraft the email as JSON {\"subject\": ..., \"body\": ...}."

        try:
            resp = provider.generate(
                _EMAIL_SYSTEM_PROMPT,
                [LLMMessage(role="user", content=user_prompt)],
                ToolRegistry(),
                allow_tools=False,
            )
            subject, body = _parse_email_json(resp.text, fallback_subject=fallback_subject)
        except Exception as exc:
            return ToolResult(
                ok=False,
                summary=f"Could not draft email via configured cloud LLM: {exc}",
                error=str(exc),
            )

        if not body:
            body = f"Hello {professor or 'Instructor'},\n\nI have a question regarding {topic}.\n\nBest regards,"

        saved = memory.record_email(
            recipient=recipient or f"{course_code.lower()}-ta@university.edu",
            subject=subject,
            body=body,
            status="draft",
        )
        eml_path = _write_eml_file(
            resolved_emails_dir,
            email_id=saved["id"],
            recipient=saved["recipient"],
            subject=saved["subject"],
            body=saved["body"],
        )

        launched_via = ""
        if action == "open_outlook":
            if open_outlook_fn is not None:
                launched_via = open_outlook_fn(eml_path, saved["recipient"], saved["subject"], saved["body"])
            else:
                launched_via = _launch_outlook_draft(
                    eml_path,
                    recipient=saved["recipient"],
                    subject=saved["subject"],
                    body=saved["body"],
                )

        citations = [h["citation"] for h in hits]
        summary_verb = f"Opened Outlook draft ({launched_via})" if action == "open_outlook" else "Saved email draft"
        return ToolResult(
            ok=True,
            summary=f"{summary_verb} to {saved['recipient']}: '{saved['subject']}'.",
            data={
                "email_id": saved["id"],
                "recipient": saved["recipient"],
                "subject": saved["subject"],
                "body": saved["body"],
                "eml_path": str(eml_path),
                "action": action,
                "launched_via": launched_via,
                "citations": citations,
            },
            undo_data={"email_id": saved["id"], "eml_path": str(eml_path)},
        )

    def _undo_email_draft(undo_data: dict[str, Any]) -> str:
        email_id = str(undo_data.get("email_id") or "")
        eml_path_str = str(undo_data.get("eml_path") or "")
        deleted_db = memory.delete_email(email_id) if email_id else False
        deleted_file = False
        if eml_path_str:
            p = Path(eml_path_str)
            if p.is_file():
                try:
                    p.unlink()
                    deleted_file = True
                except OSError:
                    pass
        if deleted_db or deleted_file:
            return f"Deleted email draft {email_id} and removed .eml file."
        return f"Email draft {email_id} was already removed."

    def _screen_snip_analyze(args: dict[str, Any]) -> ToolResult:
        question = str(args.get("question") or "").strip()
        image_path_str = str(args.get("image_path") or "").strip()
        if not image_path_str:
            return ToolResult(
                ok=False,
                summary="No screen snip image provided. Capture a region first or pass image_path.",
                error="missing_image",
            )

        img_path = Path(image_path_str)
        if not img_path.is_file():
            return ToolResult(
                ok=False,
                summary=f"Screen snip image not found: {img_path}",
                error="image_not_found",
            )

        try:
            img_bytes = img_path.read_bytes()
        except OSError as exc:
            return ToolResult(ok=False, summary=f"Failed to read screen snip image: {exc}", error=str(exc))

        if not img_bytes:
            return ToolResult(ok=False, summary="Screen snip image file is empty.", error="empty_image")

        mime = _detect_image_mime(img_bytes, img_path)
        if mime is None:
            return ToolResult(
                ok=False,
                summary=f"Unsupported or corrupt image format: {img_path.name}",
                error="invalid_image_format",
            )

        prompt = question or "Explain what is shown in this screenshot and transcribe any key text, equations, or code."
        try:
            resp = provider.generate(
                _SNIP_SYSTEM_PROMPT,
                [LLMMessage(role="user", content=prompt, images=[(img_bytes, mime)])],
                ToolRegistry(),
                allow_tools=False,
            )
        except Exception as exc:
            return ToolResult(
                ok=False,
                summary=f"Multimodal analysis failed: {exc}",
                error=str(exc),
            )

        explanation = (resp.text or "").strip()
        return ToolResult(
            ok=True,
            summary=f"Analyzed screen snip ({img_path.name}).",
            data={
                "image_path": str(img_path),
                "mime_type": mime,
                "question": prompt,
                "explanation": explanation,
                "provider": resp.provider_used,
                "model": resp.model_used,
            },
        )

    def _resolve_target_hwnd() -> tuple[int, str]:
        fg_hwnd, fg_title, is_self = get_foreground_window_info()
        if fg_hwnd and not is_self:
            return fg_hwnd, fg_title
        if get_target_hwnd is not None:
            saved = int(get_target_hwnd() or 0)
            if saved:
                return saved, get_window_title(saved) or "last active window"
        return 0, ""

    def _paste_preview(args: dict[str, Any]) -> tuple[str, str, str]:
        txt = str(args.get("text") or "").strip()
        hint = str(args.get("target_hint") or "").strip()
        _hwnd, title = _resolve_target_hwnd()
        target_label = hint or title or "active external app"
        snippet = txt[:140] + ("..." if len(txt) > 140 else "")
        return (
            f"Paste text into {target_label}",
            snippet,
            "Paste into App",
        )

    def _paste_to_active_window(args: dict[str, Any]) -> ToolResult:
        text = str(args.get("text") or "")
        if not text.strip():
            return ToolResult(ok=False, summary="Provide non-empty 'text' to paste.", error="empty_text")
        hwnd, _title = _resolve_target_hwnd()
        runner = paste_fn or (lambda t, h: paste_text_to_window(t, target_hwnd=h, restore_clipboard=True))
        ok, info = runner(text, hwnd)
        if not ok:
            return ToolResult(ok=False, summary=info, error="paste_failed")
        return ToolResult(
            ok=True,
            summary=f"Pasted {len(text)} character(s) into {info}.",
            data={"target_window": info, "char_count": len(text)},
        )

    return [
        ToolSpec(
            name="email_draft",
            description=(
                "Draft a grounded email to a professor or TA using course slides, deadlines, and announcements, "
                "save it to SQLite + .eml (REVERSIBLE with Undo), or open it in local Outlook (CONFIRM)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "course_code": {"type": "string", "description": "Course code, e.g. DS202"},
                    "topic": {"type": "string", "description": "Email topic or question (e.g. Slide 14 bias-variance)"},
                    "recipient": {"type": "string", "description": "Optional recipient email; defaults to course TA email"},
                    "action": {
                        "type": "string",
                        "enum": ["save_draft", "open_outlook"],
                        "description": "'save_draft' saves to DB + .eml (REVERSIBLE); 'open_outlook' launches Outlook (CONFIRM).",
                    },
                },
                "required": ["course_code", "topic"],
            },
            risk_tier=RiskTier.REVERSIBLE,
            risk_tier_resolver=_resolve_email_tier,
            badge_key="email",
            handler=_email_draft,
            undo_handler=_undo_email_draft,
            preview_builder=_email_preview,
        ),
        ToolSpec(
            name="screen_snip_analyze",
            description="Analyze a captured screen snip PNG image with the multimodal LLM and return a grounded explanation/transcript.",
            parameters={
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "Student's question about the captured screen region"},
                    "image_path": {"type": "string", "description": "Path to the captured PNG screenshot"},
                },
                "required": [],
            },
            risk_tier=RiskTier.READ,
            badge_key="snip",
            handler=_screen_snip_analyze,
        ),
        ToolSpec(
            name="paste_to_active_window",
            description=(
                "Paste a drafted email reply, rewrite, or form response directly into the user's active external "
                "application/browser input field (CONFIRM-gated so the user can click their Reply/input box and "
                "approve before pasting). Pass ONLY the clean ready-to-send plain text in 'text' (no intro chatter "
                "or markdown fences)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Exact text to paste into the active app/form field."},
                    "target_hint": {"type": "string", "description": "Optional label of the target app or form field."},
                },
                "required": ["text"],
            },
            risk_tier=RiskTier.CONFIRM,
            badge_key="notes",
            handler=_paste_to_active_window,
            preview_builder=_paste_preview,
        ),
    ]
