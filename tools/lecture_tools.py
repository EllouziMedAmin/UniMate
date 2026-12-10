"""Agentic lecture note-taking and Anki flashcard tools powered by local Parakeet STT."""

from __future__ import annotations

import csv
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from core.lecture import LectureSessionManager, format_mmss
from core.memory import MemoryStore
from core.tools import RiskTier, ToolResult, ToolSpec


def _slug(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", (text or "deck").strip()).strip("_").lower()
    return s[:36] or "deck"


def build_lecture_tools(
    memory: MemoryStore,
    lecture_mgr: LectureSessionManager,
    *,
    flashcards_dir: Path,
) -> list[ToolSpec]:
    """Return the 7 agent tools for lecture capture, transcripts, bookmarks & flashcards."""
    fc_dir = Path(flashcards_dir)
    fc_dir.mkdir(parents=True, exist_ok=True)

    def _lecture_start(args: dict[str, Any]) -> ToolResult:
        try:
            info = lecture_mgr.start_lecture(
                course_code=args.get("course_code", ""),
                title=args.get("title", ""),
                audio_source=args.get("audio_source") or None,
            )
        except Exception as exc:
            return ToolResult(ok=False, summary=str(exc), error=str(exc))
        return ToolResult(
            ok=True,
            summary=(
                f"Started Parakeet lecture notes for {info['course_code']} "
                f"'{info['title']}' ({info['audio_source_label']})."
            ),
            data=info,
            undo_data={"lecture_id": info["lecture_id"], "title": info["title"]},
        )

    def _lecture_start_undo(undo_data: dict[str, Any]) -> str:
        return lecture_mgr.cancel_lecture(undo_data["lecture_id"])

    def _lecture_stop(args: dict[str, Any]) -> ToolResult:
        try:
            # Always disable automatic secondary wrap-up here because the calling AgentLoop
            # turn receives the full transcript right now and can summarize / save notes directly.
            info = lecture_mgr.stop_lecture(wrap_up=False)
        except Exception as exc:
            return ToolResult(ok=False, summary=str(exc), error=str(exc))
        excerpt = info["transcript_md"]
        if len(excerpt) > 12000:
            excerpt = excerpt[:12000] + "\n... [truncated; use course_search for full index]"
        return ToolResult(
            ok=True,
            summary=(
                f"Stopped '{info['title']}' ({info['duration_mmss']}, {info['chunk_count']} chunk(s)). "
                f"Saved to {Path(info['md_path']).name}."
            ),
            data={
                "lecture_id": info["lecture_id"],
                "course_code": info["course_code"],
                "title": info["title"],
                "duration_mmss": info["duration_mmss"],
                "chunk_count": info["chunk_count"],
                "bookmarks": info["bookmarks"],
                "md_path": info["md_path"],
                "transcript_md": excerpt,
            },
        )

    def _lecture_status(_args: dict[str, Any]) -> ToolResult:
        st = lecture_mgr.status()
        if not st.get("recording"):
            src = st["settings"]["audio_source_label"]
            return ToolResult(ok=True, summary=f"Not currently recording (configured source: {src}).", data=st)
        return ToolResult(
            ok=True,
            summary=(
                f"Recording {st['course_code']} '{st['title']}' ({st['elapsed_mmss']}, "
                f"{st['chunk_count']} chunk(s), {st['bookmark_count']} bookmark(s))."
            ),
            data=st,
        )

    def _lecture_bookmark(args: dict[str, Any]) -> ToolResult:
        note = args.get("note", "Review this part")
        try:
            bm = lecture_mgr.add_bookmark(note=note)
        except Exception as exc:
            return ToolResult(ok=False, summary=str(exc), error=str(exc))
        return ToolResult(
            ok=True,
            summary=f"Bookmarked [{bm['locator']}]: {bm['note']}.",
            data={"bookmark": bm},
        )

    def _lecture_list(args: dict[str, Any]) -> ToolResult:
        cc = args.get("course_code", "")
        limit = max(1, min(20, int(args.get("limit", 10))))
        rows = memory.list_lectures(course_code=cc, limit=limit)
        compact = [
            {
                "id": r["id"],
                "course_code": r["course_code"],
                "title": r["title"],
                "started_at": r["started_at"],
                "ended_at": r["ended_at"],
                "duration_mmss": format_mmss(r.get("duration_s", 0)),
                "chunk_count": r.get("chunk_count", 0),
                "bookmark_count": len(r.get("bookmarks", [])),
                "audio_source": r.get("audio_source", "mic"),
                "md_path": r.get("md_path", ""),
            }
            for r in rows
        ]
        return ToolResult(
            ok=True,
            summary=f"Found {len(compact)} recorded lecture(s).",
            data={"lectures": compact},
        )

    def _lecture_get_transcript(args: dict[str, Any]) -> ToolResult:
        lid = (args.get("lecture_id") or "").strip()
        cc = (args.get("course_code") or "").strip()
        row = memory.get_lecture(lid) if lid else None
        if row is None:
            rows = memory.list_lectures(course_code=cc, limit=1)
            row = rows[0] if rows else None
        if row is None:
            return ToolResult(ok=False, summary="No recorded lecture found yet.", error="No matching lecture in database.")
        body = row.get("transcript_md", "")
        if len(body) > 14000:
            body = body[:14000] + "\n... [truncated; use course_search for specific concepts]"
        return ToolResult(
            ok=True,
            summary=f"Loaded transcript for '{row['title']}' ({row['course_code']}, {row.get('chunk_count', 0)} chunk(s)).",
            data={
                "lecture_id": row["id"],
                "course_code": row["course_code"],
                "title": row["title"],
                "started_at": row["started_at"],
                "bookmarks": row.get("bookmarks", []),
                "md_path": row.get("md_path", ""),
                "transcript_md": body,
            },
        )

    def _flashcards_save(args: dict[str, Any]) -> ToolResult:
        cc = (args.get("course_code") or "GEN").strip().upper()
        deck_title = (args.get("deck_title") or f"{cc} Flashcards").strip()
        lecture_id = (args.get("lecture_id") or "").strip()
        raw_cards = args.get("cards") or []
        cleaned_cards: list[dict[str, str]] = []
        for c in raw_cards:
            if not isinstance(c, dict):
                continue
            front = str(c.get("front") or c.get("question") or "").strip()
            back = str(c.get("back") or c.get("answer") or "").strip()
            tag = str(c.get("tag") or cc.lower()).strip()
            if front and back:
                cleaned_cards.append({"front": front, "back": back, "tag": tag})
        if not cleaned_cards:
            return ToolResult(ok=False, summary="No valid flashcards provided (need front & back).", error="Empty cards array.")

        fname = f"{datetime.now().strftime('%Y-%m-%d_%H%M%S')}_{cc}_{_slug(deck_title)}.csv"
        csv_path = fc_dir / fname
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Front", "Back", "Tags"])
            for c in cleaned_cards:
                writer.writerow([c["front"], c["back"], c["tag"]])

        saved = memory.save_flashcards(
            course_code=cc,
            deck_title=deck_title,
            cards=cleaned_cards,
            lecture_id=lecture_id,
            csv_path=str(csv_path),
        )
        ids = [r["id"] for r in saved]
        return ToolResult(
            ok=True,
            summary=f"Saved {len(saved)} flashcard(s) in '{deck_title}' and exported Anki CSV ({csv_path.name}).",
            data={
                "deck_title": deck_title,
                "course_code": cc,
                "count": len(saved),
                "csv_path": str(csv_path),
                "cards": cleaned_cards,
            },
            undo_data={"card_ids": ids, "csv_path": str(csv_path), "deck_title": deck_title},
        )

    def _flashcards_save_undo(undo_data: dict[str, Any]) -> str:
        n = memory.delete_flashcards(undo_data.get("card_ids", []))
        cp = undo_data.get("csv_path", "")
        if cp:
            try:
                Path(cp).unlink(missing_ok=True)
            except OSError:
                pass
        return f"Removed {n} flashcard(s) from '{undo_data.get('deck_title', 'deck')}' and deleted Anki CSV."

    return [
        ToolSpec(
            name="lecture_start",
            description=(
                "Start manual local Parakeet TDT v3 lecture note-taking (25 European languages). "
                "ONLY call when the user explicitly asks to start recording/taking notes. Uses the audio source from Settings unless overridden."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "course_code": {"type": "string", "description": "Optional course code (e.g. CS301, DS101). Auto-inferred from active calendar event if omitted."},
                    "title": {"type": "string", "description": "Optional lecture title (e.g. 'Data Science Lecture')."},
                    "audio_source": {"type": "string", "description": "Optional override: 'mic', 'system', or 'both'. Leave empty to use Settings default."},
                },
            },
            risk_tier=RiskTier.REVERSIBLE,
            badge_key="notes",
            handler=_lecture_start,
            undo_handler=_lecture_start_undo,
        ),
        ToolSpec(
            name="lecture_stop",
            description="Stop active lecture note-taking, flush final speech, export timestamped Markdown, and return the full transcript and bookmarks for you to analyze.",
            parameters={"type": "object", "properties": {}},
            risk_tier=RiskTier.READ,
            badge_key="notes",
            handler=_lecture_stop,
        ),
        ToolSpec(
            name="lecture_status",
            description="Check whether a lecture recording is currently active and return elapsed time, chunks, bookmarks, and configured audio source.",
            parameters={"type": "object", "properties": {}},
            risk_tier=RiskTier.READ,
            badge_key="notes",
            handler=_lecture_status,
        ),
        ToolSpec(
            name="lecture_bookmark",
            description="Bookmark the current timestamp during an active lecture (e.g. a confusing concept or exam hint).",
            parameters={
                "type": "object",
                "properties": {
                    "note": {"type": "string", "description": "Short description of why this moment was bookmarked."},
                },
            },
            risk_tier=RiskTier.READ,
            badge_key="notes",
            handler=_lecture_bookmark,
        ),
        ToolSpec(
            name="lecture_list",
            description="List previously recorded lectures stored locally in SQLite.",
            parameters={
                "type": "object",
                "properties": {
                    "course_code": {"type": "string", "description": "Optional course code filter."},
                    "limit": {"type": "integer", "description": "Max lectures to return (default 10)."},
                },
            },
            risk_tier=RiskTier.READ,
            badge_key="notes",
            handler=_lecture_list,
        ),
        ToolSpec(
            name="lecture_get_transcript",
            description="Load the timestamped Markdown transcript and bookmarks for a recorded lecture (defaults to most recent) so you can summarize, extract deadlines/exam hints, answer questions, or generate flashcards.",
            parameters={
                "type": "object",
                "properties": {
                    "lecture_id": {"type": "string", "description": "Optional lecture ID from lecture_list."},
                    "course_code": {"type": "string", "description": "Optional course code to pick latest lecture for that course."},
                },
            },
            risk_tier=RiskTier.READ,
            badge_key="notes",
            handler=_lecture_get_transcript,
        ),
        ToolSpec(
            name="flashcards_save",
            description="Save a deck of study flashcards to SQLite and export an Anki-ready .csv file (supports Undo).",
            parameters={
                "type": "object",
                "properties": {
                    "course_code": {"type": "string", "description": "Course code like CS301."},
                    "deck_title": {"type": "string", "description": "Short descriptive deck name."},
                    "lecture_id": {"type": "string", "description": "Optional source lecture ID."},
                    "cards": {
                        "type": "array",
                        "description": "List of flashcard objects with front (question), back (answer), and optional tag.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "front": {"type": "string", "description": "Question or prompt side."},
                                "back": {"type": "string", "description": "Concise grounded answer side."},
                                "tag": {"type": "string", "description": "Optional tag like exam-hint or formula."},
                            },
                            "required": ["front", "back"],
                        },
                    },
                },
                "required": ["deck_title", "cards"],
            },
            risk_tier=RiskTier.REVERSIBLE,
            badge_key="notes",
            handler=_flashcards_save,
            undo_handler=_flashcards_save_undo,
        ),
    ]
