"""Local-first SQLite memory store for UniMate (with FTS5 course/note search)."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import struct
import threading
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger(__name__)

VECTOR_DIM = 768


def _serialize_f32(vec: list[float]) -> bytes:
    return struct.pack(f"{len(vec)}f", *(float(x) for x in vec))


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _sanitize_fts_query(raw: str) -> str:
    """Quote tokens safely for SQLite FTS5 syntax (prevents punctuation parse errors)."""
    tokens = re.findall(r"[A-Za-z0-9_À-ÖØ-öø-ÿ]{2,}", raw or "")
    if not tokens:
        return ""
    unique = list(dict.fromkeys(t.lower() for t in tokens))
    return " OR ".join(f'"{t}"*' for t in unique[:12])


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS courses (
    code        TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    professor   TEXT NOT NULL DEFAULT '',
    ta_email    TEXT NOT NULL DEFAULT '',
    moodle_id   TEXT NOT NULL DEFAULT '',
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS deadlines (
    id          TEXT PRIMARY KEY,
    course_code TEXT NOT NULL,
    title       TEXT NOT NULL,
    due_at      TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'open',
    source      TEXT NOT NULL DEFAULT 'moodle',
    notes       TEXT NOT NULL DEFAULT '',
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS course_materials (
    id          TEXT PRIMARY KEY,
    course_code TEXT NOT NULL,
    title       TEXT NOT NULL,
    filename    TEXT NOT NULL,
    slide_ref   TEXT NOT NULL DEFAULT '',
    summary     TEXT NOT NULL DEFAULT '',
    url         TEXT NOT NULL DEFAULT '',
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS calendar_events (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    course_code TEXT NOT NULL DEFAULT '',
    start_at    TEXT NOT NULL,
    end_at      TEXT NOT NULL,
    location    TEXT NOT NULL DEFAULT '',
    notes       TEXT NOT NULL DEFAULT '',
    source      TEXT NOT NULL DEFAULT 'local',
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS notes (
    id          TEXT PRIMARY KEY,
    course_code TEXT NOT NULL DEFAULT '',
    title       TEXT NOT NULL,
    content_md  TEXT NOT NULL,
    tags        TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS lectures (
    id            TEXT PRIMARY KEY,
    course_code   TEXT NOT NULL,
    title         TEXT NOT NULL,
    started_at    TEXT NOT NULL,
    ended_at      TEXT NOT NULL DEFAULT '',
    transcript_md TEXT NOT NULL DEFAULT '',
    summary_md    TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    source_type TEXT NOT NULL,
    source_id   TEXT NOT NULL,
    course_code TEXT NOT NULL DEFAULT '',
    title       TEXT NOT NULL DEFAULT '',
    locator     TEXT NOT NULL DEFAULT '',
    content     TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    course_code,
    title,
    locator,
    content,
    content='chunks',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, course_code, title, locator, content)
    VALUES (new.id, new.course_code, new.title, new.locator, new.content);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, course_code, title, locator, content)
    VALUES ('delete', old.id, old.course_code, old.title, old.locator, old.content);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, course_code, title, locator, content)
    VALUES ('delete', old.id, old.course_code, old.title, old.locator, old.content);
    INSERT INTO chunks_fts(rowid, course_code, title, locator, content)
    VALUES (new.id, new.course_code, new.title, new.locator, new.content);
END;

CREATE TABLE IF NOT EXISTS emails (
    id          TEXT PRIMARY KEY,
    recipient   TEXT NOT NULL,
    subject     TEXT NOT NULL,
    body        TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'draft',
    sent_at     TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS submissions (
    id                TEXT PRIMARY KEY,
    thread_id         TEXT NOT NULL DEFAULT '',
    course_code       TEXT NOT NULL,
    assignment_title  TEXT NOT NULL,
    filename          TEXT NOT NULL,
    file_size_kb      INTEGER NOT NULL DEFAULT 0,
    rubric_json       TEXT NOT NULL DEFAULT '[]',
    policy_warning    TEXT NOT NULL DEFAULT '',
    style_report_json TEXT NOT NULL DEFAULT '{}',
    status            TEXT NOT NULL DEFAULT 'draft_ready',
    submitted_at      TEXT NOT NULL DEFAULT '',
    created_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS approvals (
    id                 TEXT PRIMARY KEY,
    run_id             TEXT NOT NULL,
    thread_id          TEXT NOT NULL DEFAULT '',
    tool_name          TEXT NOT NULL,
    badge_key          TEXT NOT NULL DEFAULT 'search',
    risk_tier          TEXT NOT NULL DEFAULT 'confirm',
    title              TEXT NOT NULL,
    summary            TEXT NOT NULL,
    args_json          TEXT NOT NULL,
    approve_label      TEXT NOT NULL DEFAULT 'Approve',
    status             TEXT NOT NULL DEFAULT 'pending',
    resolution_summary TEXT NOT NULL DEFAULT '',
    created_at         TEXT NOT NULL,
    resolved_at        TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS audit_log (
    id          TEXT PRIMARY KEY,
    run_id      TEXT NOT NULL,
    approval_id TEXT NOT NULL DEFAULT '',
    tool_name   TEXT NOT NULL,
    risk_tier   TEXT NOT NULL,
    status      TEXT NOT NULL,
    args_json   TEXT NOT NULL,
    result_json TEXT NOT NULL DEFAULT '{}',
    undo_json   TEXT NOT NULL DEFAULT '',
    undone      INTEGER NOT NULL DEFAULT 0,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      TEXT NOT NULL DEFAULT '',
    thread_id   TEXT NOT NULL DEFAULT 'default',
    role        TEXT NOT NULL,
    content     TEXT NOT NULL,
    meta_json   TEXT NOT NULL DEFAULT '{}',
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL DEFAULT 'New conversation',
    theme       TEXT NOT NULL DEFAULT 'General',
    pinned      INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS user_memories (
    id          TEXT PRIMARY KEY,
    category    TEXT NOT NULL DEFAULT 'facts',
    mem_key     TEXT NOT NULL,
    mem_value   TEXT NOT NULL,
    source      TEXT NOT NULL DEFAULT 'agent',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    UNIQUE(category, mem_key)
);

CREATE TABLE IF NOT EXISTS preferences (
    key         TEXT PRIMARY KEY,
    value_json  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS flashcards (
    id          TEXT PRIMARY KEY,
    course_code TEXT NOT NULL DEFAULT '',
    lecture_id  TEXT NOT NULL DEFAULT '',
    deck_title  TEXT NOT NULL,
    front       TEXT NOT NULL,
    back        TEXT NOT NULL,
    tag         TEXT NOT NULL DEFAULT '',
    csv_path    TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS workspace_artifacts (
    id          TEXT PRIMARY KEY,
    thread_id   TEXT NOT NULL DEFAULT '',
    assign_id   TEXT NOT NULL,
    course_code TEXT NOT NULL,
    rel_path    TEXT NOT NULL,
    abs_path    TEXT NOT NULL,
    sha256      TEXT NOT NULL DEFAULT '',
    produced_by TEXT NOT NULL DEFAULT 'agent',
    status      TEXT NOT NULL DEFAULT 'draft',
    updated_at  TEXT NOT NULL
);
"""


class MemoryStore:
    """Thread-safe SQLite repository powering UniMate's local memory & audit trail."""

    def __init__(self, db_path: Path | str, *, enable_vec: bool = True):
        self.db_path = Path(db_path)
        self._is_memory = str(db_path) == ":memory:"
        if not self._is_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self.vec_enabled: bool = False
        self.vec_error: str = ""
        with self._lock:
            if not self._is_memory:
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(SCHEMA_SQL)
            self._migrate_schema()
            if enable_vec:
                self._init_vec_extension()
            self._conn.commit()

    def _init_vec_extension(self) -> None:
        """Load sqlite-vec extension and initialize chunks_vec virtual table when available."""
        try:
            import sqlite_vec  # type: ignore[import-untyped]

            self._conn.enable_load_extension(True)
            try:
                sqlite_vec.load(self._conn)
            finally:
                self._conn.enable_load_extension(False)
            self._conn.execute(
                f"""
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(
                    chunk_id INTEGER PRIMARY KEY,
                    embedding float[{VECTOR_DIM}] distance_metric=cosine
                )
                """
            )
            self.vec_enabled = True
            self.vec_error = ""
        except Exception as exc:
            self.vec_enabled = False
            self.vec_error = str(exc)
            log.warning("sqlite-vec unavailable; falling back to FTS5-only search: %s", exc)

    def _delete_chunk_vecs_for_source(self, source_type: str, source_id: str) -> None:
        """Remove chunks_vec rows matching a (source_type, source_id) before deleting chunks."""
        if not self.vec_enabled:
            return
        rows = self._conn.execute(
            "SELECT id FROM chunks WHERE source_type = ? AND source_id = ?",
            (source_type, source_id),
        ).fetchall()
        ids = [int(r["id"]) for r in rows]
        if not ids:
            return
        ph = ",".join("?" for _ in ids)
        self._conn.execute(f"DELETE FROM chunks_vec WHERE chunk_id IN ({ph})", tuple(ids))

    def _migrate_schema(self) -> None:
        table_migrations: dict[str, tuple[tuple[str, str], ...]] = {
            "lectures": (
                ("audio_source", "TEXT NOT NULL DEFAULT 'mic'"),
                ("duration_s", "INTEGER NOT NULL DEFAULT 0"),
                ("chunk_count", "INTEGER NOT NULL DEFAULT 0"),
                ("signals_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("bookmarks_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("md_path", "TEXT NOT NULL DEFAULT ''"),
            ),
            "courses": (
                ("url", "TEXT NOT NULL DEFAULT ''"),
                ("is_inprogress", "INTEGER NOT NULL DEFAULT 1"),
                ("enddate", "INTEGER NOT NULL DEFAULT 0"),
                ("last_synced_at", "TEXT NOT NULL DEFAULT ''"),
                ("source", "TEXT NOT NULL DEFAULT 'moodle'"),
            ),
            "deadlines": (
                ("moodle_assign_id", "TEXT NOT NULL DEFAULT ''"),
                ("moodle_course_id", "TEXT NOT NULL DEFAULT ''"),
                ("submission_status", "TEXT NOT NULL DEFAULT ''"),
                ("max_grade", "TEXT NOT NULL DEFAULT ''"),
            ),
            "course_materials": (
                ("moodle_course_id", "TEXT NOT NULL DEFAULT ''"),
                ("section_name", "TEXT NOT NULL DEFAULT 'General'"),
                ("module_name", "TEXT NOT NULL DEFAULT ''"),
                ("local_path", "TEXT NOT NULL DEFAULT ''"),
                ("sha256", "TEXT NOT NULL DEFAULT ''"),
                ("file_size", "INTEGER NOT NULL DEFAULT 0"),
                ("timemodified", "INTEGER NOT NULL DEFAULT 0"),
                ("is_cached", "INTEGER NOT NULL DEFAULT 0"),
                ("indexed", "INTEGER NOT NULL DEFAULT 0"),
            ),
            "submissions": (
                ("thread_id", "TEXT NOT NULL DEFAULT ''"),
                ("policy_warning", "TEXT NOT NULL DEFAULT ''"),
                ("style_report_json", "TEXT NOT NULL DEFAULT '{}'"),
            ),
            "approvals": (
                ("thread_id", "TEXT NOT NULL DEFAULT ''"),
            ),
            "messages": (
                ("thread_id", "TEXT NOT NULL DEFAULT 'default'"),
            ),
        }
        for table, specs in table_migrations.items():
            cols = {r[1] for r in self._conn.execute(f"PRAGMA table_info({table})").fetchall()}
            for col, ddl in specs:
                if col not in cols:
                    self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")
        self._conn.execute(
            "INSERT OR IGNORE INTO preferences(key, value_json, updated_at) VALUES (?, ?, ?)",
            ("assist_mode", json.dumps("do_then_teach"), _now_iso()),
        )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _rows(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._conn.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]

    def _one(self, sql: str, params: tuple[Any, ...] = ()) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
            return dict(row) if row is not None else None

    # -- Courses, Deadlines & Materials --------------------------------------
    def list_courses(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        if active_only:
            return self._rows("SELECT * FROM courses WHERE is_inprogress = 1 ORDER BY code ASC")
        return self._rows("SELECT * FROM courses ORDER BY is_inprogress DESC, code ASC")

    def get_course_by_moodle_id_or_code(self, key: str) -> Optional[dict[str, Any]]:
        q = (key or "").strip()
        if not q:
            return None
        row = self._one("SELECT * FROM courses WHERE moodle_id = ? OR UPPER(code) = UPPER(?) LIMIT 1", (q, q))
        if row is not None:
            return row
        return self._one("SELECT * FROM courses WHERE LOWER(name) LIKE ? OR LOWER(code) LIKE ? LIMIT 1", (f"%{q.lower()}%", f"%{q.lower()}%"))

    def upsert_moodle_course(
        self,
        *,
        moodle_id: str,
        code: str,
        name: str,
        url: str = "",
        is_inprogress: bool = True,
        enddate: int = 0,
    ) -> dict[str, Any]:
        ts = _now_iso()
        mid = str(moodle_id).strip()
        clean_code = (code or f"COURSE-{mid}").strip()
        with self._lock:
            existing = self._one("SELECT * FROM courses WHERE moodle_id = ?", (mid,))
            if existing is not None:
                self._conn.execute(
                    "UPDATE courses SET name=?, url=?, is_inprogress=?, enddate=?, source='moodle', updated_at=? WHERE moodle_id=?",
                    (name.strip(), url, 1 if is_inprogress else 0, int(enddate or 0), ts, mid),
                )
                code_pk = existing["code"]
            else:
                # Ensure unique primary key `code` even if two semesters share shortname.
                clash = self._one("SELECT code FROM courses WHERE code = ?", (clean_code,))
                code_pk = f"{clean_code} ({mid})" if clash is not None else clean_code
                self._conn.execute(
                    """
                    INSERT INTO courses(code, name, professor, ta_email, moodle_id, url, is_inprogress, enddate, last_synced_at, source, updated_at)
                    VALUES (?, ?, '', '', ?, ?, ?, ?, '', 'moodle', ?)
                    """,
                    (code_pk, name.strip(), mid, url, 1 if is_inprogress else 0, int(enddate or 0), ts),
                )
            self._conn.commit()
            row = self._one("SELECT * FROM courses WHERE code = ?", (code_pk,))
            assert row is not None
            return row

    def mark_inactive_moodle_courses(self, active_moodle_ids: set[str]) -> None:
        with self._lock:
            if active_moodle_ids:
                ph = ",".join("?" for _ in active_moodle_ids)
                self._conn.execute(
                    f"UPDATE courses SET is_inprogress = 0 WHERE source = 'moodle' AND moodle_id NOT IN ({ph})",
                    list(active_moodle_ids),
                )
            else:
                self._conn.execute("UPDATE courses SET is_inprogress = 0 WHERE source = 'moodle'")
            self._conn.commit()

    def mark_course_synced(self, moodle_id: str) -> None:
        ts = _now_iso()
        with self._lock:
            self._conn.execute("UPDATE courses SET last_synced_at = ?, updated_at = ? WHERE moodle_id = ?", (ts, ts, str(moodle_id)))
            self._conn.commit()

    def upsert_moodle_assignment(
        self,
        *,
        moodle_assign_id: str,
        moodle_course_id: str,
        course_code: str,
        title: str,
        due_at: str,
        notes: str = "",
        max_grade: str = "",
        submission_status: str = "",
    ) -> dict[str, Any]:
        ts = _now_iso()
        aid = str(moodle_assign_id).strip()
        did = f"mdl_a_{aid}"
        with self._lock:
            prev = self._one("SELECT * FROM deadlines WHERE id = ? OR moodle_assign_id = ?", (did, aid))
            if prev is not None:
                status = "done" if submission_status == "submitted" else prev["status"]
                self._conn.execute(
                    """
                    UPDATE deadlines
                    SET course_code=?, title=?, due_at=?, status=?, source='moodle_ws',
                        notes=?, moodle_assign_id=?, moodle_course_id=?,
                        submission_status=CASE WHEN ?!='' THEN ? ELSE submission_status END,
                        max_grade=?, updated_at=?
                    WHERE id=?
                    """,
                    (
                        course_code.strip(),
                        title.strip(),
                        due_at,
                        status,
                        notes,
                        aid,
                        str(moodle_course_id),
                        submission_status,
                        submission_status,
                        max_grade,
                        ts,
                        prev["id"],
                    ),
                )
                did = prev["id"]
            else:
                status = "done" if submission_status == "submitted" else "open"
                self._conn.execute(
                    """
                    INSERT INTO deadlines(id, course_code, title, due_at, status, source, notes, moodle_assign_id, moodle_course_id, submission_status, max_grade, updated_at)
                    VALUES (?, ?, ?, ?, ?, 'moodle_ws', ?, ?, ?, ?, ?, ?)
                    """,
                    (did, course_code.strip(), title.strip(), due_at, status, notes, aid, str(moodle_course_id), submission_status, max_grade, ts),
                )
            self._conn.commit()
            row = self._one("SELECT * FROM deadlines WHERE id = ?", (did,))
            assert row is not None
            return row

    def get_material_by_id(self, material_id: str) -> Optional[dict[str, Any]]:
        return self._one("SELECT * FROM course_materials WHERE id = ?", (material_id,))

    def get_material_by_url(self, url: str) -> Optional[dict[str, Any]]:
        return self._one("SELECT * FROM course_materials WHERE url = ?", (url,))

    def upsert_moodle_material(
        self,
        *,
        course_code: str,
        moodle_course_id: str,
        url: str,
        filename: str,
        section_name: str = "General",
        module_name: str = "",
        local_path: str = "",
        sha256: str = "",
        file_size: int = 0,
        timemodified: int = 0,
        is_cached: bool = False,
        indexed: bool = False,
        summary: str = "",
    ) -> dict[str, Any]:
        ts = _now_iso()
        with self._lock:
            prev = self._one("SELECT * FROM course_materials WHERE url = ?", (url,))
            title = module_name.strip() or filename.strip()
            if prev is not None:
                mid = prev["id"]
                self._conn.execute(
                    """
                    UPDATE course_materials
                    SET course_code=?, moodle_course_id=?, title=?, filename=?, section_name=?, module_name=?,
                        local_path=?, sha256=?, file_size=?, timemodified=?, is_cached=?, indexed=?,
                        summary=CASE WHEN ?!='' THEN ? ELSE summary END, updated_at=?
                    WHERE id=?
                    """,
                    (
                        course_code.strip(),
                        str(moodle_course_id),
                        title,
                        filename.strip(),
                        section_name.strip() or "General",
                        module_name.strip(),
                        local_path,
                        sha256,
                        int(file_size or 0),
                        int(timemodified or 0),
                        1 if is_cached else 0,
                        1 if indexed else 0,
                        summary,
                        summary,
                        ts,
                        mid,
                    ),
                )
            else:
                mid = _new_id("mat")
                self._conn.execute(
                    """
                    INSERT INTO course_materials(id, course_code, moodle_course_id, title, filename, slide_ref, summary, url, section_name, module_name, local_path, sha256, file_size, timemodified, is_cached, indexed, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        mid,
                        course_code.strip(),
                        str(moodle_course_id),
                        title,
                        filename.strip(),
                        section_name.strip() or "General",
                        summary,
                        url,
                        section_name.strip() or "General",
                        module_name.strip(),
                        local_path,
                        sha256,
                        int(file_size or 0),
                        int(timemodified or 0),
                        1 if is_cached else 0,
                        1 if indexed else 0,
                        ts,
                    ),
                )
            self._conn.commit()
            row = self._one("SELECT * FROM course_materials WHERE id = ?", (mid,))
            assert row is not None
            return row

    def replace_source_chunks(
        self,
        *,
        source_type: str,
        source_id: str,
        course_code: str,
        title: str,
        pages: list[tuple[str, str]],
    ) -> int:
        """Atomically replace indexed FTS5 (+ vec0 cleanup) chunks for a material/document."""
        ts = _now_iso()
        cc = course_code.strip().upper()
        with self._lock:
            self._delete_chunk_vecs_for_source(source_type, source_id)
            self._conn.execute("DELETE FROM chunks WHERE source_type = ? AND source_id = ?", (source_type, source_id))
            count = 0
            for locator, content in pages:
                txt = (content or "").strip()
                if not txt:
                    continue
                self._conn.execute(
                    "INSERT INTO chunks(source_type, source_id, course_code, title, locator, content, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (source_type, source_id, cc, title.strip(), locator.strip(), txt, ts),
                )
                count += 1
            self._conn.commit()
            return count

    def get_chunks_for_source(self, source_type: str, source_id: str) -> list[dict[str, Any]]:
        return self._rows(
            "SELECT id, source_type, source_id, course_code, title, locator, content FROM chunks WHERE source_type = ? AND source_id = ? ORDER BY id ASC",
            (source_type, source_id),
        )

    def upsert_chunk_embeddings(self, items: list[tuple[int, list[float]]]) -> int:
        """Insert or replace float[768] embeddings into chunks_vec. No-op if vec0 is disabled."""
        if not self.vec_enabled or not items:
            return 0
        written = 0
        with self._lock:
            for chunk_id, vec in items:
                if len(vec) != VECTOR_DIM:
                    log.warning("Skipping embedding for chunk %s: expected dim %d, got %d", chunk_id, VECTOR_DIM, len(vec))
                    continue
                cid = int(chunk_id)
                blob = _serialize_f32(vec)
                self._conn.execute("DELETE FROM chunks_vec WHERE chunk_id = ?", (cid,))
                self._conn.execute(
                    "INSERT INTO chunks_vec(chunk_id, embedding) VALUES (?, ?)",
                    (cid, blob),
                )
                written += 1
            self._conn.commit()
        return written

    def search_chunks_vec(
        self,
        query_embedding: list[float],
        *,
        course_code: str = "",
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Cosine KNN search against chunks_vec joined with chunks metadata."""
        if not self.vec_enabled or len(query_embedding) != VECTOR_DIM:
            return []
        lim = max(1, min(50, int(limit)))
        k = min(200, lim * 5) if course_code.strip() else lim
        blob = _serialize_f32(query_embedding)
        try:
            if course_code.strip():
                return self._rows(
                    """
                    SELECT c.id, c.source_type, c.source_id, c.course_code, c.title, c.locator, c.content,
                           v.distance AS distance
                    FROM (
                        SELECT chunk_id, distance
                        FROM chunks_vec
                        WHERE embedding MATCH ? AND k = ?
                    ) v
                    JOIN chunks c ON c.id = v.chunk_id
                    WHERE UPPER(c.course_code) = UPPER(?)
                    ORDER BY v.distance ASC
                    LIMIT ?
                    """,
                    (blob, k, course_code.strip(), lim),
                )
            return self._rows(
                """
                SELECT c.id, c.source_type, c.source_id, c.course_code, c.title, c.locator, c.content,
                       v.distance AS distance
                FROM (
                    SELECT chunk_id, distance
                    FROM chunks_vec
                    WHERE embedding MATCH ? AND k = ?
                ) v
                JOIN chunks c ON c.id = v.chunk_id
                ORDER BY v.distance ASC
                LIMIT ?
                """,
                (blob, k, lim),
            )
        except Exception as exc:
            log.warning("chunks_vec search failed; falling back to FTS5: %s", exc)
            return []

    def upsert_moodle_calendar_event(
        self,
        *,
        event_id: str,
        title: str,
        course_code: str,
        start_at: str,
        end_at: str,
        location: str = "",
        notes: str = "",
    ) -> None:
        ts = _now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO calendar_events(id, title, course_code, start_at, end_at, location, notes, source, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'calendar', ?)
                """,
                (event_id, title.strip(), course_code.strip(), start_at, end_at, location.strip(), notes.strip(), ts),
            )
            self._conn.commit()

    def list_deadlines(self, course_code: str = "", include_done: bool = False) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if course_code.strip():
            clauses.append("UPPER(course_code) = UPPER(?)")
            params.append(course_code.strip())
        if not include_done:
            clauses.append("status != 'done'")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return self._rows(f"SELECT * FROM deadlines {where} ORDER BY due_at ASC", tuple(params))

    def get_deadline(self, deadline_id: str) -> Optional[dict[str, Any]]:
        return self._one("SELECT * FROM deadlines WHERE id = ?", (deadline_id,))

    def upsert_deadline(
        self,
        *,
        course_code: str,
        title: str,
        due_at: str,
        notes: str = "",
        source: str = "agent",
        status: str = "open",
        deadline_id: str = "",
    ) -> tuple[dict[str, Any], Optional[dict[str, Any]]]:
        """Insert or update a deadline; returns ``(new_row, previous_row_or_None)``."""
        ts = _now_iso()
        cc = course_code.strip().upper()
        with self._lock:
            prev = None
            if deadline_id:
                prev = self._one("SELECT * FROM deadlines WHERE id = ?", (deadline_id,))
            if prev is None:
                prev = self._one(
                    "SELECT * FROM deadlines WHERE UPPER(course_code) = ? AND LOWER(title) LIKE ?",
                    (cc, f"%{title.strip().lower()[:28]}%"),
                )
            if prev is not None:
                did = prev["id"]
                merged_notes = notes if notes else prev["notes"]
                self._conn.execute(
                    "UPDATE deadlines SET course_code=?, title=?, due_at=?, status=?, source=?, notes=?, updated_at=? WHERE id=?",
                    (cc, title.strip() or prev["title"], due_at.strip(), status, source, merged_notes, ts, did),
                )
            else:
                did = deadline_id or _new_id("dl")
                self._conn.execute(
                    "INSERT INTO deadlines(id, course_code, title, due_at, status, source, notes, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (did, cc, title.strip(), due_at.strip(), status, source, notes, ts),
                )
            self._conn.commit()
            row = self._one("SELECT * FROM deadlines WHERE id = ?", (did,))
            assert row is not None
            return row, prev

    def restore_deadline(self, deadline_id: str, prev: Optional[dict[str, Any]]) -> None:
        with self._lock:
            if prev is None:
                self._conn.execute("DELETE FROM deadlines WHERE id = ?", (deadline_id,))
            else:
                self._conn.execute(
                    "INSERT OR REPLACE INTO deadlines(id, course_code, title, due_at, status, source, notes, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (prev["id"], prev["course_code"], prev["title"], prev["due_at"], prev["status"], prev["source"], prev["notes"], prev["updated_at"]),
                )
            self._conn.commit()

    def list_materials(self, course_code: str = "") -> list[dict[str, Any]]:
        if course_code.strip():
            return self._rows(
                "SELECT * FROM course_materials WHERE UPPER(course_code) = UPPER(?) ORDER BY id ASC",
                (course_code.strip(),),
            )
        return self._rows("SELECT * FROM course_materials ORDER BY course_code ASC, id ASC")

    # -- Calendar ------------------------------------------------------------
    def list_calendar_events(self, days_ahead: int = 7) -> list[dict[str, Any]]:
        start = datetime.now().date().isoformat()
        end = (datetime.now().date() + timedelta(days=max(1, days_ahead))).isoformat() + " 23:59"
        return self._rows(
            "SELECT * FROM calendar_events WHERE start_at >= ? AND start_at <= ? ORDER BY start_at ASC",
            (start, end),
        )

    def create_calendar_event(
        self,
        *,
        title: str,
        start_at: str,
        end_at: str,
        course_code: str = "",
        location: str = "",
        notes: str = "",
        source: str = "unimate",
    ) -> dict[str, Any]:
        eid = _new_id("ev")
        ts = _now_iso()
        with self._lock:
            self._conn.execute(
                "INSERT INTO calendar_events(id, title, course_code, start_at, end_at, location, notes, source, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (eid, title.strip(), course_code.strip().upper(), start_at.strip(), end_at.strip(), location.strip(), notes.strip(), source, ts),
            )
            self._conn.commit()
            row = self._one("SELECT * FROM calendar_events WHERE id = ?", (eid,))
            assert row is not None
            return row

    def delete_calendar_event(self, event_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM calendar_events WHERE id = ?", (event_id,))
            self._conn.commit()
            return cur.rowcount > 0

    # Added for the proactive features (timetable / planner / watcher).
    def calendar_events_between(self, start: str, end: str) -> list[dict[str, Any]]:
        """Events whose start_at is in [start, end] ("YYYY-MM-DD HH:MM" strings), any source."""
        return self._rows(
            "SELECT * FROM calendar_events WHERE start_at >= ? AND start_at <= ? ORDER BY start_at ASC",
            (start, end),
        )

    def put_calendar_event(
        self,
        *,
        event_id: str,
        title: str,
        start_at: str,
        end_at: str,
        source: str,
        course_code: str = "",
        location: str = "",
        notes: str = "",
    ) -> None:
        """Insert or replace an event with a caller-chosen id and source."""
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO calendar_events(id, title, course_code, start_at, end_at, location, notes, source, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (event_id, title.strip(), course_code.strip().upper(), start_at, end_at, location.strip(), notes.strip(), source, _now_iso()),
            )
            self._conn.commit()

    def delete_calendar_events_by_source(self, source: str, *, from_start: str = "") -> int:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM calendar_events WHERE source = ? AND start_at >= ?", (source, from_start)
            )
            self._conn.commit()
            return cur.rowcount

    # -- Notes & FTS5 Chunk Search -------------------------------------------
    def save_note(self, *, course_code: str, title: str, content_md: str, tags: str = "") -> dict[str, Any]:
        nid = _new_id("note")
        ts = _now_iso()
        cc = course_code.strip().upper()
        with self._lock:
            self._conn.execute(
                "INSERT INTO notes(id, course_code, title, content_md, tags, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (nid, cc, title.strip(), content_md.strip(), tags.strip(), ts, ts),
            )
            self._conn.execute(
                "INSERT INTO chunks(source_type, source_id, course_code, title, locator, content, created_at) VALUES ('note', ?, ?, ?, 'Note', ?, ?)",
                (nid, cc, title.strip(), content_md.strip(), ts),
            )
            self._conn.commit()
            row = self._one("SELECT * FROM notes WHERE id = ?", (nid,))
            assert row is not None
            return row

    def delete_note(self, note_id: str) -> bool:
        with self._lock:
            self._delete_chunk_vecs_for_source("note", note_id)
            self._conn.execute("DELETE FROM chunks WHERE source_type = 'note' AND source_id = ?", (note_id,))
            cur = self._conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def list_notes(self, course_code: str = "") -> list[dict[str, Any]]:
        if course_code.strip():
            return self._rows("SELECT * FROM notes WHERE UPPER(course_code) = UPPER(?) ORDER BY updated_at DESC", (course_code.strip(),))
        return self._rows("SELECT * FROM notes ORDER BY updated_at DESC")

    def index_chunk(self, *, source_type: str, source_id: str, course_code: str, title: str, locator: str, content: str) -> int:
        ts = _now_iso()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO chunks(source_type, source_id, course_code, title, locator, content, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (source_type, source_id, course_code.strip().upper(), title.strip(), locator.strip(), content.strip(), ts),
            )
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def search_chunks(self, query: str, *, course_code: str = "", limit: int = 5) -> list[dict[str, Any]]:
        fts_q = _sanitize_fts_query(query)
        lim = max(1, min(15, int(limit)))
        if not fts_q:
            if course_code.strip():
                return self._rows(
                    "SELECT id, source_type, source_id, course_code, title, locator, content FROM chunks WHERE UPPER(course_code)=UPPER(?) LIMIT ?",
                    (course_code.strip(), lim),
                )
            return self._rows("SELECT id, source_type, source_id, course_code, title, locator, content FROM chunks LIMIT ?", (lim,))

        if course_code.strip():
            return self._rows(
                """
                SELECT c.id, c.source_type, c.source_id, c.course_code, c.title, c.locator, c.content,
                       bm25(chunks_fts) AS score
                FROM chunks_fts
                JOIN chunks c ON c.id = chunks_fts.rowid
                WHERE chunks_fts MATCH ? AND UPPER(c.course_code) = UPPER(?)
                ORDER BY score ASC
                LIMIT ?
                """,
                (fts_q, course_code.strip(), lim),
            )
        return self._rows(
            """
            SELECT c.id, c.source_type, c.source_id, c.course_code, c.title, c.locator, c.content,
                   bm25(chunks_fts) AS score
            FROM chunks_fts
            JOIN chunks c ON c.id = chunks_fts.rowid
            WHERE chunks_fts MATCH ?
            ORDER BY score ASC
            LIMIT ?
            """,
            (fts_q, lim),
        )

    # -- Emails & Moodle Submissions (sandbox records) -----------------------
    def list_emails(self, status: str = "") -> list[dict[str, Any]]:
        if status.strip():
            return self._rows("SELECT * FROM emails WHERE status = ? ORDER BY created_at DESC", (status.strip(),))
        return self._rows("SELECT * FROM emails ORDER BY created_at DESC")

    def get_email(self, email_id: str) -> Optional[dict[str, Any]]:
        return self._one("SELECT * FROM emails WHERE id = ?", (email_id,))

    def delete_email(self, email_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM emails WHERE id = ?", (email_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def record_email(self, *, recipient: str, subject: str, body: str, status: str = "sent") -> dict[str, Any]:
        mid = _new_id("mail")
        ts = _now_iso()
        sent_at = ts if status == "sent" else ""
        with self._lock:
            self._conn.execute(
                "INSERT INTO emails(id, recipient, subject, body, status, sent_at, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (mid, recipient.strip(), subject.strip(), body.strip(), status, sent_at, ts),
            )
            self._conn.commit()
            row = self._one("SELECT * FROM emails WHERE id = ?", (mid,))
            assert row is not None
            return row

    def _hydrate_submission(self, row: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
        if row is None:
            return None
        row["rubric"] = json.loads(row.get("rubric_json") or "[]")
        row["style_report"] = json.loads(row.get("style_report_json") or "{}")
        return row

    def get_submission(self, course_code: str = "", filename: str = "") -> Optional[dict[str, Any]]:
        if filename.strip():
            row = self._one("SELECT * FROM submissions WHERE LOWER(filename) LIKE ?", (f"%{filename.strip().lower()}%",))
            if row:
                return self._hydrate_submission(row)
        if course_code.strip():
            row = self._one("SELECT * FROM submissions WHERE UPPER(course_code) = UPPER(?) ORDER BY created_at DESC LIMIT 1", (course_code.strip(),))
            if row:
                return self._hydrate_submission(row)
        row = self._one("SELECT * FROM submissions ORDER BY created_at DESC LIMIT 1")
        return self._hydrate_submission(row)

    def record_submission_upload(
        self,
        *,
        course_code: str,
        assignment_title: str,
        filename: str,
        thread_id: str = "",
        policy_warning: str = "",
    ) -> dict[str, Any]:
        ts = _now_iso()
        tid = (thread_id or "").strip()
        warn = (policy_warning or "").strip()
        with self._lock:
            existing = self._one(
                "SELECT * FROM submissions WHERE LOWER(filename) = LOWER(?) AND UPPER(course_code) = UPPER(?)",
                (filename.strip(), course_code.strip()),
            )
            if existing:
                sid = existing["id"]
                self._conn.execute(
                    """
                    UPDATE submissions
                    SET status = 'submitted_draft',
                        submitted_at = ?,
                        assignment_title = ?,
                        thread_id = CASE WHEN ? != '' THEN ? ELSE thread_id END,
                        policy_warning = CASE WHEN ? != '' THEN ? ELSE policy_warning END
                    WHERE id = ?
                    """,
                    (ts, assignment_title.strip() or existing["assignment_title"], tid, tid, warn, warn, sid),
                )
            else:
                sid = _new_id("sub")
                self._conn.execute(
                    """
                    INSERT INTO submissions(id, thread_id, course_code, assignment_title, filename, file_size_kb, rubric_json, policy_warning, style_report_json, status, submitted_at, created_at)
                    VALUES (?, ?, ?, ?, ?, 1024, '[]', ?, '{}', 'submitted_draft', ?, ?)
                    """,
                    (sid, tid, course_code.strip().upper(), assignment_title.strip(), filename.strip(), warn, ts, ts),
                )
            self._conn.commit()
            row = self._hydrate_submission(self._one("SELECT * FROM submissions WHERE id = ?", (sid,)))
            assert row is not None
            return row

    def upsert_submission_policy_warning(
        self,
        *,
        policy_warning: str,
        thread_id: str = "",
        course_code: str = "",
        assignment_title: str = "",
        filename: str = "",
    ) -> dict[str, Any]:
        """Persist an Option C policy advisory onto `submissions` before upload."""
        ts = _now_iso()
        warn = (policy_warning or "").strip()
        tid = (thread_id or "").strip()
        cc = (course_code or "").strip().upper()
        title = (assignment_title or "").strip()
        fn = (filename or "").strip()

        with self._lock:
            existing: Optional[dict[str, Any]] = None
            if fn and cc:
                existing = self._one(
                    "SELECT * FROM submissions WHERE LOWER(filename) = LOWER(?) AND UPPER(course_code) = UPPER(?)",
                    (fn, cc),
                )
            if existing is None and tid and title:
                existing = self._one(
                    "SELECT * FROM submissions WHERE thread_id = ? AND LOWER(assignment_title) = LOWER(?) ORDER BY created_at DESC LIMIT 1",
                    (tid, title),
                )
            if existing is None and tid:
                existing = self._one(
                    "SELECT * FROM submissions WHERE thread_id = ? ORDER BY created_at DESC LIMIT 1",
                    (tid,),
                )
            if existing is None and cc and title:
                existing = self._one(
                    "SELECT * FROM submissions WHERE UPPER(course_code) = UPPER(?) AND LOWER(assignment_title) = LOWER(?) ORDER BY created_at DESC LIMIT 1",
                    (cc, title),
                )
            if existing is None and cc:
                existing = self._one(
                    "SELECT * FROM submissions WHERE UPPER(course_code) = UPPER(?) ORDER BY created_at DESC LIMIT 1",
                    (cc,),
                )

            if existing is not None:
                sid = existing["id"]
                self._conn.execute(
                    """
                    UPDATE submissions
                    SET policy_warning = CASE WHEN ? != '' THEN ? ELSE policy_warning END,
                        thread_id = CASE WHEN ? != '' THEN ? ELSE thread_id END,
                        course_code = CASE WHEN ? != '' AND course_code IN ('', 'GEN') THEN ? ELSE course_code END,
                        assignment_title = CASE WHEN ? != '' AND assignment_title IN ('', 'Assignment Draft') THEN ? ELSE assignment_title END,
                        filename = CASE WHEN ? != '' AND filename = '' THEN ? ELSE filename END
                    WHERE id = ?
                    """,
                    (warn, warn, tid, tid, cc, cc, title, title, fn, fn, sid),
                )
            else:
                sid = _new_id("sub")
                self._conn.execute(
                    """
                    INSERT INTO submissions(id, thread_id, course_code, assignment_title, filename, file_size_kb, rubric_json, policy_warning, style_report_json, status, submitted_at, created_at)
                    VALUES (?, ?, ?, ?, ?, 0, '[]', ?, '{}', 'draft_ready', '', ?)
                    """,
                    (sid, tid, cc or "GEN", title or "Assignment Draft", fn, warn, ts),
                )
            self._conn.commit()
            row = self._hydrate_submission(self._one("SELECT * FROM submissions WHERE id = ?", (sid,)))
            assert row is not None
            return row

    # -- Approvals & Audit Log -----------------------------------------------
    def create_approval(
        self,
        *,
        run_id: str,
        tool_name: str,
        badge_key: str,
        risk_tier: str,
        title: str,
        summary: str,
        args: dict[str, Any],
        approve_label: str = "Approve",
        thread_id: str = "",
    ) -> dict[str, Any]:
        aid = _new_id("apr")
        ts = _now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO approvals(id, run_id, thread_id, tool_name, badge_key, risk_tier, title, summary, args_json, approve_label, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                """,
                (aid, run_id, (thread_id or "").strip(), tool_name, badge_key, risk_tier, title, summary, json.dumps(args, ensure_ascii=False), approve_label, ts),
            )
            self._conn.commit()
        return self.get_approval(aid)  # type: ignore[return-value]

    def get_approval(self, approval_id: str) -> Optional[dict[str, Any]]:
        row = self._one("SELECT * FROM approvals WHERE id = ?", (approval_id,))
        if row is not None:
            row["args"] = json.loads(row["args_json"] or "{}")
        return row

    def list_approvals(self, status: str = "pending", limit: int = 30) -> list[dict[str, Any]]:
        if status:
            rows = self._rows(
                "SELECT * FROM approvals WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                (status, limit),
            )
        else:
            rows = self._rows("SELECT * FROM approvals ORDER BY created_at DESC LIMIT ?", (limit,))
        for r in rows:
            r["args"] = json.loads(r["args_json"] or "{}")
        return rows

    def resolve_approval(self, approval_id: str, *, status: str, resolution_summary: str = "") -> Optional[dict[str, Any]]:
        ts = _now_iso()
        with self._lock:
            self._conn.execute(
                "UPDATE approvals SET status = ?, resolution_summary = ?, resolved_at = ? WHERE id = ?",
                (status, resolution_summary, ts, approval_id),
            )
            self._conn.commit()
        return self.get_approval(approval_id)

    def update_approval_args(self, approval_id: str, args: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Persist edited approval arguments prior to execution."""
        with self._lock:
            self._conn.execute(
                "UPDATE approvals SET args_json = ? WHERE id = ?",
                (json.dumps(args, ensure_ascii=False), approval_id),
            )
            self._conn.commit()
        return self.get_approval(approval_id)

    def add_audit(
        self,
        *,
        run_id: str,
        tool_name: str,
        risk_tier: str,
        status: str,
        args: dict[str, Any],
        result: dict[str, Any],
        undo_data: Optional[dict[str, Any]] = None,
        approval_id: str = "",
        duration_ms: int = 0,
    ) -> str:
        lid = _new_id("aud")
        ts = _now_iso()
        undo_json = json.dumps(undo_data, ensure_ascii=False) if undo_data else ""
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO audit_log(id, run_id, approval_id, tool_name, risk_tier, status, args_json, result_json, undo_json, undone, duration_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    lid,
                    run_id,
                    approval_id,
                    tool_name,
                    risk_tier,
                    status,
                    json.dumps(args, ensure_ascii=False),
                    json.dumps(result, ensure_ascii=False),
                    undo_json,
                    int(duration_ms),
                    ts,
                ),
            )
            self._conn.commit()
        return lid

    def get_audit(self, audit_id: str) -> Optional[dict[str, Any]]:
        row = self._one("SELECT * FROM audit_log WHERE id = ?", (audit_id,))
        if row is not None:
            row["args"] = json.loads(row["args_json"] or "{}")
            row["result"] = json.loads(row["result_json"] or "{}")
            row["undo_data"] = json.loads(row["undo_json"]) if row["undo_json"] else None
        return row

    def list_audit(self, limit: int = 40) -> list[dict[str, Any]]:
        rows = self._rows("SELECT * FROM audit_log ORDER BY created_at DESC LIMIT ?", (limit,))
        for r in rows:
            r["args"] = json.loads(r["args_json"] or "{}")
            r["result"] = json.loads(r["result_json"] or "{}")
            r["undo_data"] = json.loads(r["undo_json"]) if r["undo_json"] else None
        return rows

    def mark_audit_undone(self, audit_id: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE audit_log SET undone = 1 WHERE id = ?", (audit_id,))
            self._conn.commit()

    # -- Chat History, Conversations & Long-Term Memory ----------------------
    _MEMORY_CATEGORIES = frozenset({
        "profile", "education", "skills", "projects", "experience", "goals", "preferences", "facts", "lesson",
    })

    def ensure_conversation(
        self,
        thread_id: str = "default",
        *,
        title: str = "General",
        theme: str = "General",
    ) -> dict[str, Any]:
        tid = (thread_id or "default").strip() or "default"
        clean_title = (title or "General").strip()[:80] or "General"
        clean_theme = (theme or "General").strip()[:40] or "General"
        ts = _now_iso()
        with self._lock:
            row = self._one("SELECT * FROM conversations WHERE id = ?", (tid,))
            if row is None:
                self._conn.execute(
                    "INSERT INTO conversations(id, title, theme, pinned, created_at, updated_at) VALUES (?, ?, ?, 0, ?, ?)",
                    (tid, clean_title, clean_theme, ts, ts),
                )
                self._conn.commit()
                row = self._one("SELECT * FROM conversations WHERE id = ?", (tid,))
        return row or {"id": tid, "title": clean_title, "theme": clean_theme, "pinned": 0, "created_at": ts, "updated_at": ts}

    def create_conversation(
        self,
        *,
        title: str = "New conversation",
        theme: str = "General",
        thread_id: str = "",
    ) -> dict[str, Any]:
        tid = (thread_id or _new_id("chat")).strip()
        clean_title = (title or "New conversation").strip()[:80] or "New conversation"
        clean_theme = (theme or "General").strip()[:40] or "General"
        ts = _now_iso()
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO conversations(id, title, theme, pinned, created_at, updated_at) VALUES (?, ?, ?, 0, ?, ?)",
                (tid, clean_title, clean_theme, ts, ts),
            )
            self._conn.commit()
            row = self._one("SELECT * FROM conversations WHERE id = ?", (tid,))
        return row or {"id": tid, "title": clean_title, "theme": clean_theme, "pinned": 0, "created_at": ts, "updated_at": ts}

    def get_conversation(self, thread_id: str) -> Optional[dict[str, Any]]:
        tid = (thread_id or "").strip()
        if not tid:
            return None
        return self._one("SELECT * FROM conversations WHERE id = ?", (tid,))

    def list_conversations(self, limit: int = 50) -> list[dict[str, Any]]:
        lim = max(1, min(200, int(limit)))
        with self._lock:
            # Ensure a 'default' row exists if messages exist or no conversations exist yet.
            cnt = self._conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            if cnt == 0:
                has_msgs = self._conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
                if has_msgs > 0 or cnt == 0:
                    ts = _now_iso()
                    self._conn.execute(
                        "INSERT OR IGNORE INTO conversations(id, title, theme, pinned, created_at, updated_at) VALUES ('default', 'General', 'General', 0, ?, ?)",
                        (ts, ts),
                    )
                    self._conn.commit()
        return self._rows(
            """
            SELECT c.*, COUNT(m.id) AS message_count
            FROM conversations c
            LEFT JOIN messages m ON m.thread_id = c.id
            GROUP BY c.id
            ORDER BY c.pinned DESC, c.updated_at DESC, c.created_at DESC
            LIMIT ?
            """,
            (lim,),
        )

    def rename_conversation(
        self,
        thread_id: str,
        *,
        title: Optional[str] = None,
        theme: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        tid = (thread_id or "").strip()
        if not tid:
            return None
        with self._lock:
            row = self._one("SELECT * FROM conversations WHERE id = ?", (tid,))
            if row is None:
                return None
            new_title = row["title"] if title is None else ((title or "").strip()[:80] or row["title"])
            new_theme = row["theme"] if theme is None else ((theme or "").strip()[:40] or row["theme"])
            self._conn.execute(
                "UPDATE conversations SET title = ?, theme = ?, updated_at = ? WHERE id = ?",
                (new_title, new_theme, _now_iso(), tid),
            )
            self._conn.commit()
            return self._one("SELECT * FROM conversations WHERE id = ?", (tid,))

    def delete_conversation(self, thread_id: str) -> bool:
        tid = (thread_id or "").strip()
        if not tid:
            return False
        with self._lock:
            self._conn.execute("DELETE FROM messages WHERE thread_id = ?", (tid,))
            cur = self._conn.execute("DELETE FROM conversations WHERE id = ?", (tid,))
            self._conn.commit()
            return cur.rowcount > 0

    def add_message(
        self,
        *,
        role: str,
        content: str,
        run_id: str = "",
        meta: Optional[dict[str, Any]] = None,
        thread_id: str = "",
    ) -> int:
        ts = _now_iso()
        meta_dict = dict(meta or {})
        tid = (thread_id or str(meta_dict.get("thread_id") or "") or "default").strip() or "default"
        meta_dict.setdefault("thread_id", tid)
        with self._lock:
            conv = self._one("SELECT * FROM conversations WHERE id = ?", (tid,))
            if conv is None:
                default_title = "General" if tid == "default" else "New conversation"
                self._conn.execute(
                    "INSERT INTO conversations(id, title, theme, pinned, created_at, updated_at) VALUES (?, ?, 'General', 0, ?, ?)",
                    (tid, default_title, ts, ts),
                )
                conv_title = default_title
            else:
                conv_title = str(conv["title"] or "")

            cur = self._conn.execute(
                "INSERT INTO messages(run_id, thread_id, role, content, meta_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, tid, role, content, json.dumps(meta_dict, ensure_ascii=False), ts),
            )
            if role == "user" and (conv_title == "New conversation" or (conv_title == "General" and tid != "default")):
                snippet = " ".join((content or "").strip().split())[:44].strip()
                if snippet:
                    self._conn.execute(
                        "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                        (snippet, ts, tid),
                    )
                else:
                    self._conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (ts, tid))
            else:
                self._conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (ts, tid))
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def list_messages(self, limit: int = 30, thread_id: str = "") -> list[dict[str, Any]]:
        tid = (thread_id or "").strip()
        if tid:
            rows = self._rows(
                "SELECT * FROM messages WHERE thread_id = ? ORDER BY id DESC LIMIT ?",
                (tid, limit),
            )
        else:
            rows = self._rows("SELECT * FROM messages ORDER BY id DESC LIMIT ?", (limit,))
        rows.reverse()
        for r in rows:
            r["meta"] = json.loads(r["meta_json"] or "{}")
        return rows

    def clear_messages(self, thread_id: str = "") -> None:
        tid = (thread_id or "").strip()
        with self._lock:
            if tid:
                self._conn.execute("DELETE FROM messages WHERE thread_id = ?", (tid,))
            else:
                self._conn.execute("DELETE FROM messages")
            self._conn.commit()

    def upsert_user_memory(
        self,
        *,
        category: str,
        key: str,
        value: str,
        source: str = "agent",
    ) -> dict[str, Any]:
        cat = (category or "facts").strip().lower()
        if cat not in self._MEMORY_CATEGORIES:
            cat = "facts"
        clean_key = " ".join((key or "").strip().split())[:80]
        clean_val = (value or "").strip()[:1200]
        if not clean_key or not clean_val:
            raise ValueError("Both key and value are required for user memory.")
        ts = _now_iso()
        with self._lock:
            existing = self._one(
                "SELECT * FROM user_memories WHERE category = ? AND LOWER(mem_key) = LOWER(?)",
                (cat, clean_key),
            )
            if existing is not None:
                mid = existing["id"]
                self._conn.execute(
                    "UPDATE user_memories SET mem_key = ?, mem_value = ?, source = ?, updated_at = ? WHERE id = ?",
                    (clean_key, clean_val, source, ts, mid),
                )
            else:
                mid = _new_id("mem")
                self._conn.execute(
                    """
                    INSERT INTO user_memories(id, category, mem_key, mem_value, source, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (mid, cat, clean_key, clean_val, source, ts, ts),
                )
            self._conn.commit()
            row = self._one("SELECT * FROM user_memories WHERE id = ?", (mid,))
        return row or {}

    def list_user_memories(self, category: str = "", limit: int = 60) -> list[dict[str, Any]]:
        lim = max(1, min(200, int(limit)))
        cat = (category or "").strip().lower()
        if cat:
            return self._rows(
                "SELECT * FROM user_memories WHERE category = ? ORDER BY updated_at DESC LIMIT ?",
                (cat, lim),
            )
        return self._rows("SELECT * FROM user_memories ORDER BY category ASC, updated_at DESC LIMIT ?", (lim,))

    def delete_user_memory(self, mem_id_or_key: str) -> Optional[dict[str, Any]]:
        q = (mem_id_or_key or "").strip()
        if not q:
            return None
        with self._lock:
            row = self._one(
                "SELECT * FROM user_memories WHERE id = ? OR LOWER(mem_key) = LOWER(?) LIMIT 1",
                (q, q),
            )
            if row is None:
                return None
            self._conn.execute("DELETE FROM user_memories WHERE id = ?", (row["id"],))
            self._conn.commit()
            return row

    def record_agent_lesson(
        self,
        tool_name: str,
        error_summary: str,
        *,
        max_lessons: int = 12,
    ) -> Optional[dict[str, Any]]:
        """Persist a concise, deduplicated lesson from an actionable tool fault so future turns avoid repeating it."""
        tname = (tool_name or "").strip().lower()
        clean_err = " ".join((error_summary or "").split()).strip()
        if not tname or not clean_err:
            return None
        low = clean_err.lower()
        # Skip transient network/quota/config noise; keep repeatable tool/formatting/parameter lessons.
        if any(
            tok in low
            for tok in (
                "not configured",
                "timed out",
                "timeout",
                "rate limit",
                "429",
                "503",
                "connectionerror",
                "connection aborted",
                "temporarily unavailable",
            )
        ):
            return None

        short_err = clean_err[:220]
        sig = re.sub(r"[^a-z0-9]+", "_", low[:64]).strip("_")[:40] or "fault"
        mem_key = f"{tname}:{sig}"
        row = self.upsert_user_memory(
            category="lesson",
            key=mem_key,
            value=f"When calling {tname}, avoid: {short_err}",
            source="auto_reflect",
        )
        cap = max(1, int(max_lessons))
        lessons = self.list_user_memories(category="lesson", limit=cap + 20)
        if len(lessons) > cap:
            with self._lock:
                for stale in lessons[cap:]:
                    self._conn.execute("DELETE FROM user_memories WHERE id = ?", (stale["id"],))
                self._conn.commit()
        return row

    def format_long_term_memory_block(self, limit: int = 40) -> str:
        rows = self.list_user_memories(limit=limit)
        if not rows:
            return ""
        grouped: dict[str, list[str]] = {}
        lessons: list[str] = []
        for r in rows:
            cat = str(r.get("category") or "facts")
            if cat == "lesson":
                lessons.append(f"- {r['mem_value']}")
            else:
                grouped.setdefault(cat, []).append(f"- {r['mem_key']}: {r['mem_value']}")
        blocks: list[str] = []
        if grouped:
            lines = ["<long_term_memory>"]
            for cat in sorted(grouped):
                lines.append(f"[{cat}]")
                lines.extend(grouped[cat])
            lines.append("</long_term_memory>")
            blocks.append("\n".join(lines))
        if lessons:
            l_lines = [
                "<learned_lessons>",
                "Avoid repeating these past tool/formatting faults:",
                *lessons[:12],
                "</learned_lessons>",
            ]
            blocks.append("\n".join(l_lines))
        return "\n\n".join(blocks)

    def set_pref(self, key: str, value: Any) -> None:
        ts = _now_iso()
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO preferences(key, value_json, updated_at) VALUES (?, ?, ?)",
                (key, json.dumps(value, ensure_ascii=False), ts),
            )
            self._conn.commit()

    def get_pref(self, key: str, default: Any = None) -> Any:
        row = self._one("SELECT value_json FROM preferences WHERE key = ?", (key,))
        if row is None:
            return default
        return json.loads(row["value_json"])

    def get_assist_mode(self, default: str = "do_then_teach") -> str:
        val = str(self.get_pref("assist_mode", default) or default).strip()
        if val in ("do_then_teach", "socratic", "direct"):
            return val
        return default

    def set_assist_mode(self, mode: str) -> str:
        normalized = (mode or "").strip()
        if normalized not in ("do_then_teach", "socratic", "direct"):
            raise ValueError(f"Unsupported assist_mode '{mode}'. Expected do_then_teach, socratic, or direct.")
        self.set_pref("assist_mode", normalized)
        return normalized

    # -- Recorded Lectures & Flashcards --------------------------------------
    def _hydrate_lecture(self, row: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
        if row is None:
            return None
        row["signals"] = json.loads(row.get("signals_json") or "[]")
        row["bookmarks"] = json.loads(row.get("bookmarks_json") or "[]")
        return row

    def create_lecture(self, *, course_code: str, title: str, audio_source: str = "mic") -> dict[str, Any]:
        lid = _new_id("lec")
        ts = _now_iso()
        cc = (course_code or "GEN").strip().upper()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO lectures(id, course_code, title, started_at, ended_at, transcript_md, summary_md, audio_source, duration_s, chunk_count, signals_json, bookmarks_json, md_path)
                VALUES (?, ?, ?, ?, '', '', '', ?, 0, 0, '[]', '[]', '')
                """,
                (lid, cc, title.strip(), ts, audio_source),
            )
            self._conn.commit()
        return self.get_lecture(lid)  # type: ignore[return-value]

    def update_lecture_progress(
        self,
        lecture_id: str,
        *,
        transcript_md: str,
        chunk_count: int,
        signals: list[dict[str, Any]],
        bookmarks: list[dict[str, Any]],
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE lectures
                SET transcript_md = ?, chunk_count = ?, signals_json = ?, bookmarks_json = ?
                WHERE id = ?
                """,
                (
                    transcript_md,
                    int(chunk_count),
                    json.dumps(signals, ensure_ascii=False),
                    json.dumps(bookmarks, ensure_ascii=False),
                    lecture_id,
                ),
            )
            self._conn.commit()

    def finish_lecture(
        self,
        lecture_id: str,
        *,
        duration_s: int,
        transcript_md: str,
        chunk_count: int,
        signals: list[dict[str, Any]],
        bookmarks: list[dict[str, Any]],
        md_path: str = "",
        summary_md: str = "",
    ) -> Optional[dict[str, Any]]:
        ts = _now_iso()
        with self._lock:
            self._conn.execute(
                """
                UPDATE lectures
                SET ended_at = ?, duration_s = ?, transcript_md = ?, chunk_count = ?,
                    signals_json = ?, bookmarks_json = ?, md_path = ?,
                    summary_md = CASE WHEN ? != '' THEN ? ELSE summary_md END
                WHERE id = ?
                """,
                (
                    ts,
                    int(duration_s),
                    transcript_md,
                    int(chunk_count),
                    json.dumps(signals, ensure_ascii=False),
                    json.dumps(bookmarks, ensure_ascii=False),
                    md_path,
                    summary_md,
                    summary_md,
                    lecture_id,
                ),
            )
            self._conn.commit()
        return self.get_lecture(lecture_id)

    def get_lecture(self, lecture_id: str) -> Optional[dict[str, Any]]:
        return self._hydrate_lecture(self._one("SELECT * FROM lectures WHERE id = ?", (lecture_id,)))

    def list_lectures(self, course_code: str = "", limit: int = 15) -> list[dict[str, Any]]:
        lim = max(1, min(50, int(limit)))
        if course_code.strip():
            rows = self._rows(
                "SELECT * FROM lectures WHERE UPPER(course_code) = UPPER(?) ORDER BY started_at DESC LIMIT ?",
                (course_code.strip(), lim),
            )
        else:
            rows = self._rows("SELECT * FROM lectures ORDER BY started_at DESC LIMIT ?", (lim,))
        return [self._hydrate_lecture(r) for r in rows if r is not None]  # type: ignore[misc]

    def delete_lecture(self, lecture_id: str) -> bool:
        with self._lock:
            self._delete_chunk_vecs_for_source("lecture", lecture_id)
            self._conn.execute("DELETE FROM chunks WHERE source_type = 'lecture' AND source_id = ?", (lecture_id,))
            cur = self._conn.execute("DELETE FROM lectures WHERE id = ?", (lecture_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def save_flashcards(
        self,
        *,
        course_code: str,
        deck_title: str,
        cards: list[dict[str, str]],
        lecture_id: str = "",
        csv_path: str = "",
    ) -> list[dict[str, Any]]:
        ts = _now_iso()
        cc = (course_code or "GEN").strip().upper()
        saved: list[dict[str, Any]] = []
        with self._lock:
            for c in cards:
                fid = _new_id("fc")
                self._conn.execute(
                    """
                    INSERT INTO flashcards(id, course_code, lecture_id, deck_title, front, back, tag, csv_path, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (fid, cc, lecture_id, deck_title.strip(), c["front"], c["back"], c.get("tag", ""), csv_path, ts),
                )
                saved.append({
                    "id": fid,
                    "course_code": cc,
                    "lecture_id": lecture_id,
                    "deck_title": deck_title.strip(),
                    "front": c["front"],
                    "back": c["back"],
                    "tag": c.get("tag", ""),
                    "csv_path": csv_path,
                    "created_at": ts,
                })
            self._conn.commit()
        return saved

    def list_flashcards(self, course_code: str = "", limit: int = 50) -> list[dict[str, Any]]:
        lim = max(1, min(200, int(limit)))
        if course_code.strip():
            return self._rows(
                "SELECT * FROM flashcards WHERE UPPER(course_code) = UPPER(?) ORDER BY created_at DESC LIMIT ?",
                (course_code.strip(), lim),
            )
        return self._rows("SELECT * FROM flashcards ORDER BY created_at DESC LIMIT ?", (lim,))

    def delete_flashcards(self, card_ids: list[str]) -> int:
        if not card_ids:
            return 0
        placeholders = ",".join("?" for _ in card_ids)
        with self._lock:
            cur = self._conn.execute(f"DELETE FROM flashcards WHERE id IN ({placeholders})", tuple(card_ids))
            self._conn.commit()
            return int(cur.rowcount)

    # -- Workspace Artifacts & Assignment Rubrics (SPEC-02) ------------------
    def upsert_artifact(
        self,
        *,
        assign_id: str,
        course_code: str,
        rel_path: str,
        abs_path: str,
        sha256: str = "",
        produced_by: str = "agent",
        status: str = "draft",
        thread_id: str = "",
    ) -> dict[str, Any]:
        ts = _now_iso()
        cc = (course_code or "GEN").strip().upper()
        aid = str(assign_id).strip()
        rp = str(rel_path).replace("\\", "/").lstrip("/")
        with self._lock:
            existing = self._one(
                "SELECT * FROM workspace_artifacts WHERE assign_id = ? AND UPPER(course_code) = UPPER(?) AND rel_path = ?",
                (aid, cc, rp),
            )
            if existing is not None:
                art_id = existing["id"]
                self._conn.execute(
                    """
                    UPDATE workspace_artifacts
                    SET thread_id = CASE WHEN ? != '' THEN ? ELSE thread_id END,
                        abs_path = ?, sha256 = ?, produced_by = ?, status = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (thread_id, thread_id, str(abs_path), sha256, produced_by, status, ts, art_id),
                )
            else:
                art_id = _new_id("art")
                self._conn.execute(
                    """
                    INSERT INTO workspace_artifacts(id, thread_id, assign_id, course_code, rel_path, abs_path, sha256, produced_by, status, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (art_id, thread_id, aid, cc, rp, str(abs_path), sha256, produced_by, status, ts),
                )
            self._conn.commit()
            row = self._one("SELECT * FROM workspace_artifacts WHERE id = ?", (art_id,))
        return row or {}

    def get_artifact(self, artifact_id: str) -> Optional[dict[str, Any]]:
        return self._one("SELECT * FROM workspace_artifacts WHERE id = ?", (artifact_id,))

    def delete_artifact(self, artifact_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM workspace_artifacts WHERE id = ?", (artifact_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def list_artifacts(
        self,
        *,
        assign_id: str = "",
        course_code: str = "",
        thread_id: str = "",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if assign_id.strip():
            clauses.append("assign_id = ?")
            params.append(assign_id.strip())
        if course_code.strip():
            clauses.append("UPPER(course_code) = UPPER(?)")
            params.append(course_code.strip())
        if thread_id.strip():
            clauses.append("thread_id = ?")
            params.append(thread_id.strip())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        lim = max(1, min(500, int(limit)))
        params.append(lim)
        return self._rows(
            f"SELECT * FROM workspace_artifacts {where} ORDER BY updated_at DESC LIMIT ?",
            tuple(params),
        )

    def get_submission_by_assign(self, assign_id: str, course_code: str = "") -> Optional[dict[str, Any]]:
        aid = str(assign_id).strip()
        if not aid:
            return None
        row = self._one("SELECT * FROM submissions WHERE id = ?", (aid,))
        if row is None and course_code.strip():
            row = self._one(
                "SELECT * FROM submissions WHERE id = ? AND UPPER(course_code) = UPPER(?)",
                (f"assign_{aid}", course_code.strip()),
            )
        return self._hydrate_submission(row)

    def upsert_rubric(
        self,
        assign_id: str,
        course_code: str,
        items: list[dict[str, Any]],
        *,
        assignment_title: str = "",
        thread_id: str = "",
    ) -> dict[str, Any]:
        ts = _now_iso()
        aid = str(assign_id).strip()
        cc = (course_code or "GEN").strip().upper()
        rubric_str = json.dumps(items, ensure_ascii=False)
        with self._lock:
            existing = self._one("SELECT * FROM submissions WHERE id = ?", (aid,))
            if existing is not None:
                self._conn.execute(
                    """
                    UPDATE submissions
                    SET rubric_json = ?,
                        course_code = CASE WHEN ? != '' THEN ? ELSE course_code END,
                        assignment_title = CASE WHEN ? != '' THEN ? ELSE assignment_title END,
                        thread_id = CASE WHEN ? != '' THEN ? ELSE thread_id END
                    WHERE id = ?
                    """,
                    (rubric_str, cc, cc, assignment_title, assignment_title, thread_id, thread_id, aid),
                )
            else:
                self._conn.execute(
                    """
                    INSERT INTO submissions(
                        id, course_code, assignment_title, filename, file_size_kb,
                        rubric_json, status, submitted_at, created_at,
                        policy_warning, style_report_json, thread_id
                    )
                    VALUES (?, ?, ?, '', 0, ?, 'in_progress', '', ?, '', '{}', ?)
                    """,
                    (aid, cc, assignment_title or f"Assignment {aid}", rubric_str, ts, thread_id),
                )
            self._conn.commit()
            row = self._one("SELECT * FROM submissions WHERE id = ?", (aid,))
        return self._hydrate_submission(row) or {}

    def update_submission_meta(
        self,
        assign_id: str,
        course_code: str = "",
        *,
        policy_warning: Optional[str] = None,
        style_report: Optional[dict[str, Any]] = None,
        thread_id: Optional[str] = None,
        status: Optional[str] = None,
        assignment_title: Optional[str] = None,
        filename: Optional[str] = None,
    ) -> dict[str, Any]:
        ts = _now_iso()
        aid = str(assign_id).strip()
        cc = (course_code or "GEN").strip().upper()
        with self._lock:
            existing = self._one("SELECT * FROM submissions WHERE id = ?", (aid,))
            if existing is None:
                self._conn.execute(
                    """
                    INSERT INTO submissions(
                        id, course_code, assignment_title, filename, file_size_kb,
                        rubric_json, status, submitted_at, created_at,
                        policy_warning, style_report_json, thread_id
                    )
                    VALUES (?, ?, ?, ?, 0, '[]', ?, '', ?, ?, ?, ?)
                    """,
                    (
                        aid,
                        cc,
                        assignment_title or f"Assignment {aid}",
                        filename or "",
                        status or "in_progress",
                        ts,
                        policy_warning or "",
                        json.dumps(style_report or {}, ensure_ascii=False),
                        thread_id or "",
                    ),
                )
            else:
                updates: list[str] = []
                params: list[Any] = []
                if policy_warning is not None:
                    updates.append("policy_warning = ?")
                    params.append(policy_warning)
                if style_report is not None:
                    updates.append("style_report_json = ?")
                    params.append(json.dumps(style_report, ensure_ascii=False))
                if thread_id is not None:
                    updates.append("thread_id = ?")
                    params.append(thread_id)
                if status is not None:
                    updates.append("status = ?")
                    params.append(status)
                if assignment_title is not None:
                    updates.append("assignment_title = ?")
                    params.append(assignment_title)
                if filename is not None:
                    updates.append("filename = ?")
                    params.append(filename)
                if updates:
                    params.append(aid)
                    self._conn.execute(
                        f"UPDATE submissions SET {', '.join(updates)} WHERE id = ?",
                        tuple(params),
                    )
            self._conn.commit()
            row = self._one("SELECT * FROM submissions WHERE id = ?", (aid,))
        return self._hydrate_submission(row) or {}
