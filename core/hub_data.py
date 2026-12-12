"""Read-only queries behind the Assignments tab (SPEC-04 HP-5).

Tracks A/B own the writes (``submissions.rubric_json``, ``workspace_artifacts``, policy warnings,
style reports). This module only reads, and copes with columns or tables that do not exist yet,
so the tab works before and after their schema changes land.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

from .memory import MemoryStore

RUBRIC_STATES = ("pending", "passed", "failed", "needs_local_run")


def _columns(memory: MemoryStore, table: str) -> set[str]:
    try:
        return {r["name"] for r in memory._rows(f"PRAGMA table_info({table})")}
    except Exception:
        return set()


def table_exists(memory: MemoryStore, table: str) -> bool:
    return bool(memory._rows("SELECT name FROM sqlite_master WHERE type IN ('table','view') AND name = ?", (table,)))


def _json(raw: Any, default: Any) -> Any:
    if isinstance(raw, (list, dict)):
        return raw
    try:
        return json.loads(raw or "")
    except (TypeError, ValueError):
        return default


def list_assignments(memory: MemoryStore, *, now: Optional[datetime] = None, past_days: int = 14) -> list[dict[str, Any]]:
    """Moodle assignments due from ``past_days`` ago onwards (soonest first), keyed by Moodle assign id."""
    now = now or datetime.now()
    since = (now - timedelta(days=past_days)).strftime("%Y-%m-%d %H:%M")
    out = []
    for d in memory.list_deadlines():
        aid = str(d.get("moodle_assign_id") or "").strip() or d["id"]
        if d["due_at"][:16] < since:
            continue
        out.append({"assign_id": aid, "deadline_id": d["id"], "course_code": d["course_code"], "title": d["title"],
                    "due_at": d["due_at"], "submission_status": d.get("submission_status") or ""})
    return out


def _submission_row(memory: MemoryStore, a: dict[str, Any]) -> Optional[dict[str, Any]]:
    cols = _columns(memory, "submissions")
    if not cols:
        return None
    aid = a["assign_id"]
    keys = [k for k in ("assign_id", "moodle_assign_id") if k in cols]
    for k in keys:
        rows = memory._rows(f"SELECT * FROM submissions WHERE {k} = ? ORDER BY created_at DESC LIMIT 1", (aid,))
        if rows:
            return rows[0]
    rows = memory._rows("SELECT * FROM submissions WHERE id IN (?, ?) ORDER BY created_at DESC LIMIT 1", (aid, f"sub_{aid}"))
    if rows:
        return rows[0]
    rows = memory._rows(
        "SELECT * FROM submissions WHERE UPPER(course_code) = UPPER(?) AND LOWER(assignment_title) = LOWER(?) "
        "ORDER BY created_at DESC LIMIT 1", (a["course_code"], a["title"]))
    return rows[0] if rows else None


def assignment_detail(memory: MemoryStore, a: dict[str, Any], *, data_dir: Optional[Path] = None) -> dict[str, Any]:
    """Rubric, policy warning, style report, artifacts and workspace folder for one assignment."""
    sub = _submission_row(memory, a) or {}
    rubric = [r for r in _json(sub.get("rubric_json"), []) if isinstance(r, dict)]
    artifacts: list[dict[str, Any]] = []
    if table_exists(memory, "workspace_artifacts"):
        artifacts = memory._rows(
            "SELECT * FROM workspace_artifacts WHERE assign_id = ? ORDER BY updated_at DESC", (a["assign_id"],))
    workspace = None
    if data_dir is not None:
        cand = Path(data_dir) / "workspaces" / a["course_code"].split(" ")[0] / str(a["assign_id"])
        workspace = cand if cand.is_dir() else None
    return {
        "rubric": rubric,
        "policy_warning": str(sub.get("policy_warning") or ""),
        "style_report": _json(sub.get("style_report_json"), {}) or {},
        "artifacts": artifacts,
        "submission_status": sub.get("status") or a.get("submission_status") or "",
        "workspace_dir": str(workspace) if workspace else "",
    }
