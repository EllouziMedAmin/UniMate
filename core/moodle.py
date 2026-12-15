"""Moodle Mobile WebService client, SHA-256 material sync, draft upload & PyMuPDF indexer.

Adapted from mehdiaskri/moodle-copilot (MIT License) for UniMate's SQLite + FTS5 MemoryStore.
Supports any university Moodle instance with Moodle Mobile Web Services enabled
(``MOODLE_URL`` + ``MOODLE_TOKEN``, or token exchange via ``login/token.php``).
"""

from __future__ import annotations

import hashlib
import html
import json
import logging
import re
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Optional
from urllib.parse import urljoin

import requests

from .config import UniMateConfig
from .memory import MemoryStore

log = logging.getLogger(__name__)

MAX_AUTO_DOWNLOAD_BYTES = 50 * 1024 * 1024  # 50 MB safety cap
FUTURE_COURSE_LOOKAHEAD_SECONDS = 14 * 86400
MAX_INDEX_PAGES_PDF = 60
MAX_INDEX_CHARS_PER_FILE = 48_000
SEMESTER_TAG_RE = re.compile(r"\b(20\d{2})/?(0[1-9]|1[0-2])\b")
_TEXT_EXTS = {".txt", ".md", ".py", ".r", ".csv", ".sql", ".json", ".html", ".htm", ".c", ".cpp", ".java", ".js", ".ts", ".tex"}


def strip_html(raw: str) -> str:
    txt = (raw or "").strip()
    if not txt:
        return ""
    if "<" not in txt and "&" not in txt:
        return "\n".join(" ".join(line.split()) for line in txt.splitlines() if line.strip()).strip()
    try:
        from bs4 import BeautifulSoup  # type: ignore[import-untyped]
        soup = BeautifulSoup(txt, "html.parser")
        cleaned = soup.get_text(separator="\n")
    except Exception:
        cleaned = re.sub(r"<[^>]+>", " ", txt)
        cleaned = html.unescape(cleaned)
    lines = [" ".join(line.split()) for line in cleaned.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _ts_to_local_str(ts: Any) -> str:
    try:
        val = int(ts or 0)
    except (TypeError, ValueError):
        return ""
    if val <= 0:
        return ""
    return datetime.fromtimestamp(val).strftime("%Y-%m-%d %H:%M")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_unlink_inside(file_path_str: str, root_dir: Path) -> bool:
    if not file_path_str:
        return False
    try:
        target = Path(file_path_str).resolve()
        root = root_dir.resolve()
        if target.is_file() and root in target.parents:
            target.unlink()
            return True
    except Exception:
        pass
    return False


def extract_document_pages(
    file_path: Path | str,
    *,
    filename: str = "",
    start_page: int = 1,
    max_pages: int = MAX_INDEX_PAGES_PDF,
    max_chars: int = MAX_INDEX_CHARS_PER_FILE,
) -> tuple[list[tuple[str, str]], int]:
    """Extract ``[(locator, text), ...]`` and ``total_pages`` from PDF, IPYNB, or text/code files."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    ext = Path(filename or path.name).suffix.lower()
    pages: list[tuple[str, str]] = []
    total_chars = 0

    if ext == ".pdf":
        import fitz  # type: ignore[import-untyped]  # PyMuPDF

        doc = fitz.open(str(path))
        try:
            total = len(doc)
            s_idx = max(0, int(start_page) - 1)
            e_idx = min(total, s_idx + max(1, int(max_pages)))
            for i in range(s_idx, e_idx):
                txt = (doc.load_page(i).get_text("text") or "").strip()
                if not txt:
                    continue
                remaining = max_chars - total_chars
                if remaining <= 0:
                    break
                piece = txt[:remaining]
                pages.append((f"Page {i + 1}", piece))
                total_chars += len(piece)
            return pages, total
        finally:
            doc.close()

    if ext == ".ipynb":
        raw = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        cells = raw.get("cells", []) if isinstance(raw, dict) else []
        total = len(cells)
        s_idx = max(0, int(start_page) - 1)
        e_idx = min(total, s_idx + max(1, int(max_pages)))
        for i in range(s_idx, e_idx):
            cell = cells[i]
            src = cell.get("source", [])
            txt = ("".join(src) if isinstance(src, list) else str(src)).strip()
            if not txt:
                continue
            remaining = max_chars - total_chars
            if remaining <= 0:
                break
            ctype = cell.get("cell_type", "cell")
            piece = txt[:remaining]
            pages.append((f"Cell {i + 1} ({ctype})", piece))
            total_chars += len(piece)
        return pages, total

    if ext in _TEXT_EXTS:
        txt = path.read_text(encoding="utf-8", errors="ignore").strip()
        if not txt:
            return [], 0
        chunk_size = 3000
        chunks = [txt[i : i + chunk_size] for i in range(0, min(len(txt), max_chars), chunk_size)]
        total = max(1, (len(txt) + chunk_size - 1) // chunk_size)
        s_idx = max(0, int(start_page) - 1)
        e_idx = min(len(chunks), s_idx + max(1, int(max_pages)))
        for i in range(s_idx, e_idx):
            pages.append((f"Part {i + 1}", chunks[i]))
        return pages, total

    return [], 0


def _extract_semester_tag(title: str) -> Optional[str]:
    m = SEMESTER_TAG_RE.search(title or "")
    return f"{m.group(1)}/{m.group(2)}" if m else None


def authenticate_moodle(
    *,
    moodle_url: str,
    username: str,
    password: str,
    service: str = "moodle_mobile_app",
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Exchange username + password for a Moodle Mobile WS token via ``login/token.php``."""
    base = (moodle_url or "").strip().rstrip("/")
    if not base:
        return {"success": False, "error": "Moodle URL is required."}
    if not username.strip() or not password:
        return {"success": False, "error": "Username and password are required."}
    token_url = urljoin(base + "/", "login/token.php")
    res = requests.post(
        token_url,
        data={"username": username.strip(), "password": password, "service": service or "moodle_mobile_app"},
        timeout=timeout_s,
    )
    if not res.ok:
        return {"success": False, "error": f"Moodle returned HTTP {res.status_code}."}
    data = res.json()
    if isinstance(data, dict) and data.get("token"):
        return {
            "success": True,
            "moodle_url": base,
            "username": username.strip(),
            "token": str(data["token"]).strip(),
            "service": service or "moodle_mobile_app",
        }
    return {"success": False, "error": str((data or {}).get("error") or "Failed to obtain Moodle mobile token.")}


class MoodleClient:
    """Native Moodle Mobile WebService REST client (supports GET/POST + draft upload)."""

    def __init__(
        self,
        moodle_url: str,
        token: str,
        *,
        session: Optional[requests.Session] = None,
        timeout_s: float = 25.0,
    ) -> None:
        self.moodle_url = (moodle_url or "").strip().rstrip("/")
        self.token = (token or "").strip()
        self.ws_url = f"{self.moodle_url}/webservice/rest/server.php"
        self.upload_url = f"{self.moodle_url}/webservice/upload.php"
        self._session = session or requests.Session()
        self._timeout_s = timeout_s

    def _require_configured(self) -> None:
        if not self.moodle_url or not self.token:
            raise RuntimeError("Moodle is not configured. Set MOODLE_URL and MOODLE_TOKEN in Settings or .env.")

    def call(self, wsfunction: str, params: Optional[dict[str, Any]] = None, *, method: str = "GET") -> Any:
        self._require_configured()
        payload: dict[str, Any] = {
            "wstoken": self.token,
            "wsfunction": wsfunction,
            "moodlewsrestformat": "json",
        }
        if params:
            payload.update(params)

        if method.upper() == "POST":
            res = self._session.post(self.ws_url, data=payload, timeout=self._timeout_s)
        else:
            res = self._session.get(self.ws_url, params=payload, timeout=self._timeout_s)

        if not res.ok:
            raise RuntimeError(f"Moodle returned HTTP {res.status_code} for {wsfunction}.")
        data = res.json()
        if isinstance(data, dict) and (data.get("exception") or data.get("errorcode")):
            code = data.get("errorcode", "")
            msg = data.get("message") or data.get("exception") or "Moodle rejected the request."
            raise RuntimeError(f"{msg} ({code})" if code else str(msg))
        return data

    def get_site_info(self) -> dict[str, Any]:
        return self.call("core_webservice_get_site_info")

    def get_enrolled_courses(self, user_id: Optional[int] = None) -> list[dict[str, Any]]:
        uid = user_id
        if uid is None:
            uid = self.get_site_info().get("userid")
        if not uid:
            return []
        res = self.call("core_enrol_get_users_courses", {"userid": int(uid)})
        return res if isinstance(res, list) else []

    def detect_active_course_ids(self, courses: list[dict[str, Any]], *, now_ts: Optional[float] = None) -> set[str]:
        """Identify current-semester courses (inprogress + near future + YYYY/MM tag fallback)."""
        now_epoch = now_ts if now_ts is not None else time.time()
        active_ids: set[str] = set()

        try:
            ip = self.call(
                "core_course_get_enrolled_courses_by_timeline_classification",
                {"classification": "inprogress"},
            )
            if isinstance(ip, dict) and isinstance(ip.get("courses"), list):
                active_ids.update(str(c["id"]) for c in ip["courses"] if c.get("id") is not None)
        except Exception as exc:
            log.debug("inprogress timeline classification unavailable: %s", exc)

        try:
            fut = self.call(
                "core_course_get_enrolled_courses_by_timeline_classification",
                {"classification": "future"},
            )
            if isinstance(fut, dict) and isinstance(fut.get("courses"), list):
                for c in fut["courses"]:
                    cid = c.get("id")
                    start_ts = int(c.get("startdate") or 0)
                    if cid is not None and start_ts and (start_ts - now_epoch) <= FUTURE_COURSE_LOOKAHEAD_SECONDS:
                        active_ids.add(str(cid))
        except Exception as exc:
            log.debug("future timeline classification unavailable: %s", exc)

        if not active_ids and courses:
            tagged: list[tuple[str, str]] = []
            for c in courses:
                tag = _extract_semester_tag(c.get("fullname", "") or c.get("shortname", ""))
                if tag and c.get("id") is not None:
                    tagged.append((tag, str(c["id"])))
            if tagged:
                latest_tag = max(tag for tag, _ in tagged)
                active_ids.update(cid for tag, cid in tagged if tag == latest_tag)
            else:
                for c in courses:
                    cid = c.get("id")
                    end_ts = int(c.get("enddate") or 0)
                    if cid is not None and (end_ts == 0 or end_ts >= now_epoch):
                        active_ids.add(str(cid))
        return active_ids

    def get_course_assignments(self, course_id: Optional[int] = None) -> list[dict[str, Any]]:
        params: dict[str, Any] = {}
        if course_id is not None:
            params["courseids[0]"] = int(course_id)
        res = self.call("mod_assign_get_assignments", params)
        assignments: list[dict[str, Any]] = []
        for c in (res.get("courses") or []) if isinstance(res, dict) else []:
            for a in c.get("assignments") or []:
                item = dict(a)
                item["course_shortname"] = c.get("shortname") or f"COURSE-{c.get('id')}"
                item["course_fullname"] = c.get("fullname") or item["course_shortname"]
                assignments.append(item)
        return assignments

    def get_submission_status(self, assign_id: int) -> dict[str, Any]:
        return self.call("mod_assign_get_submission_status", {"assignid": int(assign_id)})

    def get_course_contents(self, course_id: int) -> list[dict[str, Any]]:
        res = self.call("core_course_get_contents", {"courseid": int(course_id)})
        return res if isinstance(res, list) else []

    def get_upcoming_calendar_events(self) -> list[dict[str, Any]]:
        res = self.call("core_calendar_get_calendar_upcoming_view")
        if isinstance(res, dict) and isinstance(res.get("events"), list):
            return res["events"]
        return []

    def get_course_grades(self, course_id: int, user_id: Optional[int] = None) -> list[dict[str, Any]]:
        uid = user_id or self.get_site_info().get("userid")
        if not uid:
            return []
        res = self.call("gradereport_user_get_grade_items", {"courseid": int(course_id), "userid": int(uid)})
        tables = res.get("usergrades", []) if isinstance(res, dict) else []
        if not tables:
            return []
        return list(tables[0].get("gradeitems") or [])

    def get_course_announcements(self, course_id: int, *, limit: int = 6) -> list[dict[str, Any]]:
        forums = self.call("mod_forum_get_forums_by_courses", {"courseids[0]": int(course_id)})
        if not isinstance(forums, list) or not forums:
            return []
        ordered = sorted(forums, key=lambda f: (0 if f.get("type") == "news" else 1))
        discussions_out: list[dict[str, Any]] = []
        for f in ordered[:2]:
            fid = f.get("id")
            if not fid:
                continue
            res = self.call("mod_forum_get_forum_discussions", {"forumid": int(fid), "perpage": max(1, min(15, int(limit)))})
            for d in (res.get("discussions") or []) if isinstance(res, dict) else []:
                discussions_out.append({
                    "forum": f.get("name", "Forum"),
                    "subject": d.get("subject") or d.get("name") or "(No subject)",
                    "author": d.get("userfullname") or "",
                    "posted_at": _ts_to_local_str(d.get("timemodified") or d.get("created")),
                    "message": strip_html(d.get("message") or "")[:900],
                })
                if len(discussions_out) >= limit:
                    return discussions_out
        return discussions_out

    def download_file(self, fileurl: str, destination: Path) -> Path:
        self._require_configured()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with self._session.get(fileurl, params={"token": self.token}, stream=True, timeout=60) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if not resp.ok or "text/html" in ctype:
                raise RuntimeError(f"Moodle did not return a downloadable file (HTTP {resp.status_code}).")
            with destination.open("wb") as out:
                for chunk in resp.iter_content(chunk_size=16384):
                    if chunk:
                        out.write(chunk)
        return destination

    def upload_draft_file(self, local_path: Path) -> dict[str, Any]:
        self._require_configured()
        if not local_path.is_file():
            raise FileNotFoundError(f"Local file not found: {local_path}")
        with local_path.open("rb") as fh:
            res = self._session.post(
                self.upload_url,
                params={"token": self.token, "filearea": "draft", "itemid": 0},
                files={"file_1": (local_path.name, fh, "application/octet-stream")},
                timeout=90,
            )
        if not res.ok:
            raise RuntimeError(f"Moodle file upload returned HTTP {res.status_code}.")
        data = res.json()
        if isinstance(data, dict) and (data.get("error") or data.get("exception")):
            raise RuntimeError(str(data.get("error") or data.get("message") or "Upload rejected by Moodle."))
        if not isinstance(data, list) or not data or not data[0].get("itemid"):
            raise RuntimeError("Moodle upload response did not contain a draft itemid.")
        return dict(data[0])

    def save_submission_draft(self, assign_id: int, draft_itemid: int) -> dict[str, Any]:
        """Attach uploaded draft area to an assignment WITHOUT finalizing/locking for grading."""
        res = self.call(
            "mod_assign_save_submission",
            {
                "assignmentid": int(assign_id),
                "plugindata[files_filemanager]": int(draft_itemid),
            },
            method="POST",
        )
        return res if isinstance(res, dict) else {"warnings": res if isinstance(res, list) else []}


class MoodleService:
    """High-level coordinator integrating ``MoodleClient`` with UniMate's SQLite + FTS5 store."""

    def __init__(
        self,
        *,
        config: UniMateConfig,
        memory: MemoryStore,
        client_factory: Optional[Any] = None,
    ) -> None:
        self.config = config
        self.memory = memory
        self.config_path = Path(config.data_dir) / "moodle_config.json"
        self.downloads_dir = Path(config.data_dir) / "moodle_downloads"
        self._sync_lock = threading.Lock()
        self._client_factory = client_factory

    def get_connection_config(self) -> dict[str, str]:
        file_cfg: dict[str, Any] = {}
        if self.config_path.is_file():
            try:
                file_cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
            except Exception as exc:
                log.warning("Could not parse %s: %s", self.config_path.name, exc)
        return {
            "moodle_url": str(file_cfg.get("moodle_url") or self.config.moodle_url or "").strip().rstrip("/"),
            "username": str(file_cfg.get("username") or self.config.moodle_username or "").strip(),
            "token": str(file_cfg.get("token") or self.config.moodle_token or "").strip(),
            "service": str(file_cfg.get("service") or self.config.moodle_service or "moodle_mobile_app").strip(),
        }

    def save_connection_config(
        self,
        *,
        moodle_url: str,
        token: str,
        username: str = "",
        service: str = "moodle_mobile_app",
    ) -> dict[str, str]:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        existing = self.get_connection_config()
        payload = {
            "moodle_url": (moodle_url or existing["moodle_url"]).strip().rstrip("/"),
            "username": (username if username is not None else existing["username"]).strip(),
            "token": (token if token.strip() else existing["token"]).strip(),
            "service": (service or existing["service"] or "moodle_mobile_app").strip(),
        }
        self.config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return {
            "moodle_url": payload["moodle_url"],
            "username": payload["username"],
            "has_token": "true" if payload["token"] else "false",
            "service": payload["service"],
        }

    @property
    def is_configured(self) -> bool:
        c = self.get_connection_config()
        return bool(c["moodle_url"] and c["token"])

    def status_summary(self) -> dict[str, Any]:
        c = self.get_connection_config()
        courses = self.memory.list_courses()
        real_courses = [r for r in courses if r.get("source") == "moodle"]
        mats = self.memory.list_materials()
        cached_mats = [m for m in mats if m.get("is_cached")]
        return {
            "configured": bool(c["moodle_url"] and c["token"]),
            "moodle_url": c["moodle_url"],
            "username": c["username"],
            "last_sync": self.memory.get_pref("moodle_last_sync", ""),
            "student_name": self.memory.get_pref("moodle_student_name", ""),
            "site_name": self.memory.get_pref("moodle_site_name", ""),
            "synced_courses": len(real_courses),
            "total_courses_cached": len(courses),
            "open_deadlines": len(self.memory.list_deadlines()),
            "materials_cataloged": len(mats),
            "materials_downloaded": len(cached_mats),
        }

    def build_client(self) -> MoodleClient:
        if self._client_factory is not None:
            return self._client_factory()
        c = self.get_connection_config()
        return MoodleClient(c["moodle_url"], c["token"])

    def test_connection(self) -> dict[str, Any]:
        client = self.build_client()
        info = client.get_site_info()
        student = str(info.get("fullname") or info.get("username") or "Student")
        site = str(info.get("sitename") or client.moodle_url)
        self.memory.set_pref("moodle_student_name", student)
        self.memory.set_pref("moodle_site_name", site)
        return {"ok": True, "student_name": student, "site_name": site, "userid": info.get("userid")}

    def login_and_save_token(
        self,
        *,
        moodle_url: str,
        username: str,
        password: str,
        service: str = "moodle_mobile_app",
    ) -> dict[str, Any]:
        res = authenticate_moodle(moodle_url=moodle_url, username=username, password=password, service=service)
        if not res.get("success"):
            return res
        self.save_connection_config(
            moodle_url=res["moodle_url"],
            token=res["token"],
            username=res["username"],
            service=res["service"],
        )
        return {"success": True, "moodle_url": res["moodle_url"], "username": res["username"]}

    def _resolve_course_numeric_id(self, course_key: str) -> tuple[str, str]:
        row = self.memory.get_course_by_moodle_id_or_code(course_key)
        if row is not None and str(row.get("moodle_id", "")).isdigit():
            return str(row["moodle_id"]), str(row["code"])
        clean = (course_key or "").strip()
        if clean.isdigit():
            return clean, f"COURSE-{clean}"
        raise ValueError(f"Could not find a synced Moodle course matching '{course_key}'. Run moodle_sync first.")

    def sync(
        self,
        *,
        download_files: bool = False,
        index_catalog: bool = True,
        sync_calendar: bool = True,
        course_key: str = "",
    ) -> dict[str, Any]:
        """Sync courses, active-semester assignments, calendar events, and optionally download/index PDFs."""
        with self._sync_lock:
            client = self.build_client()
            site_info = client.get_site_info()
            uid = site_info.get("userid")
            student_name = str(site_info.get("fullname") or "Student")
            site_name = str(site_info.get("sitename") or "Moodle")
            courses = client.get_enrolled_courses(user_id=uid)

            active_ids = client.detect_active_course_ids(courses)
            id_to_code: dict[str, str] = {}
            for c in courses:
                cid = str(c.get("id"))
                short = (c.get("shortname") or f"COURSE-{cid}").strip()
                full = (c.get("fullname") or short).strip()
                url = f"{client.moodle_url}/course/view.php?id={cid}"
                row = self.memory.upsert_moodle_course(
                    moodle_id=cid,
                    code=short,
                    name=full,
                    url=url,
                    is_inprogress=(cid in active_ids),
                    enddate=int(c.get("enddate") or 0),
                )
                id_to_code[cid] = row["code"]

            self.memory.mark_inactive_moodle_courses(active_ids)

            synced_assignments = 0
            try:
                raw_assigns = client.get_course_assignments()
                for a in raw_assigns:
                    cid = str(a.get("course"))
                    if active_ids and cid not in active_ids:
                        continue
                    aid = str(a.get("id"))
                    due_str = _ts_to_local_str(a.get("duedate")) or "No due date"
                    intro = strip_html(a.get("intro") or "")[:1200]
                    cc = id_to_code.get(cid) or str(a.get("course_shortname") or f"COURSE-{cid}")
                    grade_raw = a.get("grade")
                    max_grade = str(grade_raw) if (grade_raw is not None and int(grade_raw) > 0) else ""
                    self.memory.upsert_moodle_assignment(
                        moodle_assign_id=aid,
                        moodle_course_id=cid,
                        course_code=cc,
                        title=str(a.get("name") or "Assignment"),
                        due_at=due_str,
                        notes=intro,
                        max_grade=max_grade,
                    )
                    synced_assignments += 1
            except Exception as exc:
                log.warning("Moodle assignment sync warning: %s", exc)

            synced_cal = 0
            if sync_calendar:
                try:
                    for ev in client.get_upcoming_calendar_events():
                        ev_id = ev.get("id")
                        ts_start = int(ev.get("timestart") or 0)
                        if not ev_id or ts_start <= 0:
                            continue
                        dur = max(1800, int(ev.get("timeduration") or 3600))
                        st_dt = datetime.fromtimestamp(ts_start)
                        en_dt = st_dt + timedelta(seconds=dur)
                        c_obj = ev.get("course") if isinstance(ev.get("course"), dict) else {}
                        cid = str(c_obj.get("id") or ev.get("courseid") or "")
                        cc = id_to_code.get(cid) or str(c_obj.get("shortname") or "")
                        self.memory.upsert_moodle_calendar_event(
                            event_id=f"mdl_ev_{ev_id}",
                            title=str(ev.get("name") or "Moodle Event"),
                            course_code=cc,
                            start_at=st_dt.strftime("%Y-%m-%d %H:%M"),
                            end_at=en_dt.strftime("%Y-%m-%d %H:%M"),
                            location=str(ev.get("location") or ""),
                            notes=strip_html(ev.get("description") or "")[:400],
                        )
                        synced_cal += 1
                except Exception as exc:
                    log.debug("Moodle calendar sync skipped: %s", exc)

            mat_stats = {"cataloged": 0, "downloaded": 0, "indexed_chunks": 0, "skipped_large": 0, "failed": 0}
            if index_catalog or download_files:
                if course_key.strip():
                    target_cid, target_cc = self._resolve_course_numeric_id(course_key)
                    targets = [(target_cid, target_cc)]
                else:
                    targets = [(cid, id_to_code[cid]) for cid in sorted(active_ids) if cid in id_to_code]
                for cid, cc in targets:
                    try:
                        st = self._sync_course_materials_locked(client, cid, cc, download_files=download_files)
                        for k in mat_stats:
                            mat_stats[k] += st.get(k, 0)
                    except Exception as exc:
                        mat_stats["failed"] += 1
                        log.warning("Material sync error for course %s: %s", cid, exc)

            now_s = datetime.now().isoformat(timespec="seconds")
            self.memory.set_pref("moodle_last_sync", now_s)
            self.memory.set_pref("moodle_student_name", student_name)
            self.memory.set_pref("moodle_site_name", site_name)
            return {
                "student_name": student_name,
                "site_name": site_name,
                "enrolled_courses": len(courses),
                "active_courses": len(active_ids),
                "synced_assignments": synced_assignments,
                "synced_calendar_events": synced_cal,
                **mat_stats,
            }

    def sync_course_materials(self, course_key: str, *, download_files: bool = True) -> dict[str, int]:
        with self._sync_lock:
            cid, cc = self._resolve_course_numeric_id(course_key)
            client = self.build_client()
            return self._sync_course_materials_locked(client, cid, cc, download_files=download_files)

    def _index_cached_file(self, mat_row: dict[str, Any], path: Path) -> int:
        from .retrieval import extract_pages_smart, index_source_with_embeddings

        try:
            pages, _ = extract_pages_smart(path, filename=mat_row["filename"])
        except Exception as exc:
            log.warning("Could not extract text from %s: %s", mat_row["filename"], exc)
            return 0
        if not pages:
            return 0
        chunk_count, _embedded = index_source_with_embeddings(
            self.memory,
            source_type="moodle_file",
            source_id=mat_row["id"],
            course_code=mat_row["course_code"],
            title=mat_row["filename"],
            pages=pages,
            config=self.config,
        )
        return chunk_count

    def _download_and_store_locked(
        self,
        client: MoodleClient,
        *,
        course_id: str,
        course_code: str,
        url: str,
        filename: str,
        section_name: str,
        module_name: str,
        remote_size: int,
        remote_mtime: int,
        previous: Optional[dict[str, Any]],
    ) -> tuple[dict[str, Any], bool, int]:
        """Download via staging + SHA-256 dedup + FTS5 indexing. Returns ``(row, downloaded, chunk_count)``."""
        self.downloads_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.downloads_dir) as stage_dir:
            staged = Path(stage_dir) / "download"
            client.download_file(url, staged)
            actual_size = staged.stat().st_size
            digest = _sha256_file(staged)

            if (
                previous
                and previous.get("sha256") == digest
                and previous.get("local_path")
                and Path(previous["local_path"]).is_file()
            ):
                row = self.memory.upsert_moodle_material(
                    course_code=course_code,
                    moodle_course_id=course_id,
                    url=url,
                    filename=filename,
                    section_name=section_name,
                    module_name=module_name,
                    local_path=previous["local_path"],
                    sha256=digest,
                    file_size=remote_size or actual_size,
                    timemodified=remote_mtime,
                    is_cached=True,
                    indexed=bool(previous.get("indexed")),
                )
                chunks = 0 if row.get("indexed") else self._index_cached_file(row, Path(row["local_path"]))
                if chunks > 0:
                    row = self.memory.upsert_moodle_material(
                        course_code=course_code,
                        moodle_course_id=course_id,
                        url=url,
                        filename=filename,
                        section_name=section_name,
                        module_name=module_name,
                        local_path=row["local_path"],
                        sha256=digest,
                        file_size=remote_size or actual_size,
                        timemodified=remote_mtime,
                        is_cached=True,
                        indexed=True,
                    )
                return row, False, chunks

            url_digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
            suffix = Path(filename).suffix
            if len(suffix) > 12 or (suffix and not suffix[1:].isalnum()):
                suffix = ""
            dest = self.downloads_dir / f"{course_id}_{url_digest}_{digest[:16]}{suffix}"
            staged.replace(dest)

            if previous and previous.get("local_path") and str(dest) != previous["local_path"]:
                _safe_unlink_inside(previous["local_path"], self.downloads_dir)

            row = self.memory.upsert_moodle_material(
                course_code=course_code,
                moodle_course_id=course_id,
                url=url,
                filename=filename,
                section_name=section_name,
                module_name=module_name,
                local_path=str(dest),
                sha256=digest,
                file_size=remote_size or actual_size,
                timemodified=remote_mtime,
                is_cached=True,
                indexed=False,
            )
            chunks = self._index_cached_file(row, dest)
            if chunks > 0:
                row = self.memory.upsert_moodle_material(
                    course_code=course_code,
                    moodle_course_id=course_id,
                    url=url,
                    filename=filename,
                    section_name=section_name,
                    module_name=module_name,
                    local_path=str(dest),
                    sha256=digest,
                    file_size=remote_size or actual_size,
                    timemodified=remote_mtime,
                    is_cached=True,
                    indexed=True,
                )
            return row, True, chunks

    def _sync_course_materials_locked(
        self,
        client: MoodleClient,
        course_id: str,
        course_code: str,
        *,
        download_files: bool,
    ) -> dict[str, int]:
        sections = client.get_course_contents(int(course_id))
        stats = {"cataloged": 0, "downloaded": 0, "indexed_chunks": 0, "skipped_large": 0, "failed": 0}
        seen_urls: set[str] = set()
        for sec in sections:
            sec_name = (sec.get("name") or "General").strip() or "General"
            for mod in sec.get("modules") or []:
                mod_name = (mod.get("name") or "").strip()
                for item in mod.get("contents") or []:
                    if item.get("type") != "file":
                        continue
                    fname = (item.get("filename") or "").strip()
                    url = (item.get("fileurl") or "").strip()
                    if not fname or not url or url in seen_urls:
                        continue
                    seen_urls.add(url)
                    stats["cataloged"] += 1
                    r_size = int(item.get("filesize") or 0)
                    r_mtime = int(item.get("timemodified") or 0)
                    prev = self.memory.get_material_by_url(url)

                    if not download_files:
                        already_cached = bool(prev and prev.get("is_cached") and prev.get("local_path") and Path(prev["local_path"]).is_file())
                        self.memory.upsert_moodle_material(
                            course_code=course_code,
                            moodle_course_id=course_id,
                            url=url,
                            filename=fname,
                            section_name=sec_name,
                            module_name=mod_name,
                            local_path=(prev or {}).get("local_path", "") if already_cached else "",
                            sha256=(prev or {}).get("sha256", ""),
                            file_size=r_size or int((prev or {}).get("file_size") or 0),
                            timemodified=r_mtime,
                            is_cached=already_cached,
                            indexed=bool((prev or {}).get("indexed")) if already_cached else False,
                        )
                        continue

                    if r_size > MAX_AUTO_DOWNLOAD_BYTES:
                        self.memory.upsert_moodle_material(
                            course_code=course_code,
                            moodle_course_id=course_id,
                            url=url,
                            filename=fname,
                            section_name=sec_name,
                            module_name=mod_name,
                            file_size=r_size,
                            timemodified=r_mtime,
                            is_cached=False,
                            indexed=False,
                        )
                        stats["skipped_large"] += 1
                        continue

                    # Fast-path unchanged check
                    if (
                        prev
                        and prev.get("is_cached")
                        and prev.get("local_path")
                        and Path(prev["local_path"]).is_file()
                        and r_mtime > 0
                        and int(prev.get("timemodified") or 0) == r_mtime
                        and (r_size == 0 or int(prev.get("file_size") or 0) == r_size)
                    ):
                        if not prev.get("indexed"):
                            ch = self._index_cached_file(prev, Path(prev["local_path"]))
                            if ch > 0:
                                stats["indexed_chunks"] += ch
                                self.memory.upsert_moodle_material(
                                    course_code=course_code,
                                    moodle_course_id=course_id,
                                    url=url,
                                    filename=fname,
                                    section_name=sec_name,
                                    module_name=mod_name,
                                    local_path=prev["local_path"],
                                    sha256=prev.get("sha256", ""),
                                    file_size=r_size or int(prev.get("file_size") or 0),
                                    timemodified=r_mtime,
                                    is_cached=True,
                                    indexed=True,
                                )
                        continue

                    try:
                        _, did_dl, ch = self._download_and_store_locked(
                            client,
                            course_id=course_id,
                            course_code=course_code,
                            url=url,
                            filename=fname,
                            section_name=sec_name,
                            module_name=mod_name,
                            remote_size=r_size,
                            remote_mtime=r_mtime,
                            previous=prev,
                        )
                        if did_dl:
                            stats["downloaded"] += 1
                        stats["indexed_chunks"] += ch
                    except Exception as exc:
                        stats["failed"] += 1
                        log.warning("Failed downloading Moodle file %r: %s", fname, exc)

        if stats["failed"] == 0:
            self.memory.mark_course_synced(course_id)
        return stats

    def download_single_material(self, material_id: str) -> tuple[dict[str, Any], int]:
        with self._sync_lock:
            rec = self.memory.get_material_by_id(material_id)
            if rec is None:
                raise ValueError(f"Material '{material_id}' not found. Call moodle_list_materials first.")
            url = rec.get("url") or ""
            if not url.startswith(("http://", "https://")):
                raise ValueError(f"Material '{rec['filename']}' does not have a live Moodle download URL.")
            client = self.build_client()
            row, _, chunks = self._download_and_store_locked(
                client,
                course_id=str(rec.get("moodle_course_id") or "0"),
                course_code=str(rec.get("course_code") or "GEN"),
                url=url,
                filename=str(rec["filename"]),
                section_name=str(rec.get("section_name") or "General"),
                module_name=str(rec.get("module_name") or ""),
                remote_size=int(rec.get("file_size") or 0),
                remote_mtime=int(rec.get("timemodified") or 0),
                previous=rec,
            )
            return row, chunks

    def get_assignment_details(self, assign_id: str) -> dict[str, Any]:
        clean_id = str(assign_id or "").strip()
        if clean_id.startswith("mdl_a_"):
            clean_id = clean_id[6:]
        if not clean_id.isdigit():
            raise ValueError(f"Expected numeric Moodle assignment ID (got '{assign_id}').")
        client = self.build_client()
        raw = client.get_submission_status(int(clean_id))
        last_attempt = raw.get("lastattempt") or {}
        submission = last_attempt.get("submission") or {}
        feedback = raw.get("feedback") or {}
        status = str(submission.get("status") or "new")
        grading_status = str(last_attempt.get("gradingstatus") or "")
        grade_display = strip_html(str(feedback.get("gradefordisplay") or ""))
        files: list[str] = []
        for plugin in submission.get("plugins") or []:
            for area in plugin.get("fileareas") or []:
                for f in area.get("files") or []:
                    if f.get("filename"):
                        files.append(str(f["filename"]))
        return {
            "moodle_assign_id": clean_id,
            "submission_status": status,
            "grading_status": grading_status,
            "can_submit": bool(last_attempt.get("cansubmit", False)),
            "can_edit": bool(last_attempt.get("canedit", False)),
            "locked": bool(last_attempt.get("locked", False)),
            "submitted_files": files,
            "grade": grade_display,
            "timemodified": _ts_to_local_str(submission.get("timemodified")),
        }

    def get_course_announcements(self, course_key: str, *, limit: int = 6) -> list[dict[str, Any]]:
        cid, _ = self._resolve_course_numeric_id(course_key)
        return self.build_client().get_course_announcements(int(cid), limit=limit)

    def get_course_grades(self, course_key: str) -> list[dict[str, Any]]:
        cid, _ = self._resolve_course_numeric_id(course_key)
        raw_items = self.build_client().get_course_grades(int(cid))
        out: list[dict[str, Any]] = []
        for g in raw_items:
            name = strip_html(str(g.get("itemname") or g.get("itemtype") or ""))
            if not name:
                continue
            out.append({
                "item": name,
                "grade": strip_html(str(g.get("gradeformatted") or "")),
                "range": strip_html(str(g.get("rangeformatted") or "")),
                "percentage": strip_html(str(g.get("percentageformatted") or "")),
                "weight": strip_html(str(g.get("weightformatted") or "")),
                "feedback": strip_html(str(g.get("feedback") or ""))[:300],
            })
        return out

    def submit_assignment_draft(self, *, assign_id: str, file_path: str) -> dict[str, Any]:
        clean_id = str(assign_id or "").strip()
        if clean_id.startswith("mdl_a_"):
            clean_id = clean_id[6:]
        if not clean_id.isdigit():
            raise ValueError(f"Expected numeric Moodle assignment ID (got '{assign_id}').")
        local_path = Path(file_path).expanduser().resolve()
        if not local_path.is_file():
            raise FileNotFoundError(f"Local file not found: {local_path}")
        client = self.build_client()
        uploaded = client.upload_draft_file(local_path)
        itemid = int(uploaded["itemid"])
        save_res = client.save_submission_draft(int(clean_id), itemid)
        return {
            "moodle_assign_id": clean_id,
            "filename": local_path.name,
            "file_size_bytes": local_path.stat().st_size,
            "draft_itemid": itemid,
            "warnings": save_res.get("warnings", []),
            "status": "draft_saved_on_moodle",
        }

    # -- Messaging & forum (member A tools) ------------------------------------
    # Read calls here never mark anything as read on Moodle.

    def current_user_id(self) -> int:
        info = self.build_client().get_site_info()
        uid = info.get("userid")
        if not uid:
            raise RuntimeError("Moodle did not return the current user id.")
        return int(uid)

    def get_self_conversation_id(self) -> int:
        """ID of the user's private 'self' conversation (notes to yourself; notifies nobody)."""
        client = self.build_client()
        uid = int(client.get_site_info().get("userid") or 0)
        res = client.call("core_message_get_self_conversation", {"userid": uid})
        cid = res.get("id") if isinstance(res, dict) else None
        if not cid:
            raise RuntimeError("Could not find your Moodle self-conversation.")
        return int(cid)

    @staticmethod
    def _conversation_title(conv: dict[str, Any], my_uid: int) -> str:
        if conv.get("name"):
            return strip_html(str(conv["name"]))
        others = [m for m in conv.get("members") or [] if int(m.get("id") or 0) != my_uid]
        if not others:
            return "Yourself (private notes)"
        return ", ".join(str(m.get("fullname") or f"User {m.get('id')}") for m in others)

    def list_conversations(self, *, limit: int = 15) -> list[dict[str, Any]]:
        client = self.build_client()
        uid = int(client.get_site_info().get("userid") or 0)
        res = client.call(
            "core_message_get_conversations",
            {"userid": uid, "limitfrom": 0, "limitnum": max(1, min(50, int(limit))), "mergeself": 1},
        )
        out: list[dict[str, Any]] = []
        for conv in (res.get("conversations") or []) if isinstance(res, dict) else []:
            msgs = conv.get("messages") or []
            last = msgs[0] if msgs else {}
            out.append({
                "conversation_id": str(conv.get("id")),
                "with": self._conversation_title(conv, uid),
                "type": {1: "individual", 2: "group", 3: "self"}.get(int(conv.get("type") or 0), "other"),
                "unread_count": int(conv.get("unreadcount") or 0),
                "last_message": strip_html(str(last.get("text") or ""))[:200],
                "last_message_at": _ts_to_local_str(last.get("timecreated")),
            })
        return out

    def get_conversation_messages(self, conversation_id: str, *, limit: int = 20) -> dict[str, Any]:
        cid = str(conversation_id or "").strip()
        if not cid.isdigit():
            raise ValueError(f"Expected numeric conversation_id (got '{conversation_id}').")
        client = self.build_client()
        uid = int(client.get_site_info().get("userid") or 0)
        res = client.call(
            "core_message_get_conversation_messages",
            {"currentuserid": uid, "convid": int(cid), "limitfrom": 0,
             "limitnum": max(1, min(50, int(limit))), "newest": 1},
        )
        members = {int(m.get("id") or 0): str(m.get("fullname") or "") for m in (res.get("members") or [])}
        messages = []
        for m in res.get("messages") or []:
            sender = int(m.get("useridfrom") or 0)
            messages.append({
                "from": "me" if sender == uid else (members.get(sender) or f"User {sender}"),
                "text": strip_html(str(m.get("text") or ""))[:1500],
                "sent_at": _ts_to_local_str(m.get("timecreated")),
            })
        return {"conversation_id": cid, "messages": messages}

    def send_to_conversation(self, conversation_id: str, text: str) -> dict[str, Any]:
        cid = str(conversation_id or "").strip()
        if not cid.isdigit():
            raise ValueError(f"Expected numeric conversation_id (got '{conversation_id}').")
        body = html.escape(str(text or "").strip()).replace("\n", "<br>")
        if not body:
            raise ValueError("Message text is empty.")
        res = self.build_client().call(
            "core_message_send_messages_to_conversation",
            {"conversationid": int(cid), "messages[0][text]": body, "messages[0][textformat]": 1},
            method="POST",
        )
        sent = res[0] if isinstance(res, list) and res else {}
        return {"conversation_id": cid, "message_id": str(sent.get("id") or ""),
                "sent_at": _ts_to_local_str(sent.get("timecreated"))}

    def list_forum_discussions(self, course_key: str, *, limit: int = 10, query: str = "") -> list[dict[str, Any]]:
        cid, _ = self._resolve_course_numeric_id(course_key)
        client = self.build_client()
        forums = client.call("mod_forum_get_forums_by_courses", {"courseids[0]": int(cid)})
        needle = (query or "").strip().lower()
        out: list[dict[str, Any]] = []
        for f in forums if isinstance(forums, list) else []:
            if not f.get("id"):
                continue
            res = client.call("mod_forum_get_forum_discussions", {"forumid": int(f["id"]), "perpage": 25})
            for d in (res.get("discussions") or []) if isinstance(res, dict) else []:
                subject = str(d.get("subject") or d.get("name") or "(No subject)")
                preview = strip_html(str(d.get("message") or ""))
                if needle and needle not in subject.lower() and needle not in preview.lower():
                    continue
                out.append({
                    "discussion_id": str(d.get("discussion") or ""),
                    "forum": f.get("name", "Forum"),
                    "forum_type": str(f.get("type") or ""),
                    "subject": subject,
                    "author": d.get("userfullname") or "",
                    "replies": int(d.get("numreplies") or 0),
                    "last_activity": _ts_to_local_str(d.get("timemodified") or d.get("created")),
                    "preview": preview[:300],
                })
        out.sort(key=lambda r: r["last_activity"], reverse=True)
        return out[: max(1, min(30, int(limit)))]

    def get_discussion_posts(self, discussion_id: str, *, limit: int = 30) -> list[dict[str, Any]]:
        did = str(discussion_id or "").strip()
        if not did.isdigit():
            raise ValueError(f"Expected numeric discussion_id (got '{discussion_id}').")
        res = self.build_client().call(
            "mod_forum_get_discussion_posts",
            {"discussionid": int(did), "sortby": "created", "sortdirection": "ASC"},
        )
        posts = []
        for p in (res.get("posts") or []) if isinstance(res, dict) else []:
            author = p.get("author") or {}
            posts.append({
                "post_id": str(p.get("id") or ""),
                "reply_to_post_id": str(p.get("parentid") or "") or None,
                "subject": strip_html(str(p.get("subject") or "")),
                "author": author.get("fullname") or "",
                "posted_at": _ts_to_local_str(p.get("timecreated")),
                "message": strip_html(str(p.get("message") or ""))[:1500],
            })
        return posts[: max(1, min(100, int(limit)))]

    def reply_to_forum_post(self, post_id: str, *, subject: str, message: str) -> dict[str, Any]:
        pid = str(post_id or "").strip()
        if not pid.isdigit():
            raise ValueError(f"Expected numeric post_id (got '{post_id}').")
        body = html.escape(str(message or "").strip()).replace("\n", "<br>")
        if not body:
            raise ValueError("Reply message is empty.")
        res = self.build_client().call(
            "mod_forum_add_discussion_post",
            {"postid": int(pid), "subject": str(subject or "Re:").strip() or "Re:", "message": body},
            method="POST",
        )
        return {"reply_to_post_id": pid, "new_post_id": str((res or {}).get("postid") or "")}

    # -- Study info (member B tools) ---------------------------------------------
    # All read-only. None of these calls mark notifications as read or start quiz attempts.

    STAFF_ROLES = {"editingteacher", "teacher", "manager", "coursecreator", "ta", "tutor", "assistant"}

    def _course_ids(self, course_key: str = "") -> list[tuple[str, str]]:
        """(moodle id, code) for one course, or for every in-progress course when course_key is empty."""
        if (course_key or "").strip():
            return [self._resolve_course_numeric_id(course_key)]
        rows = [r for r in self.memory.list_courses(active_only=True) if str(r.get("moodle_id", "")).isdigit()]
        if not rows:
            raise ValueError("No current courses synced yet. Run moodle_sync first.")
        return [(str(r["moodle_id"]), str(r["code"])) for r in rows]

    def get_notifications(self, *, limit: int = 20, unread_only: bool = False) -> dict[str, Any]:
        client = self.build_client()
        uid = int(client.get_site_info().get("userid") or 0)
        res = client.call("message_popup_get_popup_notifications",
                          {"useridto": uid, "newestfirst": 1, "limit": max(1, min(50, int(limit))), "offset": 0})
        out = []
        for n in (res.get("notifications") or []) if isinstance(res, dict) else []:
            is_read = bool(n.get("read"))
            if unread_only and is_read:
                continue
            out.append({
                "subject": strip_html(str(n.get("subject") or "")),
                "text": strip_html(str(n.get("smallmessage") or n.get("fullmessage") or ""))[:400],
                "from": str(n.get("component") or "").replace("mod_", ""),
                "type": str(n.get("eventtype") or ""),
                "time": _ts_to_local_str(n.get("timecreated")),
                "read": is_read,
                "link": str(n.get("contexturl") or ""),
            })
        unread = res.get("unreadcount") if isinstance(res, dict) else None
        return {"notifications": out, "unread_count": int(unread if unread is not None else sum(not n["read"] for n in out))}

    def list_quizzes(self, course_key: str = "") -> list[dict[str, Any]]:
        courses = self._course_ids(course_key)
        code_by_id = {cid: code for cid, code in courses}
        params = {f"courseids[{i}]": int(cid) for i, (cid, _) in enumerate(courses)}
        res = self.build_client().call("mod_quiz_get_quizzes_by_courses", params)
        out = []
        for q in (res.get("quizzes") or []) if isinstance(res, dict) else []:
            out.append({
                "quiz_id": str(q.get("id") or ""),
                "course_code": code_by_id.get(str(q.get("course")), str(q.get("course") or "")),
                "name": strip_html(str(q.get("name") or "")),
                "opens": _ts_to_local_str(q.get("timeopen")),
                "closes": _ts_to_local_str(q.get("timeclose")),
                "time_limit_min": int(q.get("timelimit") or 0) // 60,
                "attempts_allowed": int(q.get("attempts") or 0),  # 0 = unlimited
                "max_grade": q.get("grade"),
            })
        out.sort(key=lambda r: (r["closes"] or "9999", r["name"]))
        return out

    def get_quiz_attempts(self, quiz_id: str) -> dict[str, Any]:
        qid = str(quiz_id or "").strip()
        if not qid.isdigit():
            raise ValueError(f"Expected numeric quiz_id from moodle_list_quizzes (got '{quiz_id}').")
        client = self.build_client()
        res = client.call("mod_quiz_get_user_attempts", {"quizid": int(qid), "status": "all", "includepreviews": 0})
        attempts = [{
            "attempt": int(a.get("attempt") or 0),
            "state": str(a.get("state") or ""),
            "started": _ts_to_local_str(a.get("timestart")),
            "finished": _ts_to_local_str(a.get("timefinish")),
            "raw_score": a.get("sumgrades"),
        } for a in ((res.get("attempts") or []) if isinstance(res, dict) else [])]
        best = client.call("mod_quiz_get_user_best_grade", {"quizid": int(qid)})
        has = bool(isinstance(best, dict) and best.get("hasgrade"))
        return {"quiz_id": qid, "attempts": attempts, "best_grade": best.get("grade") if has else None}

    def list_course_staff(self, course_key: str) -> dict[str, Any]:
        """Teachers and assistants of a course. Students are only counted: their details never leave Moodle."""
        cid, code = self._resolve_course_numeric_id(course_key)
        res = self.build_client().call("core_enrol_get_enrolled_users", {"courseid": int(cid)})
        staff, students = [], 0
        for u in res if isinstance(res, list) else []:
            roles = {str(r.get("shortname") or "").lower() for r in u.get("roles") or []}
            if roles & self.STAFF_ROLES:
                staff.append({"name": u.get("fullname") or "", "roles": sorted(roles & self.STAFF_ROLES),
                              "email": u.get("email") or ""})
            else:
                students += 1
        return {"course_code": code, "staff": staff, "student_count": students}

    def get_completion_status(self, course_key: str) -> dict[str, Any]:
        cid, code = self._resolve_course_numeric_id(course_key)
        client = self.build_client()
        uid = int(client.get_site_info().get("userid") or 0)
        res = client.call("core_completion_get_activities_completion_status", {"courseid": int(cid), "userid": uid})
        names = {}
        for sec in client.get_course_contents(int(cid)):
            for m in sec.get("modules") or []:
                names[int(m.get("id") or 0)] = (strip_html(str(m.get("name") or "")), str(sec.get("name") or ""))
        state_txt = {0: "not done", 1: "done", 2: "passed", 3: "failed"}
        items = []
        for s in (res.get("statuses") or []) if isinstance(res, dict) else []:
            cm = int(s.get("cmid") or 0)
            name, section = names.get(cm, (f"Activity {cm}", ""))
            items.append({"name": name, "section": section, "type": str(s.get("modname") or ""),
                          "status": state_txt.get(int(s.get("state") or 0), "not done"),
                          "completed_at": _ts_to_local_str(s.get("timecompleted")),
                          "manual": int(s.get("tracking") or 0) == 1})
        done = sum(i["status"] in ("done", "passed") for i in items)
        return {"course_code": code, "done": done, "total": len(items), "activities": items}
