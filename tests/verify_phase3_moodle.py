"""Verification suite for real Moodle Mobile WebService integration & PyMuPDF FTS5 indexing."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import UniMateConfig
from core.events import EventBus
from core.memory import MemoryStore
from core.moodle import MAX_AUTO_DOWNLOAD_BYTES, MoodleClient, MoodleService
from core.policy import PolicyEngine
from core.tools import ToolRegistry
from tools import build_moodle_tools, build_workspace_tools


def _make_sample_pdf_bytes() -> bytes:
    import fitz  # type: ignore[import-untyped]
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Week 4 Data Science Slides - Bias Variance Decomposition.")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "UniqueEigenvalueTheorem: Symmetric matrices have real orthogonal eigenvectors.")
    data = doc.tobytes()
    doc.close()
    return data


class _FakeResponse:
    def __init__(self, *, json_data: Any = None, content: bytes = b"", status_code: int = 200, content_type: str = "application/json"):
        self._json = json_data
        self._content = content
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self.headers = {"Content-Type": content_type}

    def json(self) -> Any:
        return self._json

    def iter_content(self, chunk_size: int = 16384):
        for i in range(0, len(self._content), chunk_size):
            yield self._content[i : i + chunk_size]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _MockMoodleSession:
    def __init__(self, pdf_bytes: bytes) -> None:
        self.pdf_bytes = pdf_bytes
        self.calls: list[tuple[str, str, dict]] = []
        self.file_downloads = 0
        self.uploads = 0
        self.now = int(time.time())

    def get(self, url: str, params: dict | None = None, stream: bool = False, timeout: float = 25.0):
        params = dict(params or {})
        if "pluginfile.php" in url:
            self.file_downloads += 1
            return _FakeResponse(content=self.pdf_bytes, content_type="application/pdf")

        fn = params.get("wsfunction", "")
        self.calls.append(("GET", fn, params))
        if fn == "core_webservice_get_site_info":
            return _FakeResponse(json_data={"userid": 42, "fullname": "Amin Ellouzi", "sitename": "Uni Moodle"})
        if fn == "core_enrol_get_users_courses":
            return _FakeResponse(json_data=[
                {"id": 101, "shortname": "DS202", "fullname": "2026/09 Data Science", "enddate": self.now + 86400 * 60},
                {"id": 102, "shortname": "OLD101", "fullname": "2024/09 Old Course", "enddate": self.now - 86400 * 400},
            ])
        if fn == "core_course_get_enrolled_courses_by_timeline_classification":
            cls = params.get("classification")
            if cls == "inprogress":
                return _FakeResponse(json_data={"courses": [{"id": 101}]})
            return _FakeResponse(json_data={"courses": []})
        if fn == "mod_assign_get_assignments":
            return _FakeResponse(json_data={"courses": [
                {
                    "id": 101,
                    "shortname": "DS202",
                    "fullname": "2026/09 Data Science",
                    "assignments": [{
                        "id": 9001,
                        "course": 101,
                        "name": "Project 2: Regression Report",
                        "duedate": self.now + 86400 * 4,
                        "grade": 100,
                        "intro": "<p>Submit a <b>PDF</b> covering EDA, OLS, and CV.</p>",
                    }],
                },
                {
                    "id": 102,
                    "shortname": "OLD101",
                    "fullname": "2024/09 Old Course",
                    "assignments": [{"id": 8888, "course": 102, "name": "Ancient HW", "duedate": self.now - 86400 * 400}],
                },
            ]})
        if fn == "core_calendar_get_calendar_upcoming_view":
            return _FakeResponse(json_data={"events": [{
                "id": 555,
                "name": "DS202 Quiz 1",
                "timestart": self.now + 7200,
                "timeduration": 3600,
                "location": "Lab A",
                "description": "<p>Bring laptop</p>",
                "course": {"id": 101, "shortname": "DS202"},
            }]})
        if fn == "core_course_get_contents":
            return _FakeResponse(json_data=[{
                "name": "Week 4",
                "modules": [{
                    "name": "Week 4 Slides",
                    "contents": [
                        {
                            "type": "file",
                            "filename": "DS202_Week4.pdf",
                            "fileurl": "https://moodle.test/webservice/pluginfile.php/101/DS202_Week4.pdf",
                            "filesize": len(self.pdf_bytes),
                            "timemodified": 1700000100,
                        },
                        {
                            "type": "file",
                            "filename": "HugeLectureVideo.mp4",
                            "fileurl": "https://moodle.test/webservice/pluginfile.php/101/HugeLectureVideo.mp4",
                            "filesize": MAX_AUTO_DOWNLOAD_BYTES + 1024,
                            "timemodified": 1700000100,
                        },
                    ],
                }],
            }])
        if fn == "mod_assign_get_submission_status":
            return _FakeResponse(json_data={
                "lastattempt": {
                    "cansubmit": True,
                    "canedit": True,
                    "locked": False,
                    "gradingstatus": "notgraded",
                    "submission": {
                        "status": "draft",
                        "timemodified": self.now - 300,
                        "plugins": [{"fileareas": [{"files": [{"filename": "old_draft.pdf"}]}]}],
                    },
                },
                "feedback": {"gradefordisplay": "88 / 100"},
            })
        if fn == "mod_forum_get_forums_by_courses":
            return _FakeResponse(json_data=[
                {"id": 11, "name": "General Chat", "type": "general"},
                {"id": 10, "name": "Announcements", "type": "news"},
            ])
        if fn == "mod_forum_get_forum_discussions":
            return _FakeResponse(json_data={"discussions": [{
                "subject": "Room change Friday",
                "userfullname": "Prof. Nadia",
                "timemodified": self.now - 600,
                "message": "<p>Moved to <b>Room B12</b>.</p>",
            }]})
        if fn == "gradereport_user_get_grade_items":
            return _FakeResponse(json_data={"usergrades": [{"gradeitems": [
                {"itemname": "Lab 1", "gradeformatted": "18.5", "rangeformatted": "0-20", "percentageformatted": "92.5%", "weightformatted": "15%", "feedback": "<p>Great work!</p>"},
            ]}]})
        raise AssertionError(f"Unexpected GET wsfunction: {fn}")

    def post(self, url: str, params=None, data=None, files=None, timeout: float = 25.0):
        if "upload.php" in url:
            self.uploads += 1
            return _FakeResponse(json_data=[{"itemid": 777123, "filename": "report.pdf"}])
        data = dict(data or {})
        fn = data.get("wsfunction", "")
        self.calls.append(("POST", fn, data))
        assert fn != "mod_assign_submit_for_grading", "NEVER lock/finalize submission automatically!"
        if fn == "mod_assign_save_submission":
            assert int(data["assignmentid"]) == 9001
            assert int(data["plugindata[files_filemanager]"]) == 777123
            return _FakeResponse(json_data=[])
        raise AssertionError(f"Unexpected POST wsfunction: {fn}")


def test_moodle_full_sync_pdf_index_and_gated_upload() -> None:
    pdf_bytes = _make_sample_pdf_bytes()
    mock_sess = _MockMoodleSession(pdf_bytes)

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        cfg = UniMateConfig(
            root_dir=ROOT,
            data_dir=tdir,
            db_path=tdir / "moodle_test.db",
            provider="unconfigured",
            moodle_url="https://moodle.test",
            moodle_token="fake-token",
        )
        mem = MemoryStore(cfg.db_path)
        user_note = mem.save_note(course_code="PERSONAL", title="KeepMyNote", content_md="Do not erase user notes.")

        svc = MoodleService(
            config=cfg,
            memory=mem,
            client_factory=lambda: MoodleClient("https://moodle.test", "fake-token", session=mock_sess),
        )
        bus = EventBus()
        reg = ToolRegistry()
        reg.register_many(build_moodle_tools(mem, svc))
        reg.register_many(build_workspace_tools(mem))
        pol = PolicyEngine(mem, reg, bus)

        # 1. Fast metadata sync clears placeholder CS301 but keeps user note & skips old course assignment
        s1 = pol.execute_or_queue("moodle_sync", {"download_files": False}, run_id="r", step=1)
        assert s1.status == "executed", s1.summary
        assert s1.llm_payload["data"]["active_courses"] == 1
        assert s1.llm_payload["data"]["synced_assignments"] == 1
        assert s1.llm_payload["data"]["synced_calendar_events"] == 1
        assert mock_sess.file_downloads == 0
        assert any(n["id"] == user_note["id"] for n in mem.list_notes())
        assert not any(c["code"] == "CS301" for c in mem.list_courses())

        # 2. Full course download -> fetches PDF, skips >50MB video, indexes PDF page-by-page in FTS5!
        dl = pol.execute_or_queue("moodle_download_material", {"course_code": "DS202"}, run_id="r", step=2)
        assert dl.status == "executed", dl.summary
        assert dl.llm_payload["data"]["downloaded"] == 1
        assert dl.llm_payload["data"]["skipped_large"] == 1
        assert dl.llm_payload["data"]["indexed_chunks"] == 2
        assert mock_sess.file_downloads == 1

        # Re-sync unchanged -> hits fast-path, ZERO duplicate download!
        dl2 = pol.execute_or_queue("moodle_download_material", {"course_code": "DS202"}, run_id="r", step=3)
        assert dl2.llm_payload["data"]["downloaded"] == 0 and mock_sess.file_downloads == 1

        # FTS5 course_search finds exact Page 2 citation from downloaded PDF!
        srch = pol.execute_or_queue("course_search", {"query": "UniqueEigenvalueTheorem", "course_code": "DS202"}, run_id="r", step=4)
        hits = srch.llm_payload["data"]["hits"]
        assert len(hits) == 1 and hits[0]["locator"] == "Page 2"

        # 3. document_read_pages works by material_id AND standalone local .ipynb!
        mats = pol.execute_or_queue("moodle_list_materials", {"course_code": "DS202"}, run_id="r", step=5).llm_payload["data"]["materials"]
        pdf_mat = next(m for m in mats if m["filename"] == "DS202_Week4.pdf")
        rd = pol.execute_or_queue("document_read_pages", {"material_id": pdf_mat["material_id"], "start_page": 2, "max_pages": 1}, run_id="r", step=6)
        assert rd.status == "executed" and "UniqueEigenvalueTheorem" in rd.llm_payload["data"]["pages"][0]["text"]

        nb_path = tdir / "lab.ipynb"
        nb_path.write_text(json.dumps({"cells": [{"cell_type": "code", "source": ["import numpy as np\n", "print(42)"]}]}), encoding="utf-8")
        rd_nb = pol.execute_or_queue("document_read_pages", {"file_path": str(nb_path)}, run_id="r", step=7)
        assert rd_nb.status == "executed" and "print(42)" in rd_nb.llm_payload["data"]["pages"][0]["text"]

        # 4. Assignment status, announcements & grades
        det = pol.execute_or_queue("moodle_get_assignment_details", {"assign_id": "9001"}, run_id="r", step=8)
        assert det.status == "executed" and det.llm_payload["data"]["submission_status"] == "draft"
        assert det.llm_payload["data"]["grade"] == "88 / 100"

        ann = pol.execute_or_queue("moodle_get_announcements", {"course_code": "DS202"}, run_id="r", step=9)
        assert ann.status == "executed" and ann.llm_payload["data"]["announcements"][0]["forum"] == "Announcements"
        assert "Room B12" in ann.llm_payload["data"]["announcements"][0]["message"]

        grd = pol.execute_or_queue("moodle_get_grades", {"course_code": "DS202"}, run_id="r", step=10)
        assert grd.status == "executed" and grd.llm_payload["data"]["grades"][0]["percentage"] == "92.5%"

        # 5. Draft submission strictly paused behind CONFIRM approval gate!
        draft_pdf = tdir / "DS202_Project2.pdf"
        draft_pdf.write_bytes(pdf_bytes)
        sub = pol.execute_or_queue(
            "moodle_submit_draft",
            {"assign_id": "9001", "file_path": str(draft_pdf), "course_code": "DS202", "assignment_title": "Project 2"},
            run_id="r",
            step=11,
        )
        assert sub.status == "pending_approval" and sub.approval is not None
        assert mock_sess.uploads == 0

        ap = pol.approve(sub.approval["id"])
        assert ap.status == "executed" and mock_sess.uploads == 1
        assert ap.llm_payload["data"]["draft_itemid"] == 777123
        assert ap.llm_payload["data"]["status"] == "draft_saved_on_moodle"
        mem.close()
    print("[PASS] test_moodle_full_sync_pdf_index_and_gated_upload")


def test_config_file_persistence() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        cfg = UniMateConfig(root_dir=ROOT, data_dir=tdir, db_path=tdir / "c.db", provider="unconfigured")
        mem = MemoryStore(cfg.db_path)
        svc = MoodleService(config=cfg, memory=mem)
        assert svc.is_configured is False
        svc.save_connection_config(moodle_url="https://l.xmu.edu.my/", token="secret-tok-123", username="stu1")
        assert svc.is_configured is True
        # Blank token update keeps existing saved token!
        svc.save_connection_config(moodle_url="https://l.xmu.edu.my", token="", username="stu1")
        assert svc.get_connection_config()["token"] == "secret-tok-123"
        mem.close()
    print("[PASS] test_config_file_persistence")


def main() -> int:
    test_moodle_full_sync_pdf_index_and_gated_upload()
    test_config_file_persistence()
    print("ALL PHASE 3 MOODLE CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
