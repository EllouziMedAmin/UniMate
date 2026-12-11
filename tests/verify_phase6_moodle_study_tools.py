"""Offline verification for member B's Moodle study-info tools (all READ).

Uses a fake Moodle session: no real Moodle site is contacted.
"""

from __future__ import annotations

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
from core.moodle import MoodleClient, MoodleService
from core.policy import PolicyEngine
from core.tools import RiskTier, ToolRegistry
from tools import build_moodle_study_tools

ME = 42
NOW = int(time.time())


class _Resp:
    def __init__(self, data: Any) -> None:
        self._d, self.status_code, self.ok = data, 200, True

    def json(self) -> Any:
        return self._d


class _FakeMoodle:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict]] = []

    def _answer(self, fn: str, p: dict) -> Any:
        assert "mark" not in fn and "view" not in fn and "start_attempt" not in fn and "update" not in fn, fn
        if fn == "core_webservice_get_site_info":
            return {"userid": ME}
        if fn == "message_popup_get_popup_notifications":
            assert int(p["useridto"]) == ME
            return {"unreadcount": 1, "notifications": [
                {"subject": "Grade released", "smallmessage": "<p>Lab 4 graded</p>", "component": "mod_assign",
                 "eventtype": "assign_notification", "timecreated": NOW, "read": False, "contexturl": "https://m/x"},
                {"subject": "Forum post", "smallmessage": "hi", "component": "mod_forum", "timecreated": NOW - 99, "read": True},
            ]}
        if fn == "mod_quiz_get_quizzes_by_courses":
            ids = sorted(int(v) for k, v in p.items() if k.startswith("courseids["))
            assert ids == [101, 102], ids
            return {"quizzes": [
                {"id": 7, "course": 101, "name": "Quiz 2", "timeopen": NOW - 3600, "timeclose": NOW + 86400,
                 "timelimit": 1800, "attempts": 2, "grade": 10},
                {"id": 8, "course": 102, "name": "Quiz 1", "timeopen": 0, "timeclose": 0, "timelimit": 0, "attempts": 0, "grade": 5},
            ]}
        if fn == "mod_quiz_get_user_attempts":
            assert int(p["quizid"]) == 7
            return {"attempts": [{"attempt": 1, "state": "finished", "timestart": NOW - 500, "timefinish": NOW - 100, "sumgrades": 8}]}
        if fn == "mod_quiz_get_user_best_grade":
            return {"hasgrade": True, "grade": 8.0}
        if fn == "core_enrol_get_enrolled_users":
            return [
                {"id": 1, "fullname": "Dr Teo", "email": "teo@uni.test", "roles": [{"shortname": "editingteacher"}]},
                {"id": 2, "fullname": "TA Lim", "email": "lim@uni.test", "roles": [{"shortname": "teacher"}]},
                {"id": 3, "fullname": "Classmate A", "email": "a@student.test", "roles": [{"shortname": "student"}]},
                {"id": ME, "fullname": "Me", "email": "me@student.test", "roles": [{"shortname": "student"}]},
            ]
        if fn == "core_completion_get_activities_completion_status":
            assert int(p["userid"]) == ME
            return {"statuses": [{"cmid": 55, "modname": "assign", "state": 1, "timecompleted": NOW, "tracking": 2},
                                 {"cmid": 56, "modname": "quiz", "state": 0, "tracking": 2}]}
        if fn == "core_course_get_contents":
            return [{"name": "Week 1", "modules": [{"id": 55, "name": "Lab 1"}, {"id": 56, "name": "Quiz 1"}]}]
        raise AssertionError(f"Unexpected wsfunction: {fn}")

    def get(self, url: str, params: dict | None = None, timeout: float = 25.0):
        p = dict(params or {})
        self.calls.append(("GET", p.get("wsfunction", ""), p))
        return _Resp(self._answer(p.get("wsfunction", ""), p))

    def post(self, url: str, data: dict | None = None, timeout: float = 25.0, **_: Any):
        d = dict(data or {})
        self.calls.append(("POST", d.get("wsfunction", ""), d))
        return _Resp(self._answer(d.get("wsfunction", ""), d))


def test_study_tools() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        fake = _FakeMoodle()
        cfg = UniMateConfig(root_dir=ROOT, data_dir=tdir, db_path=tdir / "t.db", provider="unconfigured",
                            moodle_url="https://moodle.test", moodle_token="fake-token")
        mem = MemoryStore(cfg.db_path)
        try:
            mem.upsert_moodle_course(moodle_id="101", code="SWE402", name="Data Mining")
            mem.upsert_moodle_course(moodle_id="102", code="MAT314", name="Math")
            svc = MoodleService(config=cfg, memory=mem,
                                client_factory=lambda: MoodleClient("https://moodle.test", "fake-token", session=fake))
            reg = ToolRegistry()
            specs = build_moodle_study_tools(svc)
            assert len(specs) == 5 and all(s.risk_tier == RiskTier.READ for s in specs)
            reg.register_many(specs)
            pol = PolicyEngine(mem, reg, EventBus())

            def run(name: str, args: dict) -> dict:
                r = pol.execute_or_queue(name, args, run_id="r", step=1)
                assert r.status == "executed", (name, r.summary)
                return r.llm_payload

            d = run("moodle_get_notifications", {})["data"]
            assert d["unread_count"] == 1 and d["notifications"][0]["text"] == "Lab 4 graded" and d["notifications"][0]["from"] == "assign"
            assert len(run("moodle_get_notifications", {"unread_only": True})["data"]["notifications"]) == 1

            q = run("moodle_list_quizzes", {})["data"]["quizzes"]
            assert [x["name"] for x in q] == ["Quiz 2", "Quiz 1"] and q[0]["course_code"] == "SWE402" and q[0]["time_limit_min"] == 30

            a = run("moodle_get_quiz_attempts", {"quiz_id": "7"})["data"]
            assert a["best_grade"] == 8.0 and a["attempts"][0]["state"] == "finished"
            bad = pol.execute_or_queue("moodle_get_quiz_attempts", {"quiz_id": "abc"}, run_id="r", step=2)
            assert bad.status != "executed" or bad.llm_payload["ok"] is False

            s = run("moodle_list_participants", {"course_code": "SWE402"})["data"]
            assert [x["name"] for x in s["staff"]] == ["Dr Teo", "TA Lim"] and s["student_count"] == 2
            assert "student.test" not in str(s) and "Classmate" not in str(s), "classmates' details must not be returned"

            c = run("moodle_get_completion_status", {"course_code": "SWE402", "only_not_done": True})["data"]
            assert c["done"] == 1 and c["total"] == 2 and [x["name"] for x in c["activities"]] == ["Quiz 1"]

            assert not [c for c in fake.calls if c[0] == "POST"], "read tools must not POST"
        finally:
            mem.close()
    print("[PASS] study tools: notifications, quizzes, attempts, staff only (classmates hidden), completion; no writes")


if __name__ == "__main__":
    test_study_tools()
    print("All phase-6 checks passed.")
