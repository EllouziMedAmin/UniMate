"""Offline verification for Moodle messaging & forum tools (member A) and the send-self-only switch.

Uses a fake Moodle session: nothing is sent to any real Moodle site.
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
from core.tools import ToolRegistry
from tools import build_moodle_messaging_tools

ME, PROF, SELF_CONV, PROF_CONV = 42, 7, 900, 501


class _FakeResponse:
    def __init__(self, json_data: Any) -> None:
        self._json = json_data
        self.status_code = 200
        self.ok = True

    def json(self) -> Any:
        return self._json


class _FakeMoodle:
    """Answers the messaging/forum web-service calls; records every call."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict]] = []
        self.now = int(time.time())

    def _answer(self, fn: str, p: dict) -> Any:
        assert "mark" not in fn and "view" not in fn, f"Tools must never mark anything as read/viewed: {fn}"
        if fn == "core_webservice_get_site_info":
            return {"userid": ME, "fullname": "Test Student", "sitename": "Fake Moodle"}
        if fn == "core_message_get_self_conversation":
            assert int(p["userid"]) == ME
            return {"id": SELF_CONV, "type": 3}
        if fn == "core_message_get_conversations":
            return {"conversations": [
                {"id": PROF_CONV, "type": 1, "unreadcount": 2,
                 "members": [{"id": PROF, "fullname": "Dr Prof"}],
                 "messages": [{"id": 1, "useridfrom": PROF, "text": "<p>See me after class</p>", "timecreated": self.now}]},
                {"id": SELF_CONV, "type": 3, "unreadcount": 0, "members": [], "messages": []},
            ]}
        if fn == "core_message_get_conversation_messages":
            return {"id": int(p["convid"]), "members": [{"id": PROF, "fullname": "Dr Prof"}, {"id": ME, "fullname": "Test Student"}],
                    "messages": [{"id": 2, "useridfrom": ME, "text": "OK", "timecreated": self.now},
                                 {"id": 1, "useridfrom": PROF, "text": "<p>See me after class</p>", "timecreated": self.now - 60}]}
        if fn == "mod_forum_get_forums_by_courses":
            return [{"id": 11, "name": "Q&A Forum"}, {"id": 10, "name": "Announcements"}]
        if fn == "mod_forum_get_forum_discussions":
            if int(p["forumid"]) == 11:
                return {"discussions": [
                    {"id": 3001, "discussion": 301, "subject": "Assignment 2 question", "userfullname": "Classmate",
                     "numreplies": 1, "timemodified": self.now, "message": "<p>Is Q3 optional?</p>"},
                    {"id": 3002, "discussion": 302, "subject": "Lunch?", "userfullname": "Other",
                     "numreplies": 0, "timemodified": self.now - 99, "message": "food"},
                ]}
            return {"discussions": []}
        if fn == "mod_forum_get_discussion_posts":
            return {"posts": [
                {"id": 3001, "parentid": 0, "subject": "Assignment 2 question", "message": "<p>Is Q3 optional?</p>",
                 "author": {"fullname": "Classmate"}, "timecreated": self.now - 100},
                {"id": 3005, "parentid": 3001, "subject": "Re: Assignment 2 question", "message": "No.",
                 "author": {"fullname": "Dr Prof"}, "timecreated": self.now},
            ]}
        if fn == "core_message_send_messages_to_conversation":
            return [{"id": 77, "timecreated": self.now}]
        if fn == "mod_forum_add_discussion_post":
            return {"postid": 3010}
        raise AssertionError(f"Unexpected wsfunction: {fn}")

    def get(self, url: str, params: dict | None = None, timeout: float = 25.0):
        p = dict(params or {})
        self.calls.append(("GET", p.get("wsfunction", ""), p))
        return _FakeResponse(self._answer(p.get("wsfunction", ""), p))

    def post(self, url: str, data: dict | None = None, timeout: float = 25.0, **_: Any):
        d = dict(data or {})
        self.calls.append(("POST", d.get("wsfunction", ""), d))
        return _FakeResponse(self._answer(d.get("wsfunction", ""), d))

    def posts(self) -> list[tuple[str, dict]]:
        return [(fn, d) for (m, fn, d) in self.calls if m == "POST"]


def _setup(tdir: Path, *, self_only: bool) -> tuple[PolicyEngine, MemoryStore, _FakeMoodle]:
    fake = _FakeMoodle()
    cfg = UniMateConfig(root_dir=ROOT, data_dir=tdir, db_path=tdir / "t.db", provider="unconfigured",
                        moodle_url="https://moodle.test", moodle_token="fake-token")
    mem = MemoryStore(cfg.db_path)
    svc = MoodleService(config=cfg, memory=mem,
                        client_factory=lambda: MoodleClient("https://moodle.test", "fake-token", session=fake))
    reg = ToolRegistry()
    reg.register_many(build_moodle_messaging_tools(svc, send_self_only=self_only))
    return PolicyEngine(mem, reg, EventBus()), mem, fake


def test_read_tools_never_mark_read() -> None:
    with tempfile.TemporaryDirectory() as td:
        pol, mem, fake = _setup(Path(td), self_only=True)
        r = pol.execute_or_queue("moodle_list_messages", {}, run_id="r", step=1)
        assert r.status == "executed", r.summary
        convs = r.llm_payload["data"]["conversations"]
        assert convs[0]["with"] == "Dr Prof" and convs[0]["unread_count"] == 2
        assert convs[0]["last_message"] == "See me after class"
        assert convs[1]["type"] == "self" and convs[1]["with"] == "Yourself (private notes)"

        r = pol.execute_or_queue("moodle_list_messages", {"conversation_id": str(PROF_CONV)}, run_id="r", step=2)
        msgs = r.llm_payload["data"]["messages"]
        assert msgs[0]["from"] == "me" and msgs[1]["from"] == "Dr Prof", msgs

        r = pol.execute_or_queue("moodle_get_discussion_posts", {"course_code": "101", "query": "assignment"}, run_id="r", step=3)
        rows = r.llm_payload["data"]["discussions"]
        assert [d["discussion_id"] for d in rows] == ["301"], rows

        r = pol.execute_or_queue("moodle_get_discussion_posts", {"discussion_id": "301"}, run_id="r", step=4)
        posts = r.llm_payload["data"]["posts"]
        assert posts[1]["reply_to_post_id"] == "3001" and posts[1]["author"] == "Dr Prof"

        r = pol.execute_or_queue("moodle_get_discussion_posts", {}, run_id="r", step=5)
        assert r.llm_payload["ok"] is False
        assert fake.posts() == [], "Read tools must not POST anything"
        mem.close()
    print("[PASS] test_read_tools_never_mark_read")


def test_self_only_switch_blocks_before_approval_card() -> None:
    with tempfile.TemporaryDirectory() as td:
        pol, mem, fake = _setup(Path(td), self_only=True)

        # Message to someone else: refused outright, no approval card, nothing sent.
        r = pol.execute_or_queue("moodle_send_message", {"text": "hi prof", "conversation_id": str(PROF_CONV)}, run_id="r", step=1)
        assert r.status == "denied" and "SELF_ONLY" in r.summary, r.summary
        assert r.approval is None and mem.list_approvals() == []

        # Forum reply: refused outright.
        r = pol.execute_or_queue("moodle_post_forum_reply", {"post_id": "3001", "message": "answer"}, run_id="r", step=2)
        assert r.status == "denied" and r.approval is None
        assert fake.posts() == []

        # Message to self: waits for approval; nothing sent until approved.
        r = pol.execute_or_queue("moodle_send_message", {"text": "note to self\nline 2", "to_self": True}, run_id="r", step=3)
        assert r.status == "pending_approval", r.summary
        assert fake.posts() == []
        done = pol.approve(r.approval["id"])
        assert done.status == "executed", done.summary
        (fn, data), = fake.posts()
        assert fn == "core_message_send_messages_to_conversation"
        assert int(data["conversationid"]) == SELF_CONV
        assert data["messages[0][text]"] == "note to self<br>line 2"

        # Self-conversation addressed by id is also allowed.
        r = pol.execute_or_queue("moodle_send_message", {"text": "x", "conversation_id": str(SELF_CONV)}, run_id="r", step=4)
        assert r.status == "pending_approval"

        # Rejecting sends nothing.
        ok, _ = pol.reject(r.approval["id"])
        assert ok and len(fake.posts()) == 1
        mem.close()
    print("[PASS] test_self_only_switch_blocks_before_approval_card")


def test_switch_off_still_requires_approval() -> None:
    with tempfile.TemporaryDirectory() as td:
        pol, mem, fake = _setup(Path(td), self_only=False)
        r = pol.execute_or_queue("moodle_send_message", {"text": "<b>hi</b>", "conversation_id": str(PROF_CONV)}, run_id="r", step=1)
        assert r.status == "pending_approval" and fake.posts() == []
        assert pol.approve(r.approval["id"]).status == "executed"
        (fn, data), = fake.posts()
        assert int(data["conversationid"]) == PROF_CONV
        assert data["messages[0][text]"] == "&lt;b&gt;hi&lt;/b&gt;", "HTML must be escaped"

        r = pol.execute_or_queue("moodle_post_forum_reply", {"post_id": "3001", "message": "No, Q3 is required."}, run_id="r", step=2)
        assert r.status == "pending_approval" and len(fake.posts()) == 1
        assert pol.approve(r.approval["id"]).status == "executed"
        fn, data = fake.posts()[-1]
        assert fn == "mod_forum_add_discussion_post" and int(data["postid"]) == 3001

        r = pol.execute_or_queue("moodle_send_message", {"text": "   ", "to_self": True}, run_id="r", step=3)
        assert r.status in ("denied", "error") and r.approval is None, r.status  # blank text never reaches a card
        assert len(fake.posts()) == 2
        mem.close()
    print("[PASS] test_switch_off_still_requires_approval")


def main() -> int:
    test_read_tools_never_mark_read()
    test_self_only_switch_blocks_before_approval_card()
    test_switch_off_still_requires_approval()
    print("ALL PHASE 4 MOODLE MESSAGING CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
