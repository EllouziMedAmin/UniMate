"""Offline verification for the proactive watcher and announcement parser.

Fake Moodle + fake LLM: nothing touches a real Moodle site or uses API quota.
"""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.announcement_parser import validate_event
from core.events import EventBus, EventType
from core.llm import LLMProvider, LLMResponse
from core.memory import MemoryStore
from core.watcher import ProactiveWatcher

NOW = datetime(2026, 11, 3, 9, 0)


class FakeLLM(LLMProvider):
    provider_id, model_name = "fake", "fake"

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, system_prompt, messages, registry, *, allow_tools=True):
        self.calls += 1
        text = messages[-1].content
        if "Replacement" in text:
            ev = {"kind": "replacement_class", "title": "replacement lecture", "date": "2026-11-10",
                  "start": "08:00", "end": "10:00", "location": "A2-111", "confidence": 0.95,
                  "evidence": "replacement class on 10 Nov, 8-10am, A2-111"}
            return LLMResponse(text=json.dumps({"events": [ev]}))
        if "maybe" in text:
            ev = {"kind": "exam", "title": "quiz", "date": "2026-11-20", "start": None, "confidence": 0.5,
                  "evidence": "quiz maybe week 12"}
            return LLMResponse(text="```json\n" + json.dumps({"events": [ev]}) + "\n```")
        return LLMResponse(text='{"events": []}')


class FakeMoodle:
    is_configured = True

    def __init__(self, memory: MemoryStore) -> None:
        self.memory = memory
        self.discussions: list[dict[str, Any]] = []
        self.assignments: list[dict[str, Any]] = []
        self.calls: list[str] = []

    def sync(self, **_kw):
        self.calls.append("sync")
        self.memory.upsert_moodle_course(moodle_id="13739", code="SWE402 Software Testing", name="Software Testing",
                                         url="", is_inprogress=True, enddate=0)
        for a in self.assignments:
            self.memory.upsert_moodle_assignment(moodle_assign_id=a["id"], moodle_course_id="13739",
                                                 course_code="SWE402 Software Testing", title=a["title"], due_at=a["due"])
        return {}

    def list_forum_discussions(self, course_key, limit=25, query=""):
        self.calls.append(f"list:{course_key}")
        return list(self.discussions)

    def get_discussion_posts(self, discussion_id, limit=50):
        self.calls.append(f"posts:{discussion_id}")
        d = next(x for x in self.discussions if x["discussion_id"] == discussion_id)
        return [{"subject": d["subject"], "message": d["preview"], "posted_at": d["last_activity"]}]


def _disc(did: str, subject: str, when: str, ftype: str = "news") -> dict[str, Any]:
    return {"discussion_id": did, "forum": "Announcements", "forum_type": ftype, "subject": subject,
            "preview": subject + " details", "last_activity": when}


def test_validation() -> None:
    posted = datetime(2026, 11, 1, 10, 0)
    ok = validate_event({"kind": "replacement_class", "date": "2026-11-10", "start": "8:00", "end": "10:00",
                         "confidence": 0.9}, posted_at=posted, now=NOW)
    assert ok.status == "auto" and ok.start_at == "2026-11-10 08:00" and ok.end_at == "2026-11-10 10:00"
    past = validate_event({"kind": "exam", "date": "2026-11-02", "start": "09:00", "confidence": 0.9}, posted_at=posted, now=NOW)
    assert past.status == "past"
    unsure = validate_event({"kind": "exam", "date": "2026-11-20", "start": "09:00", "confidence": 0.4}, posted_at=posted, now=NOW)
    assert unsure.status == "needs_review"
    no_time = validate_event({"kind": "exam", "date": "2026-11-20", "start": None, "confidence": 0.95}, posted_at=posted, now=NOW)
    assert no_time.status == "needs_review" and "no start time stated" in no_time.problems
    bad_end = validate_event({"kind": "room_change", "date": "2026-11-20", "start": "10:00", "end": "09:00",
                              "confidence": 0.95}, posted_at=posted, now=NOW)
    assert bad_end.status == "needs_review"
    bad_date = validate_event({"kind": "exam", "date": "next week", "confidence": 1}, posted_at=posted, now=NOW)
    assert bad_date.status == "invalid"
    far = validate_event({"kind": "exam", "date": "2028-01-01", "start": "09:00", "confidence": 0.99}, posted_at=posted, now=NOW)
    assert far.status == "needs_review"
    print("[PASS] parser validation: past / unsure / missing time / bad end / bad date / far future")


def test_watcher_flow() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        mem = MemoryStore(Path(tmp) / "m.db")
        try:
            bus = EventBus()
            alerts: list[dict[str, Any]] = []
            bus.subscribe(EventType.PROACTIVE_ALERT, lambda e: alerts.append(e.payload))
            moodle, llm = FakeMoodle(mem), FakeLLM()
            w = ProactiveWatcher(memory=mem, moodle=moodle, provider=llm, bus=bus, enabled=False)

            # Run 1 (baseline): an old post is only remembered; a recent one is processed.
            moodle.discussions = [_disc("1", "Welcome to the course", "2026-09-01 10:00"),
                                  _disc("2", "Replacement class", "2026-11-01 10:00"),
                                  _disc("3", "General chat", "2026-11-02 10:00", ftype="general")]
            moodle.assignments = [{"id": "a1", "title": "Lab 1", "due": "2026-11-20 23:59"}]
            s1 = w.check_once(now=NOW)
            assert s1["baseline"] and s1["llm_calls"] == 1 and s1["events_added"] == 1, s1
            assert s1["deadline_alerts"] == 0, "baseline must not alert on existing assignments"
            ev = mem._rows("SELECT * FROM calendar_events WHERE source = 'announcement'")
            assert len(ev) == 1 and ev[0]["start_at"] == "2026-11-10 08:00" and ev[0]["location"] == "A2-111"
            assert ev[0]["course_code"] == "SWE402" and "Quote:" in ev[0]["notes"]
            assert len(alerts) == 1 and alerts[0]["undoable"] and alerts[0]["action_id"]
            undo_id = alerts[0]["action_id"]
            assert "posts:3" not in moodle.calls, "non-announcement forums are ignored"

            # Run 2: nothing changed -> zero LLM calls.
            s2 = w.check_once(now=NOW)
            assert s2["llm_calls"] == 0 and s2["events_added"] == 0 and llm.calls == 1, s2

            # Run 3: new assignment, changed deadline, uncertain announcement.
            moodle.assignments = [{"id": "a1", "title": "Lab 1", "due": "2026-11-22 23:59"},
                                  {"id": "a2", "title": "Lab 2", "due": "2026-11-30 23:59"}]
            moodle.discussions.append(_disc("4", "Quiz maybe week 12", "2026-11-03 08:00"))
            alerts.clear()
            s3 = w.check_once(now=NOW)
            assert s3["deadline_alerts"] == 2 and s3["needs_review"] == 1 and s3["events_added"] == 0, s3
            tags = sorted(a["tag"] for a in alerts)
            assert tags == ["CHANGED", "CHECK", "NEW"], tags
            assert not next(a for a in alerts if a["tag"] == "CHECK")["undoable"]

            # Undo the auto-added replacement class.
            ok, _ = w.undo(undo_id)
            assert ok and not mem._rows("SELECT * FROM calendar_events WHERE source = 'announcement'")
            ok2, _ = w.undo("pa_missing")
            assert not ok2

            # Edited announcement re-processed: no duplicate calendar row.
            moodle.discussions[1] = _disc("2", "Replacement class", "2026-11-01 10:00")
            moodle.discussions[1]["preview"] = "Replacement class details (room confirmed)"
            w.check_once(now=NOW)
            w.check_once(now=NOW)
            rows = mem._rows("SELECT * FROM calendar_events WHERE source = 'announcement'")
            assert len(rows) == 1, rows
        finally:
            mem.close()
    print("[PASS] watcher: baseline, change-only LLM calls, deadline diff, review vs auto-add, undo, no duplicates")


ICS = """BEGIN:VCALENDAR
BEGIN:VEVENT
DTSTART:20261102T080000
DTEND:20261102T100000
RRULE:FREQ=WEEKLY;COUNT=14
SUMMARY:SWE402 Software Testing Lecture
LOCATION:A2-111
END:VEVENT
BEGIN:VEVENT
DTSTART:20261104T140000
DTEND:20261104T160000
SUMMARY:CST301 Tutorial
END:VEVENT
BEGIN:VEVENT
DTSTART:20261111T140000
DTEND:20261111T160000
SUMMARY:CST301 Tutorial
END:VEVENT
BEGIN:VEVENT
DTSTART:20261105T190000
DTEND:20261105T200000
SUMMARY:One-off talk
END:VEVENT
END:VCALENDAR
"""


def test_timetable() -> None:
    from datetime import date
    from core.timetable import Timetable, make_slot, parse_ics
    slots = parse_ics(ICS)
    got = sorted((s["course_code"], s["weekday"], s["start"], s["end"]) for s in slots)
    assert got == [("CST301", 2, "14:00", "16:00"), ("SWE402", 0, "08:00", "10:00")], got
    for bad in [("X", "Funday", "08:00", "09:00"), ("X", "Mon", "10:00", "09:00"), ("", "Mon", "08:00", "09:00")]:
        try:
            make_slot(*bad)
            raise AssertionError(f"accepted bad slot {bad}")
        except ValueError:
            pass
    mem = MemoryStore(":memory:")
    try:
        tt = Timetable(mem)
        mem.set_pref("timetable_until", "2026-11-30")
        prev, added = tt.add(slots, today=date(2026, 11, 3))
        assert prev == [] and added == 2
        rows = mem._rows("SELECT * FROM calendar_events WHERE source='timetable' ORDER BY start_at")
        # SWE402 Mondays 9,16,23,30 Nov; CST301 Wednesdays 4,11,18,25 Nov
        assert len(rows) == 8 and rows[0]["start_at"] == "2026-11-04 14:00", [r["start_at"] for r in rows]
        tt.add([make_slot("SWE402", "Mon", "08:00", "11:00", "A2-112")], today=date(2026, 11, 3))
        assert len(tt.slots()) == 2, "same course/day/start replaces, not duplicates"
        assert len(mem._rows("SELECT * FROM calendar_events WHERE source='timetable'")) == 8
        tt.replace_all(prev, today=date(2026, 11, 3))
        assert mem._rows("SELECT * FROM calendar_events WHERE source='timetable'") == []
    finally:
        mem.close()
    print("[PASS] timetable: .ics import (weekly + repeated, one-offs ignored), validation, expand to calendar, replace/undo")


def test_planner_and_briefing() -> None:
    from core import planner
    from core.briefing import format_agenda, log_recent, today_agenda, weekly_review
    from core.timetable import Timetable, make_slot
    now = datetime(2026, 11, 3, 9, 0)  # Tuesday
    mem = MemoryStore(":memory:")
    try:
        Timetable(mem).add([make_slot("SWE402", "Wed", "09:00", "17:00")], today=now.date())  # Wednesday fully busy
        mem.upsert_deadline(course_code="SWE402", title="Project report", due_at="2026-11-07 23:59", source="moodle")
        mem.upsert_deadline(course_code="MPU3123", title="Quiz 3", due_at="2026-11-06 12:00", source="moodle")
        mem.upsert_deadline(course_code="CST301", title="Far away essay", due_at="2026-12-30 23:59", source="moodle")
        planner.set_pref_value(mem, "study_end", "18:00")
        planner.set_pref_value(mem, "muted_courses", "mpu3123")
        props = planner.propose(mem, now=now)
        assert {p["course_code"] for p in props} == {"SWE402"}, "muted course and far deadline are skipped"
        assert len(props) == 4, props  # 4h for a report, one block per day
        days = [p["start_at"][:10] for p in props]
        assert len(set(days)) == 4 and "2026-11-04" not in days, days  # spread out, Wednesday is full
        assert all(p["end_at"][-5:] <= "18:00" and p["start_at"][-5:] >= "09:00" for p in props)
        assert max(p["end_at"] for p in props) <= "2026-11-07 11:59", "ends 12h before the deadline"
        created = planner.apply(mem, props, now=now)
        assert len(created) == 4
        assert planner.propose(mem, now=now) == [], "already covered deadlines are not re-planned"
        assert planner.apply(mem, props, now=now) == [], "applying the same suggestion twice adds nothing"
        pa, pb = planner.new_pending(mem, props), planner.new_pending(mem, props)
        assert planner.accept_pending(mem, pa)[0] is False, "a newer suggestion replaces the older card"
        assert planner.accept_pending(mem, pb)[1].startswith("Nothing added")

        # A replacement class lands on top of the first block -> repair moves it.
        first = props[0]
        mem.create_calendar_event(title="Replacement class", start_at=first["start_at"], end_at=first["end_at"],
                                  course_code="SWE402", source="announcement")
        moves = planner.repair(mem, now=now)
        assert len(moves) == 1 and moves[0]["to"] and moves[0]["to"][0] != first["start_at"], moves
        assert abs(planner.planned_hours(mem, props[0]["deadline_id"], after=now) - 4) < 0.01

        # Pending plan accept / decline
        mem.upsert_deadline(course_code="CST301", title="Lab 4", due_at="2026-11-09 23:59", source="moodle")
        p2 = planner.propose(mem, now=now)
        assert len(p2) == 1 and p2[0]["deadline_title"] == "Lab 4"
        pid = planner.new_pending(mem, p2)
        planner.decline_pending(mem, pid)
        assert planner.propose(mem, now=now) == [], "declined deadlines are not proposed again"
        assert planner.accept_pending(mem, pid)[0] is False

        # Quiet hours wrap past midnight
        assert planner.in_quiet_hours(mem, datetime(2026, 11, 3, 23, 30)) and planner.in_quiet_hours(mem, datetime(2026, 11, 3, 6, 59))
        assert not planner.in_quiet_hours(mem, datetime(2026, 11, 3, 7, 0))
        try:
            planner.set_pref_value(mem, "study_end", "25:00")
            raise AssertionError("bad time accepted")
        except ValueError:
            pass

        log_recent(mem, "REPLACEMENT", "Replacement class: SWE402", "x", now=now)
        a = today_agenda(mem, now=datetime(2026, 11, 4, 7, 30))
        assert [i["kind"] for i in a["schedule"]][0] == "class" and a["news_24h"]
        text = format_agenda(a)
        assert "SWE402 class" in text and "Quiz 3" not in text, text  # Quiz 3 is 52h away
        assert "Quiz 3" in format_agenda(today_agenda(mem, now=datetime(2026, 11, 5, 7, 30)))
        w = weekly_review(mem, now=now)
        assert len(w["due_next_week"]) == 3 and w["study_hours_planned"] >= 4, w
    finally:
        mem.close()
    print("[PASS] planner: muted/far skipped, spread, busy days avoided, cut-off, repair on clash, decline; briefing & weekly")


def test_tick_and_quiet_hours() -> None:
    from core import planner
    mem = MemoryStore(":memory:")
    try:
        bus = EventBus()
        got: list[dict[str, Any]] = []
        bus.subscribe(EventType.PROACTIVE_ALERT, lambda e: got.append(e.payload))
        w = ProactiveWatcher(memory=mem, moodle=FakeMoodle(mem), provider=FakeLLM(), bus=bus, enabled=False)
        assert w.tick(datetime(2026, 11, 3, 7, 0))["brief"] is False, "before brief_time"
        assert w.tick(datetime(2026, 11, 3, 8, 0))["brief"] is True and got[-1]["tag"] == "TODAY"
        assert w.tick(datetime(2026, 11, 3, 12, 0))["brief"] is False, "only once per day"
        assert w.tick(datetime(2026, 11, 8, 19, 30))["weekly"] is True  # Sunday evening
        assert w.tick(datetime(2026, 11, 8, 20, 30))["weekly"] is False
        n = len(got)
        w._alert("NEW", "New assignment: X", "body", now=datetime(2026, 11, 8, 23, 30))
        assert len(got) == n, "held back during quiet hours"
        assert w.tick(datetime(2026, 11, 9, 8, 0))["flushed"] and got[-2]["title"] == "New assignment: X"
        planner.set_pref_value(mem, "muted_courses", "SWE402")
        assert w._alert("NEW", "t", "b", cc="SWE402", now=datetime(2026, 11, 9, 9, 0)) is False
    finally:
        mem.close()
    print("[PASS] tick: morning brief once/day, Sunday weekly review, quiet-hours queue + flush, muted course")


def test_tools_registered() -> None:
    from tools import build_proactive_tools
    mem = MemoryStore(":memory:")
    try:
        specs = {s.name: s for s in build_proactive_tools(mem)}
        assert len(specs) == 10
        assert specs["timetable_import"].risk_tier.value == "confirm"
        r = specs["timetable_add_class"].handler({"course_code": "SWE402", "weekday": "Mon", "start": "8:00", "end": "10:00"})
        assert r.ok and r.undo_data == {"prev_slots": []}
        specs["timetable_add_class"].undo_handler(r.undo_data)
        assert mem.get_pref("timetable_slots") == []
        r = specs["preference_set"].handler({"key": "study_end", "value": "21:30"})
        assert r.ok and r.data["new"] == "21:30"
        specs["preference_set"].undo_handler(r.undo_data)
        assert specs["preferences_list"].handler({}).data["preferences"]["study_end"] == "22:00"
        assert not specs["timetable_import"].handler({"file_path": "D:/nope/missing.ics"}).ok
    finally:
        mem.close()
    print("[PASS] proactive tools: tiers, add/undo, preferences set/undo, missing file handled")


if __name__ == "__main__":
    test_validation()
    test_watcher_flow()
    test_timetable()
    test_planner_and_briefing()
    test_tick_and_quiet_hours()
    test_tools_registered()
    print("All phase-5 checks passed.")
