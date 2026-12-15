# UniMate proactive features: changes to shared files

2026-12-11 · from member A (GitHub: 3617065005lrz-lang)

Online version: https://claude.ai/artifact/78sPvxSePZtjNB8poazxn6

## Short version

Hi Amin! I added three things to UniMate. They're all on my own branch, and nothing is merged into `main` yet.

1. **Proactive reminders.** UniMate now checks Moodle by itself every 30 minutes. It picks up new deadlines, new files and teacher announcements (like a replacement class), and tells you about them.
2. **A Today tab.** It sits next to Chat and Settings. It shows today's classes and deadlines and what's due this week. You can also edit your weekly timetable there.
3. **New Moodle tools: 9 in total.** 4 for messages and forums (my part, member A). 5 for notifications, quizzes, teachers and completion (member B's part).

Most of the code is in new files. In your files I mostly *added* lines and didn't rewrite your code. All tests pass, yours included.

## What you'll see

**Today tab** (click the mascot, then Today, or use the tray menu → Today):

- **Check Moodle** and **Plan study** buttons at the top
- **Study plan:** a suggestion card (Add plan / Skip) and a "Remove all" button for study blocks
- **Today:** today's classes, class changes and deadlines
- **Due in 7 days:** assignments and projects coming up
- **Updates from Moodle:** new announcements, deadline changes and files from the last 7 days, with **Undo** on anything UniMate added by itself
- **Next 7 days:** classes and deadlines for each day
- **Weekly timetable:** add or remove a class, or import an .ics file or a photo of your timetable
- **Preferences:** study hours, daily limit, weekends, quiet hours, morning brief time, muted courses

Study blocks deliberately stay out of the Today, Due and Next 7 days lists, so those lists only show real classes and deadlines.

**Pop-up bubbles:** a morning brief, a Sunday weekly review, and alerts for new announcements or deadline changes. Anything that changes your calendar has an Undo button. Nothing pops up during quiet hours (default 23:00 to 07:00).

**In chat** you can now ask things like "any new notifications?", "what quizzes are coming?", "who teaches SWE402?" or "add SWE402 every Monday 8 to 10 in A2-111".

## Your files I touched

These are the 11 files of yours that I changed. Almost every change is new lines added at the end of a file or next to similar code. Only 9 of your lines were edited: the tab list, the tab switch, one import line, and the counts in your test.

| File | Lines | What changed |
| --- | --- | --- |
| `ui/companion_window.py` | +40 / −3 | Adds a **Today** tab between Chat and Settings, and maps the tab index to match (chat 0, today 1, settings 2). Adds tray items "Today" and "Check Moodle now". Bubble buttons for `proactive_*` alerts go to the runtime. Handles two events: `MEMORY_UPDATED` refreshes the Today tab, and `PROACTIVE_ALERT` shows a bubble and a tray message. |
| `core/runtime.py` | +112 / −1 | Starts and stops the background watcher with your other background services. Registers the 3 new tool sets. Adds small async helpers the UI calls: check Moodle now, accept or skip a plan, undo, plan study, import timetable. |
| `core/moodle.py` | +259 | New read methods at the end of `MoodleService`: messages, forums, notifications, quizzes, quiz attempts, course staff, completion. Also the two send methods (message, forum reply). |
| `core/memory.py` | +36 | 3 calendar helpers: events between two times, insert-or-replace an event by id, delete events by source. |
| `core/policy.py` | +37 | Runs a tool's optional `precheck` *before* the approval card, so a blocked action (like messaging someone else while self-only is on) is refused straight away. |
| `core/tools.py` | +3 | Optional `precheck` field on `ToolSpec`. Defaults to none, so existing tools behave as before. |
| `core/config.py` | +6 | 3 settings: `UNIMATE_MOODLE_SEND_SELF_ONLY`, `UNIMATE_WATCH_ENABLED`, `UNIMATE_WATCH_INTERVAL_MIN`. |
| `core/events.py` | +1 | New event type `PROACTIVE_ALERT`. |
| `tools/__init__.py` | +4 / −1 | Exports the 3 new tool builders. |
| `.env.example` | +8 | The 3 new settings, with comments. |
| `tests/verify_phase1.py` | +8 / −4 | Your test counted 25 tools and 2 tabs. Now it counts 44 tools and 3 tabs (chat, today, settings), and also checks that switching to Today works. |

I didn't touch `core/agent.py`, `core/llm.py`, `core/scheduler.py`, `core/lecture.py`, `core/speech.py` or the database schema. Lecture mode works exactly as before.

## New files

| File | What it's for |
| --- | --- |
| `ui/today_panel.py` | The whole Today tab. Kept in its own file so `companion_window.py` only needed a few lines. |
| `core/watcher.py` | The background checker. Every 30 minutes it syncs Moodle, compares deadlines and files with last time, reads new announcements, and sends alerts. The first run only records what's already there, so you don't get flooded. |
| `core/announcement_parser.py` | Sends **only new or changed** announcements to the LLM. Gets back structured events (replacement class, cancellation, room change, deadline change, exam) and checks them. It auto-adds an event only if confidence is at least 0.75 and nothing looks wrong. Otherwise it just asks you to check. |
| `core/planner.py` | Suggests study blocks before deadlines. No LLM here, just simple rules: earliest deadline first, at most one block per deadline per day, never on top of a class, done 12 hours before the due time. It also stores the study preferences. |
| `core/timetable.py` | Your weekly timetable. You can add a class by hand, or import an .ics file or a photo (Gemini reads the picture). Classes are copied into the calendar for the next 16 weeks. |
| `core/briefing.py` | Builds the morning brief and the Sunday weekly review, and keeps the list of recent updates shown in the Today tab. |
| `tools/moodle_messaging_tools.py` | 4 tools (member A): read messages, read forums, send a message (approval needed), reply in a forum (approval needed). |
| `tools/moodle_study_tools.py` | 5 read-only tools (member B): notifications, quizzes, quiz attempts, course teachers, completion status. |
| `tools/proactive_tools.py` | 10 chat tools: today's agenda, weekly review, timetable list/add/remove/import, study plan suggest/apply, preferences list/set. |
| `tests/verify_phase4_moodle_messaging.py` | Tests for the messaging tools and the self-only switch. |
| `tests/verify_phase5_proactive_watcher.py` | Tests for the watcher, timetable, planner, briefs and quiet hours. |
| `tests/verify_phase6_moodle_study_tools.py` | Tests for member B's 5 tools. |
| `tests/eval_announcement_parser.py` | An accuracy check of the announcement reader on 12 made-up announcements (in `tests/fixtures/announcement_eval.json`). It calls the real LLM, so run it by hand. |
| `docs/CHANGES_FOR_AMIN.md` | This page. |

## Safety: nobody else gets bothered

The main rule: UniMate only changes things on *your own* computer, and nobody else sees anything.

- **Moodle reads are read-only.** Reading notifications, messages or forums never marks anything as read. No tool starts a quiz attempt or changes completion.
- **Calendar changes stay local and can be undone.** Auto-added classes and study blocks go only into UniMate's local calendar. Each one has an Undo button.
- **Self-only switch.** `UNIMATE_MOODLE_SEND_SELF_ONLY=true` is the default. With it on, messages can only go to your own Moodle "notes to self" conversation, and forum replies are blocked before an approval card even appears. Even with it off, every send still needs your approval.
- **Classmates' details stay out.** The course-members tool returns teachers and TAs only. Classmates are just counted, so their names and emails never reach the LLM.
- **The LLM sees as little as possible.** Only announcements that are new or edited since the last check are sent to it.
- **You can switch it off.** `UNIMATE_WATCH_ENABLED=false` turns off the background checker. `UNIMATE_WATCH_INTERVAL_MIN` changes how often it runs (5 to 720 minutes; the default is 30). Quiet hours and muted courses can be set in the Today tab.

Preferences live in the existing `preferences` table, so the database schema didn't change.

## Tests

All 6 test suites pass, including your 3. The new suites run offline with a fake Moodle, so they need no token and send nothing anywhere.

```
python tests/verify_phase1.py
python tests/verify_phase2_lecture.py
python tests/verify_phase3_moodle.py
python tests/verify_phase4_moodle_messaging.py
python tests/verify_phase5_proactive_watcher.py
python tests/verify_phase6_moodle_study_tools.py
```

I also tried it on my real Moodle, using read calls only:

- **Announcements:** two real replacement-class posts in SWE402 were read correctly (date, time and room).
- **Accuracy check:** over 3 runs on the 12 made-up announcements, 10 to 11 were fully right and it never auto-added a wrong event. The one it sometimes misses is an *implied* cancellation, like "I'm away this Friday". It doesn't add anything wrong in that case, it just misses the cancellation.
- **Member B's tools:** all 5 returned real data (notifications, 2 quizzes, an attempt with its grade, course teachers, completion).
- **Messaging:** XMUM turns off Moodle messaging for the whole site, so sending can't be tested live there. The offline tests cover it.

## How to get it, and what I need from you

Everything is in one commit on the branch `lrz/proactive-today-moodle-tools`, based on the current `main`. I'll open a PR from it, so you can look at the diff before anything goes into `main`.

To try it locally:

```
git fetch
git checkout lrz/proactive-today-moodle-tools
python main.py
```

Then open the mascot and click **Today**. For the Moodle parts, your usual `.env` token is enough. The watcher starts by itself.

Could you check these?

- [ ] Is the Today tab OK in `companion_window.py`, or would you rather add it a different way?
- [ ] Are the 3 new settings OK in `core/config.py`?
- [ ] Is it OK that `core/policy.py` now runs `precheck` before the approval card?
- [ ] Is it OK that the watcher is on by default?
- [ ] Anything else you'd like changed before merging?
