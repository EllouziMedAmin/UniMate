# SPEC-04 testing guide (Track D: CPU voice commands + 4-tab Study Hub)

Steps follow the numbering in `plans/SPEC-04-eloquent-stt-and-ui-hub.md`. Each step says what to do and what you should see.

Start the app from the repo folder:

```
.venv\Scripts\python.exe main.py
```

Click the mascot to open the panel. It should have 4 tabs: **Chat / Dashboard / Assignments / Settings**.

## 0. Automated tests (run first)

```
python -m pytest -q tests/test_ui_dashboard.py tests/test_voice_eloquent_cpu.py
```

Expected result: `11 passed, 1 skipped`. The skipped test is the real GTCRN model check; it runs once the model file is in `models/`.

Then make sure the older suites still pass (`tests/verify_phase1.py` … `verify_phase6_moodle_study_tools.py`).

## 1. Happy paths

### HP-1 CPU speech recognition
1. Open Chat, press **Ctrl+Alt+U**, say "what is due this week", then press Ctrl+Alt+U again (or pause; recording also stops on silence).
2. You should see "Transcribing...", then your words in Chat, then the AI answering.
3. CPU only: open Task Manager → Performance → GPU. GPU use should not go up while it transcribes.
4. Speed: the automated test decodes 5 s of audio in under 1.5 s (0.57 s measured).
5. Noise reduction (optional): put `gtcrn_simple.onnx` or `gtcrn.onnx` in `models/` and restart. In Settings → VOICE COMMANDS, "Reduce background noise (GTCRN)" can now be ticked.

### HP-2 Voice command with highlighted text
Highlight text in any app with the mouse, press Ctrl+Alt+U and say "explain this". UniMate sends your words plus that text, so the AI knows what "this" means. You do **not** press Ctrl+C yourself.

1. Start UniMate from a terminal so you can see the log.
2. In a browser or Notepad, highlight some text with the mouse.
3. Don't click anywhere else (especially not the mascot). Press **Ctrl+Alt+U**, say "explain this", then press Ctrl+Alt+U again.
4. You should see:
   - The bubble says "Using the text you selected (N characters)."
   - In Chat your message is `explain this`, followed by `[Selected Context]` and the text.
   - The AI answers about that text.
5. If it fails, the terminal shows a line `Selection capture from '<window>': <reason> (N chars)`:
   - `nothing_selected`: the app did not copy anything.
   - `unimate_focused`: UniMate itself had focus when you pressed the hotkey.
6. Clipboard restore (optional): copy a word such as `HELLO` first. After the voice command, paste in Notepad. You should still get `HELLO`.
7. Negative checks:
   - Nothing highlighted → only your words are sent.
   - Untick "Include highlighted text from other apps" in Settings → only your words are sent.

> Note: the highlighted text is sent to the configured LLM provider.

### HP-3 Chat assist mode + streaming
1. Set the **Mode** dropdown at the top of Chat to **Socratic Only**.
2. Restart the app. It should still say Socratic Only (`preferences.assist_mode = "socratic"`).
3. Streaming text and the step pill (for example "Checking Rubric... 2") appear once Track A's agent emits `TOKEN_DELTA` / `STEP_PROGRESS`. Until then they are covered by `test_chat_streaming_step_pill_and_assist_mode`.
4. The mode does not change the AI's answers yet; that also needs Track A.

### HP-4 Dashboard
1. Open **Dashboard**. From top to bottom you should see:
   - **DAILY BRIEFING**, with "Updated HH:MM" at the bottom.
   - **STUDY PLAN**: the pending study plan, if there is one.
   - **NUDGE** badge: "No study time planned for …", for deadlines under 5 days away with no study block.
   - **DEADLINES**, grouped as Due in 24 hours / Due in 3 days / Later. Each row shows hours left, submission status, and **Start Work** / **Schedule Block** buttons.
   - TODAY / UPDATES FROM MOODLE / NEXT 7 DAYS / **COURSE PULSE**.
2. Briefing cache: note the "Updated" time, switch tabs and come back. The time should not change, and no AI call is made.
3. **Schedule Block** shows a STUDY PLAN for that one deadline:
   - **Add plan** writes it to the local calendar only; nothing is sent to Moodle.
   - **Skip** discards it.
4. **Start Work** switches to Chat, sends "Let's start work on …", and selects the assignment in the Assignments tab.

### HP-5 Assignments + Settings
**Assignments**
1. The dropdown lists recent Moodle assignments.
2. Without Track A/B data each one shows "No rubric yet" / "No files yet"; this is expected. The rubric badges, AI-policy banner, file list and style badge are covered by `test_assignments_tab_reads_rubric_and_live_events`.
3. **Start in Chat** does the same as Start Work.

**Settings → STUDENT PROFILE**
1. Set Major to DSC, Study hours to `13:00`–`16:00`, Study block to 45 min, then click **Save profile**. It should show "Saved."
2. Ask in Chat "find me a free 1-hour slot tomorrow". Every slot should fall between 13:00 and 16:00.
3. Set an end time earlier than the start time. It should show "Not saved: …".

**Settings → STATUS** shows the LLM, Moodle, speech model, GTCRN model, watcher and tool count.

## 2. Edge cases and failure states

| ID | How | Expected |
|---|---|---|
| EC-1 Non-Windows | `test_selection_capture_no_ops_off_windows` | Selection capture returns `""`, no error |
| EC-2 No GTCRN model | Start without the model | App starts normally, the GTCRN box is greyed out, Status says "model not found", voice still works |
| EC-3 Silence | Press Ctrl+Alt+U and say nothing | "Didn't catch that"; the mascot goes back to idle (or listening, if a lecture is recording) |
| FS-1 Empty DB | `test_tabs_and_empty_state`, `test_fresh_db_has_zero_demo_data` | "No synced courses yet. Connect Moodle in Settings…", zero demo data |

## 3. Not covered yet (other tracks)

- `btn_snip` (Track C), the `voice_samples` picker (Track B), assist mode affecting answers and real streaming events (Track A).
