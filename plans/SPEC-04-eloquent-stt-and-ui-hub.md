# SPEC-04: CPU-Only Eloquent STT User Commands & 4-Tab PySide6 Study Hub

**Track:** D (Engineer 4)  
**Context:** Students need hands-free CPU-only voice commands (using `EllouziMedAmin/Eloquent`) that work in noisy classrooms with highlighted text context, plus a visual 4-tab Study Hub surfacing synced Moodle deadlines, rubrics, personalized schedules, voice calibration, and live streaming responses.  
**References:** `PRD.md` §2.1–2.5 & §4, `MVP.md` §2, §5, §8 & §9, `core/speech.py`, `core/lecture.py`, `core/hotkeys.py`, `ui/companion_window.py`, `ui/states.py`.

---

## 1. Behavior (Given / When / Then)

### Happy Paths
- **HP-1 (CPU-Only Eloquent STT Pipeline):** Given `Ctrl+Alt+U` (or dock Voice button), when `core/voice_commands.py` records mic audio, then it executes **strictly on CPU** (`provider="cpu"`, `CUDA_VISIBLE_DEVICES=""` inside STT init, `OMP_WAIT_POLICY=PASSIVE`), optionally passes 16 kHz frames through Eloquent's **GTCRN CPU ONNX denoiser** (if `gtcrn.onnx` present and enabled in Settings), segments via Silero VAD, and decodes via Parakeet TDT 0.6B v3 INT8 (`< 1.5s` on 5s command).
- **HP-2 (Selection-Aware Voice Commands):** Given highlighted text in any Windows app (VS Code, browser, Word), when the student presses `Ctrl+Alt+U` and speaks *"explain this using Week 4 slides"* (with `voice_grab_selection=true`), then `core/voice_commands.py` snapshots the clipboard, triggers `Ctrl+C`, reads `<selected_text>`, restores the original clipboard, and dispatches `"{transcript}\n\n[Selected Context]\n{selected_text}"` to `AgentRuntime.submit_prompt`.
- **HP-3 (Streaming Chat + Hybrid `assist_mode` Toggle):** Given `_CompanionDrawer` on the `Chat` tab, when a run executes, then the header toggle (`Execute + Socratic` | `Socratic Only` | `Direct Execute`) persists to `preferences.assist_mode`, `STEP_PROGRESS` updates the live status pill, and `TOKEN_DELTA` streams text smoothly into the active bot card.
- **HP-4 (Dashboard "Today" Tab & Personalization):** Given synced Moodle/calendar/grade data, when the user opens the `Dashboard` tab, then it displays:
  - Urgency-grouped deadlines (`<24h`, `<72h`, `>3d`) with `submission_status` and 1-click **"Start Work"** / **"Schedule Block"** buttons.
  - Cached daily briefing (`preferences.daily_briefing_<YYYY-MM-DD>` — 0 extra LLM calls on tab switches).
  - Course & grade pulse + proactive study-block nudge if a deadline `<5d` has no scheduled `unimate` study block.
- **HP-5 (Assignments Tab & Settings Personalization):** Given an active assignment, when the user opens `Assignments`, then it displays the Option C `policy_warning` banner (if present), live `submissions.rubric_json` checklist, `workspace_artifacts` list, and `StyleReport` badge; `Settings` exposes `student_profile` (`major`, `citation_style`, study window hours replacing hardcoded `9:00–19:00`), `voice_samples` picker (`core/style.py`), Eloquent GTCRN toggle, and MCP/runtime status.

### Edge Cases & Failure States
- **EC-1 (Non-Windows Dev Mode):** On macOS/Linux, `selection_grab` gracefully no-ops (`""`), `hotkeys.py` skips Win32 registration cleanly, and `audio_source` defaults to `"mic"` (`sounddevice`) so `pytest tests/test_ui_dashboard.py` and `tests/test_voice_eloquent_cpu.py` pass offscreen (`WA_DontShowOnScreen`).
- **EC-2 (Missing GTCRN Model):** If `gtcrn.onnx` is not found in `discover_model_paths`, `core/speech.py` falls back cleanly to Silero VAD + Parakeet CPU without blocking startup.
- **EC-3 (Empty/Noisy Voice Capture):** If Silero VAD yields silence or empty text, mascot returns cleanly to `IDLE` (or `LISTENING` if lecture recording is active) with the `"Didn't catch that"` notice.
- **FS-1 (Empty Dashboard):** Fresh DB renders clean empty-state prompts (*"Connect Moodle in Settings to sync courses & deadlines"*), zero fake demo data.

---

## 2. Internal & UI Contracts

- **`core/voice_commands.py`:**
  - `capture_selection_windows(timeout_ms: int = 180) -> str` (non-destructive clipboard snapshot/restore, `""` on non-Windows or empty selection).
  - `EloquentCpuPipeline`: wraps `ParakeetEngine` (`provider="cpu"`) + optional `sherpa_onnx.OfflineSpeechDenoiser` (GTCRN) if model file exists.
  - `format_voice_prompt(transcript: str, selected_text: str) -> str`
- **`ui/companion_window.py` (`_CompanionDrawer`):**
  - Tabs: `self.tabs` keys `["chat", "dashboard", "assignments", "settings"]`.
  - Controls: `cmb_assist_mode`, `btn_snip` (triggers region capture -> `screen_snip_analyze`), `chk_gtcrn_denoise`, `chk_voice_selection`, `student_profile` inputs (`major`, `citation_style`, `study_start`, `study_end`, `block_mins`).
- **`core/workspace_tools.py` (`calendar_find_free_slots`):** Reads `study_window_start` / `study_window_end` from `preferences.student_profile` (default `09:00`–`19:00`).

---

## 3. Data Changes (`core/memory.py` preferences)

- `preferences["student_profile"]`: `{major, citation_style, languages, study_window_start, study_window_end, preferred_block_minutes, voice_sample_paths, weak_topics}`.
- `preferences["assist_mode"]`: `"do_then_teach" | "socratic" | "direct"`.
- `preferences["gtcrn_denoise"]`: `bool` (default `True` when model present).
- `preferences["voice_grab_selection"]`: `bool` (default `True`).
- `preferences["daily_briefing_YYYY-MM-DD"]`: `{generated_at, summary_md}`.

---

## 4. UI States (All 4 Tabs)

- **Loading:** Streaming cursor/pulse on active Chat card + `STEP_PROGRESS` label; `"Syncing..."` indicator on Dashboard refresh.
- **Empty:** Clean centered prompts on Chat (`"Press Ctrl+Alt+U..."`), Dashboard (`"No synced courses yet"`), and Assignments (`"Select or ask UniMate to start an assignment"`).
- **Error:** Inline red/amber status banner without clearing previous valid chat or rubric state.
- **Success:** Interactive urgency cards, checked rubric rows, Undo buttons on reversible actions, and Approve/Reject bar for `CONFIRM` actions.

---

## 5. Non-Goals

- macOS `ScreenCaptureKit` or Linux `PipeWire` system-audio loopback.
- Rewriting PySide6 UI in Tauri/React.
- Heavy GPU/Vulkan diarization (`pyannote`/TitaNet) on the short voice-command path.

---

## 6. Acceptance Checklist

- [ ] `core/speech.py` / `core/voice_commands.py` forces `provider="cpu"` and passes `tests/test_voice_eloquent_cpu.py` on synthetic 16 kHz PCM/WAV with and without GTCRN denoiser.
- [ ] `format_voice_prompt` safely packages selected text and falls back to `""` on non-Windows.
- [ ] `ui/companion_window.py` exposes all 4 tabs (`chat`, `dashboard`, `assignments`, `settings`), persists `assist_mode` and `student_profile`, and renders `TOKEN_DELTA` + `RUBRIC_UPDATED` + `POLICY_ADVISORY` headlessly under `WA_DontShowOnScreen`.
- [ ] `calendar_find_free_slots` respects customized `study_window_start` / `study_window_end`.
- [ ] Fresh DB opens with zero fabricated demo data (preserving `test_fresh_db_has_zero_demo_data`).
