# UniMate

Local-first desktop AI agent and animated 2D companion for university students (PySide6 + Parakeet TDT 0.6B v3 INT8 + SQLite FTS5 + LLM ReAct agent).

## Architecture
- **Phase 1 · Brain, Memory & Safety Gate**
  - **`core/config.py`**: Loads `.env` (`auto`, `gemini` defaulting to `gemini-3.1-flash-lite-preview`, `openai`, `groq`, `openrouter`, `ollama`).
  - **`core/events.py` & `ui/qt_bridge.py`**: Thread-safe pub/sub `EventBus` forwarded onto the Qt GUI thread.
  - **`core/memory.py`**: Local SQLite store (`data/unimate.db`, WAL mode) with courses, deadlines, materials, calendar events, notes, lectures, **flashcards**, **FTS5 full-text slide/lecture/note search**, emails, submissions, persistent pending approvals, audit log, chat history, and preferences.
  - **`core/tools.py` & `core/policy.py`**: 3-tier human-in-the-loop **Safety Gate** (`READ` auto, `REVERSIBLE` auto + 1-click Undo, `CONFIRM` mandatory Approval Card).
  - **`core/llm.py`, `core/agent.py`, `core/runtime.py`**: Real LLM function-calling ReAct loop (`max_steps <= 6`) with **Eloquent-style `DynamicFallbackProvider`** (automatic model & cross-provider failover with cooldowns on `429`/`402`/`503`/`504`/`404`/`auth`), duplicate-call guard, and Socratic tutoring default. Zero hardcoded keyword routers; the LLM makes every tool decision.
- **Phase 2A · Agentic Local Lecture Note-Taker (Parakeet Only)**
  - **`core/audio.py`**: Eloquent-style audio capture supporting **Microphone only**, **System audio (Windows WASAPI loopback via `PyAudioWPatch`)**, and **Mic + System audio (meetings)** with anti-aliased streaming 16 kHz resampling and idle silence flushing.
  - **`core/speech.py`**: 100% local **NVIDIA Parakeet TDT 0.6B v3 INT8** + **Silero VAD** via `sherpa-onnx` (**25 European languages**). Auto-reuses local model folders before downloading.
  - **`core/lecture.py` & `tools/lecture_tools.py`**: Live FTS5 timestamped indexing, bookmarks, Markdown transcript export (`data/notes/`), optional LLM post-lecture wrap-up, push-to-talk voice ask, and **Anki-ready `.csv` flashcard export** (`data/flashcards/`).
  - **`core/scheduler.py`**: **Ask-only** calendar prompt. **Never auto-starts recording**; pops a bubble (`Start Notes` / `Not in class`) when a scheduled event begins and persists dismissed events.
  - **`core/hotkeys.py`**: Native Windows global hotkeys (non-colliding with Eloquent):
    - `Ctrl+Alt+L`: Start / stop lecture note-taking
    - `Ctrl+Alt+B`: Bookmark current lecture moment
    - `Ctrl+Alt+U`: Toggle voice ask UniMate
- **Phase 3A · Real Moodle Mobile API & PyMuPDF Reader** *(adapted from [mehdiaskri/moodle-copilot](https://github.com/mehdiaskri/moodle-copilot), MIT License)*
  - **`core/moodle.py` & `tools/moodle_tools.py`**: Native Moodle WebService client (`MOODLE_URL` + `MOODLE_TOKEN`, or `login/token.php`), active-semester auto-detection, assignment deadlines & live submission status, upcoming Moodle calendar sync, forum announcements, grades, SHA-256 deduplicated downloads (50 MB cap), page-by-page **PyMuPDF / `.ipynb` / text FTS5 indexing**, `document_read_pages`, and **`CONFIRM`-gated draft uploads** (`webservice/upload.php` + `mod_assign_save_submission`, never locked for grading).

## Setup & Run
Copy `.env.example` to `.env` and set an API key (for example `GEMINI_API_KEY=...`, `OPENAI_API_KEY=...`, `GROQ_API_KEY=...`, or `UNIMATE_PROVIDER=ollama`), then double-click **`run.bat`** or run:
```powershell
python main.py
```

## Verify
```powershell
python tests/verify_phase1.py
python tests/verify_phase2_lecture.py
python tests/verify_phase3_moodle.py
```
