# UniMate

**Autonomous Desktop AI Study & Career Agent for University Students**
*(XMUM AI Agent Innovation Competition 2026)*

- **Demo Video & Presentation Slides (Google Drive):** https://drive.google.com/drive/folders/1qwZ2AWo_mdpPS-h-84WsEmxLqK6ezeti?usp=sharing

UniMate is a local-first desktop AI companion that moves beyond passive browser chatbots. It perceives your desktop context, syncs Moodle in the background, transcribes lectures 100% offline on CPU, executes multi-step coursework and career workflows across **58 real tools**, compiles publication-grade LaTeX CVs and HTML-to-PDF reports, and learns from past tool faults, all protected by a **3-tier Human-in-the-Loop safety policy**.

----

## Key Capabilities

### 1. Multi-Agent LangGraph Brain & 3-Layer Memory
- **Real LLM Supervisor Routing (`core/graph.py`, `core/graph_nodes.py`):** Routes turns dynamically across 3 specialized subgraphs (**Course & Career**, **Assignment + Rubric Critic**, and **Lecture Notes**) with zero hardcoded keyword routers and `SqliteSaver` checkpoint persistence.
- **Dynamic Multi-Model Failover (`core/llm.py`, `core/config.py`):** Silent cooldown failover across Gemini models (`gemini-3.8-flash` -> `3.7` -> `3.6` -> `3.5` -> `3-flash-preview` -> `2.5-flash` -> Flash-Lite) and OpenAI-compatible providers (`Groq`, `OpenAI`, `OpenRouter`, `Ollama`), including cross-model tool-call replay.
- **3-Layer Persistent SQLite Memory (`core/memory.py`):**
  1. **Themed Conversations** with automatic turn compaction preserving tool-call pairs.
  2. **Long-Term Student Profile** remembering degree, skills, projects, and career goals across threads.
  3. **Episodic Fault-Learning (`<learned_lessons>`):** Automatically captures actionable tool/formatting errors (ignoring transient rate-limit/timeout noise), deduplicates them, and injects them into future runs so the agent avoids repeating the same fault.

### 2. 3-Tier Human-in-the-Loop Safety Gate (`core/policy.py`)
Every one of UniMate's 58 tools is governed by risk tier and logged to a local SQLite audit trail:
- **`READ` (Tier 1):** Auto-executes (Moodle sync, FTS5 search, live web search, template lookup).
- **`REVERSIBLE` (Tier 2):** Auto-executes with **1-Click Undo** (study blocks, notes, flashcards, workspace files, compiled PDFs, sandbox runs).
- **`CONFIRM` (Tier 3):** Pauses execution via LangGraph interrupt and shows an approval bubble (pasting into external apps, accessing local PC files, Moodle draft-only upload, launching Outlook, custom sandbox commands).

### 3. Proactive Academic Hub & Privacy-First Class Reminders
- **Background Moodle Watcher (`core/moodle.py`, `core/proactive.py`):** Polls Moodle Mobile Web Services every 30 minutes for deadlines, quizzes, grades, and announcements (with an LLM announcement date parser and `UNIMATE_MOODLE_SEND_SELF_ONLY=true` safety guard).
- **Timetable Import (`core/timetable.py`):** Import `.ics` calendar files or upload a **screenshot/photo of your timetable** parsed by Vision LLM.
- **Ask-Only Class Reminders (`core/scheduler.py`):** Never auto-starts recording; pops a polite desktop bubble (`Start Notes` / `Not in class`) when a scheduled lecture begins.

### 4. Offline CPU Speech, Desktop Control & Lip-Synced Voice
- **100% Local Lecture Capture (`core/audio.py`, `core/speech.py`, `core/lecture.py`):** Dual-source capture (Microphone + Windows WASAPI system loopback) processed locally on CPU with **NVIDIA Parakeet TDT 0.6B v3 INT8**, **Silero VAD**, and **GTCRN** denoising via `sherpa-onnx` (zero audio leaves your laptop). Indexes transcripts into SQLite FTS5 and exports Anki-ready flashcards.
- **Cross-App Highlight-to-Reply & Dictation (`core/voice_commands.py`, `tools/capture_tools.py`):** Highlight an incoming email or form, press `Ctrl+Alt+U`, speak your instruction, and approve **Paste into App** (clean plain text, tracks Reply window focus). Press `Ctrl+Alt+D` for pure speech-to-cursor dictation.
- **Screen Snip Vision:** Capture any equation, chart, or slide region on screen for grounded multimodal explanation rendered with Markdown + LaTeX math.
- **Real-Time Streaming TTS (`core/tts.py`, `ui/mascot_canvas.py`):** Streaming Gemini neural TTS with disk replay cache, randomized cached thinking voice fillers, RMS-driven mascot mouth lip-sync, and instant barge-in stop (`Ctrl+Alt+S`).

### 5. Jailed Code Sandbox, Deep Web Research & Real Document Compilers
- **Tier-1 Code Sandbox (`core/sandbox.py`, `tools/assignment_tools.py`):** Executes Python, Jupyter (`.ipynb`), R, SQL, C++, Java, and Octave inside isolated assignment folders with stripped secret env vars, process-group timeouts, rubric tracking, and Academic Style Calibration (`core/style.py`).
- **Multi-Tier Live Web Research (`core/web_search.py`, `tools/web_tools.py`):** Bright Data SERP -> Gemini Grounding -> DuckDuckGo failover with up to 20 results/query and an SSRF-safe webpage reader.
- **Production Document Compilers (`core/docgen.py`):**
  - **LaTeX -> PDF (TinyTeX):** 3 verified standalone 1-page CV templates (`classic`, `academic`, `modern`).
  - **HTML+CSS+SVG -> PDF (Playwright Chromium / headless Edge):** Verified A4 `executive` and `academic` report templates with hero banners, KPI cards, styled tables, and inline SVG visuals.
  - **PPTX & DOCX builders** plus a non-modal side-by-side in-app file previewer.

---

## Global Hotkeys (Windows)

| Hotkey | Action |
| :--- | :--- |
| `Ctrl+Alt+U` | Voice Ask (auto-grabs highlighted text from active app) |
| `Ctrl+Alt+D` | Instant offline speech-to-cursor dictation |
| `Ctrl+Alt+L` | Start / stop offline lecture note-taking |
| `Ctrl+Alt+B` | Drop a timestamped lecture bookmark |
| `Ctrl+Alt+S` | Stop TTS voice playback immediately (barge-in) |

---

## Setup & Run

1. **Install dependencies** (Python 3.11+ recommended):
   ```powershell
   pip install -r requirements.txt
   ```
   *(Optional for HTML-to-PDF and LaTeX CVs: `playwright install chromium` and TinyTeX `pdflatex`.)*

2. **Configure environment variables:**
   Copy `.env.example` to `.env` and add at least one LLM API key (e.g. `GEMINI_API_KEY=...`, `GROQ_API_KEY=...`, `OPENAI_API_KEY=...`, or `UNIMATE_PROVIDER=ollama`).
   *(Never commit `.env`, Moodle tokens, or `data/unimate.db`.)*

3. **Launch UniMate:**
   ```powershell
   python main.py
   ```
   Or double-click `run.bat`.

---

## Testing & Verification

UniMate ships with **75+ automated pytest cases** and **Phase 1 to 6 integration scripts** covering the LangGraph supervisor, 3-tier policy engine, tool schemas, offline speech, Moodle client, sandbox isolation, LaTeX/HTML/PPTX compilers, TTS streaming/lip-sync, episodic fault-learning, and PySide6 UI:

```powershell
python tests/verify_phase1.py
python tests/verify_phase2_lecture.py
python tests/verify_phase3_moodle.py
python -m pytest tests/ -q
```

---

## Full Technology & Open-Source Disclosure

In full compliance with the XMUM AI Agent Innovation Competition 2026 rules, UniMate uses and discloses the following platforms, models, libraries, and prior/open-source components:

- **Agent Framework & LLMs:** `LangGraph`, `LangChain Core`, Google Gemini API (`gemini-3.8-flash` / `3.5-flash` / `2.5-flash` / `3.1-flash-lite` + Gemini TTS), OpenAI/Groq/OpenRouter/Ollama-compatible failover.
- **Offline Speech & Audio:** `NVIDIA Parakeet TDT 0.6B v3 INT8`, `Silero VAD`, `GTCRN`, `sherpa-onnx`, `sounddevice`, `PyAudioWPatch`, `numpy`.
- **Desktop UI & Storage:** `PySide6` (Qt 6), `SQLite` (WAL + FTS5), `PyMuPDF` (`fitz`), `matplotlib` (LaTeX math rendering in chat).
- **Document Compilation & Web:** `TinyTeX` (`pdflatex`), `Playwright` Chromium, `python-pptx`, `python-docx`, `ReportLab`, `BeautifulSoup4`, `requests`, `httpx`, `Bright Data SERP`, `DuckDuckGo` (`ddgs`), `Moodle Mobile Web Services`.
- **Open-Source & Prior Work Reuse:**
  - Moodle Mobile WS client patterns adapted from [mehdiaskri/moodle-copilot](https://github.com/mehdiaskri/moodle-copilot) (MIT License).
  - Offline CPU speech pipeline and dynamic provider failover patterns adapted from [EllouziMedAmin/Eloquent](https://github.com/EllouziMedAmin/Eloquent).

## Privacy & PNC Compliance
All secrets (`.env`), Moodle credentials (`data/moodle_config.json`), local databases (`data/unimate.db`), audio, notes, and career files (`data/career/`) are strictly excluded via `.gitignore` and stored locally on the user's machine. No Personal, Non-Public, or Confidential (PNC) data is included in this repository.
