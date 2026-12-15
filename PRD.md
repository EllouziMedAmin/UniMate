# UniMate V1 PRD — Agentic University Assistant

**Feature:** End-to-End Agentic Assignment Execution, Personalized Study Hub & CPU Voice Companion  
**Users:** University students across DSC (Python/R), IT (C++/SQL), SWE (Java/Git), and Engineering (Octave/Python) on Windows 11 (demo target), with cross-OS dev support (macOS/Linux)  
**Stack:** Python 3.10+, PySide6, LangGraph (`SqliteSaver` + `interrupt()`/`Command`), `DynamicFallbackProvider` (Gemini/Groq/OpenAI/Ollama), SQLite FTS5 + `sqlite-vec`, Docling + PyMuPDF, MCP Python SDK (`ClientSessionGroup`), Tier-1 Subprocess Sandbox, Eloquent CPU STT (`sherpa-onnx` Parakeet INT8 + Silero VAD + GTCRN)

---

## 1. Problem Statement & Success Metrics

**Problem:** UniMate currently syncs Moodle courses, records lectures locally, and answers FTS5 chat queries, but stops short of doing real coursework. It has no workspace authoring/code-execution tools, cannot resume multi-step runs after `CONFIRM` approvals, lacks semantic search and `.docx`/`.pptx` parsing, hides synced metadata behind a chat-only drawer, and uses generic LLM prose flagged in manual/Turnitin reviews.

**Success Metrics (V1 Prototype — 4-Day Sprint):**
- **End-to-End Completion:** >= 90% completion on scripted assignment fixtures (Moodle spec -> rubric extraction -> workspace build/test -> style calibration -> critic pass -> `CONFIRM` draft upload) within `<= 2` critic repair loops.
- **Fact & Span Integrity:** 100% preservation of code blocks, LaTeX math, numbers, and `[Course · File · Page]` citations across voice-calibrated report rewrites.
- **Hybrid Retrieval:** Improve top-5 concept recall on `.pdf`/`.pptx`/`.docx` + lecture chunks over FTS5-only baseline (`sqlite-vec` + FTS5 RRF).
- **Zero Unapproved Mutations:** 100% of external side-effects (`moodle_submit_draft`, GitHub push/PR, Outlook `.eml`/handoff, non-whitelisted shell commands) blocked until explicit `CONFIRM` approval and resumed cleanly via `Command(resume=...)`.
- **Voice Latency:** CPU-only Eloquent STT command transcription `< 1.5s` for 5s utterances on laptop CPU (0 GPU required).

---

## 2. User Stories & Acceptance Criteria

1. **Execute + Socratic Assignment Co-Pilot (`do_then_teach` default):**  
   *As a student, I want UniMate to build and verify my assignment in an isolated workspace, check it against the Moodle rubric, and then walk me through it with Socratic questions.*  
   - **AC:** Hybrid toggle supports `Execute + Socratic` (default), `Socratic Only`, and `Direct Execute`; `rubric_manage` populates `submissions.rubric_json`; `sandbox_execute` runs tests; `socratic_debrief` cites slide/lecture locators and asks 1–2 check questions; `moodle_submit_draft` pauses at `CONFIRM` and resumes graph on approval.
2. **Natural-Voice Calibration ("Humanization"):**  
   *As a student submitting reports for manual teacher or Turnitin review, I want prose calibrated to my writing voice without altering citations, equations, or technical accuracy.*  
   - **AC:** `core/style.py` extracts `VoiceFingerprint` from `data/voice_samples/`, flags AI-slop clichés/uniformity, locks `<<LOCK_n>>` spans (code/LaTeX/citations/numbers), and runs `style_calibrate` *before* `Rubric Critic`.
3. **Academic Policy Notice (Option C):**  
   *As a student, I want UniMate to warn me when a brief forbids AI without blocking me from completing the workflow.*  
   - **AC:** `policy_scanner` flags restriction phrases into `policy_warning` banner + `audit_log` while still completing the assignment pipeline.
4. **All-in-One Personalized Dashboard & Snip/Email Tools:**  
   *As a student, I want a visual hub for deadlines, rubrics, grades, personalized study blocks, screen snips, and professor email drafts.*  
   - **AC:** Drawer adds **Dashboard ("Today")** (urgency buckets `<24h`/`<72h`/`>3d`, cached daily briefing, `student_profile` study hours) and **Assignments** (live rubric + artifacts); `email_draft` uses LLM + `MemoryStore` (`emails` table -> `.eml`/`mailto:` Outlook handoff, zero org MCP required); `screen_snip_analyze` analyzes captured screen regions.
5. **MCP Ecosystem & CPU Voice Commands:**  
   *As a student, I want UniMate connected to GitHub, Zotero/arXiv, and Obsidian, plus fast hands-free voice commands on CPU.*  
   - **AC:** `ClientSessionGroup` mounts GitHub, Zotero/arXiv, and Obsidian MCP servers scoped per subgraph; `Ctrl+Alt+U` runs Eloquent CPU-only Parakeet + GTCRN denoising + active-selection context capture.

---

## 3. Scope

- **Ships in V1:** LangGraph `StateGraph` + `SqliteSaver` + `interrupt()`/`Command`; Tier-1 jailed cross-OS subprocess sandbox (`python`, `ipynb`, `sql`, `r`, `cpp`, `java`, `custom`) + `.pdf`/`.docx` builder; `core/style.py` voice calibration; Option C policy advisory banner; Docling + `sqlite-vec` + FTS5 RRF; MCP client (`GitHub`, `Zotero/arXiv`, `Obsidian`); API-key LLM `email_draft` (`.eml`/`mailto:`, zero local LLM/SLM weights); `screen_snip_analyze`; CPU Eloquent STT (`Ctrl+Alt+U`); 4-tab PySide6 Hub (`Chat`, `Dashboard`, `Assignments`, `Settings`).
- **Explicitly Out of V1:** Tier-2 Docker sandbox (stretch only); Work IQ Outlook Mail MCP (blocked by org tenant consent); macOS/Linux system-audio loopback (`mic` works cross-OS); Playwright Moodle SSO scraper; proprietary CAD/MATLAB cloud VMs; Tauri/React rewrite; commercial humanizer APIs; multi-user cloud hosting/billing.

---

## 4. Data Model Changes (`core/memory.py` + `data/unimate_checkpoints.db`)

- **`workspace_artifacts` (NEW):** `id, thread_id, assign_id, course_code, rel_path, abs_path, sha256, produced_by, status, updated_at`.
- **`chunks_vec` (NEW `sqlite-vec` `vec0`):** `chunk_id INTEGER PRIMARY KEY, embedding float[dim] distance_metric=cosine` paired with existing `chunks` / `chunks_fts`.
- **`submissions` (EXTEND):** Store structured `rubric_json` items (`id, criterion, points, target_file, check_type, status`), `policy_warning`, `style_report_json`, and `thread_id`.
- **`preferences` (KEYS):** `assist_mode`, `student_profile` (`major, citation_style, languages, study_window_start, study_window_end, preferred_block_minutes, voice_samples, weak_topics`), `daily_briefing_<YYYY-MM-DD>`.
- **`unimate_checkpoints.db` (NEW):** Managed by LangGraph `SqliteSaver` keyed by `thread_id`.

---

## 5. Edge Cases & Failure States

- **Missing Compiler/Runtime:** `sandbox_execute(mode="detect")` probes `shutil.which`. If missing (e.g., no `Rscript`/`g++`), UniMate never fakes a pass—writes code/tests, marks rubric item `"needs_local_run"`, and gives exact CLI instructions.
- **Process Hang / Path Escape:** Subprocess timeouts kill full process tree (`taskkill /T /F` on Win32, `os.killpg` on POSIX); `workspace_file_op` rejects paths resolving outside `data/workspaces/<course>/<assign_id>/`.
- **Runaway Loop / Context Overflow:** `max_critique_iters=2`, `max_tool_steps=8`, `recursion_limit=28`; `SummarizationNode` + `trim_messages` compacts old turns while `<workspace_manifest>` re-hydrates artifact paths.
- **Style Rewrite Corrupts Math/Citations:** Diff assertion verifies every `<<LOCK_n>>` token survives unchanged; auto-reverts to pre-calibrated text on mismatch.
- **MCP Server Offline / `sqlite-vec` Unavailable:** Degrades gracefully to local tools / FTS5-only search with explicit status badge.

---

## 6. Open Questions

1. **Embedding Backend:** Use local lightweight CPU embeddings (e.g., `fastembed` / ONNX `bge-small`) or Gemini `text-embedding-004` API for `chunks_vec`?
2. **Voice Sample Seeding:** Will the video demo use 1–2 pre-loaded sample student essays in `data/voice_samples/` to showcase `VoiceFingerprint` matching?
3. **Moodle Demo Assignment Types:** Which 1–2 assignment types will be featured in the submission video (e.g., Python/Jupyter DSC project + PDF report, or SWE Java/GitHub repo)?
