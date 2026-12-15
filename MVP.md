# UniMate MVP: From Local Companion Prototype to a Reliable Agentic University Assistant

**Prepared:** 12 December 2026  
**Audience:** 3–4 backend engineers executing a 4-day hackathon sprint (Windows 11 video prototype + reproducible code repository submission, with cross-OS developer ergonomics for macOS/Linux).  
**Status:** Design proposal anchored to [PRD.md](./PRD.md) and specs in [`plans/`](./plans/README.md).

---

### Honest 5-Tier Implementation Status (Observed in Repository Baseline)
1. **Implemented and verified in codebase (`tests/verify_phase1.py`, `tests/verify_phase2_lecture.py`, `tests/verify_phase3_moodle.py`):**
   - **Brain & Multi-Provider Failover:** Typed `.env` config (`core/config.py`), `DynamicFallbackProvider` across Gemini (`google-genai`), OpenAI, Groq, OpenRouter, and Ollama with escalating cooldowns (`75s -> 900s -> 2700s`) and Gemini 3+ `skip_thought_signature_validator` (`core/llm.py`), bounded ReAct `AgentLoop` (`max_steps=6`, duplicate-call guard in `core/agent.py`), `EventBus` (`core/events.py`), and single-worker `AgentRuntime` (`core/runtime.py`).
   - **3-Tier Safety Gate & Local SQLite Store:** `RiskTier` (`READ`, `REVERSIBLE`, `CONFIRM`) with persistent `approvals` and `audit_log` + 1-click Undo snapshots (`core/policy.py`, `core/tools.py`), plus 14 SQLite WAL tables and `chunks_fts` FTS5 virtual table (`core/memory.py`).
   - **25 Registered Tools (`tools/`):** 11 Moodle/doc tools (`moodle_tools.py`, including SHA-256 deduplicated downloads up to `50 MB`, PyMuPDF/`.ipynb`/text extraction, and `CONFIRM`-gated `mod_assign_save_submission` unlocked draft upload), 7 workspace tools (`workspace_tools.py`), and 7 Parakeet lecture/Anki CSV tools (`lecture_tools.py`).
   - **Local Lecture & Audio:** Mic + Windows WASAPI loopback (`PyAudioWPatch`) + anti-aliased `StreamResampler` (`core/audio.py`), CPU-only `parakeet-tdt-0.6b-v3-int8` + `silero_vad.onnx` via `sherpa-onnx` (`core/speech.py`), ask-only `LectureReminderScheduler` (`core/scheduler.py`), and Win32 global hotkeys `Ctrl+Alt+L/B/U` (`core/hotkeys.py`).
   - **UI Shell:** Procedural 2D owl-bot `MascotCanvas` (`ui/mascot_canvas.py`), `QtEventBridge` (`ui/qt_bridge.py`), hover dock, speech bubble, and 2-tab drawer (`Chat` + `Settings`) (`ui/companion_window.py`).
   *(Note: Running `verify_phase1.py` on the current WSL Python 3.10 environment failed at `test_tool_schemas_and_gemini_compat` due to missing `google-genai` in the global system Python; dependencies require an isolated `.venv`.)*
2. **Partially implemented / orphaned stubs in codebase:**
   - `emails` and `submissions` (with `rubric_json`) SQLite tables and `courses.ta_email` exist in `core/memory.py`, and `"email"` (`Gmail`) and `"snip"` (`Snip`) badges exist in `ui/states.py`, but zero tools or UI panels currently back them.
   - `start_voice_command` (`Ctrl+Alt+U`) works for basic mic-to-prompt dispatch (`core/lecture.py`), but lacks Eloquent's CPU GTCRN denoiser and active-window selection capture.
3. **Documented / planned in `PRD.md` & `plans/` (not yet built):**
   - LangGraph `StateGraph` + `SqliteSaver` + `interrupt()`/`Command(resume=...)` resumable HITL (`SPEC-01`), Tier-1 multi-language sandbox + workspace tools + `core/style.py` voice calibration (`SPEC-02`), Docling + `sqlite-vec` hybrid RAG + `ClientSessionGroup` MCP + API-key LLM `email_draft` + `screen_snip_analyze` (`SPEC-03`), and Eloquent CPU STT + 4-tab Study Hub UI (`SPEC-04`).
4. **Proposed stretch goal (post-V1 or time-permitting):**
   - Tier-2 Docker container isolation driver (`docker run --network=none --memory=512m`) inside `core/sandbox.py`.
5. **Explicitly out of scope (V1):**
   - Microsoft Work IQ Outlook Mail MCP (blocked by organization tenant-admin consent), Playwright Moodle SSO scraping (university Moodle Mobile WS is confirmed working), macOS/Linux system-audio loopback, commercial third-party humanizer APIs, Tauri/React rewrite, cloud multi-tenancy/billing.

---

## 1. Executive Recommendation

Build **one reliable, end-to-end agentic assignment and study workflow** on top of UniMate's existing local-first foundation rather than scattering effort across unverified tools or cloud infrastructure:

1. **Upgrade the brain (`SPEC-01`)** from a non-resumable 6-step loop to **LangGraph (`StateGraph` + `SqliteSaver`)** so `CONFIRM` approvals pause via `interrupt()` and resume cleanly via `Command(resume=...)`, with a bounded **Rubric Critic** (`max_critique_iters=2`) and a **Hybrid Assist Mode Toggle** defaulting to **Execute + Socratic Breakdown** (`do_then_teach`).
2. **Give the agent real hands (`SPEC-02`)** via a **Tier-1 Jailed Subprocess Sandbox** (`core/sandbox.py`), concise unified tools (`workspace_file_op`, `sandbox_execute`, `rubric_manage`, `report_build_document`), and a **`core/style.py` Voice Calibrator** that strips AI-slop clichés while locking code/LaTeX/citations (`<<LOCK_n>>`).
3. **Upgrade perception & ecosystem (`SPEC-03`)** via **Docling + `sqlite-vec` + FTS5** hybrid RAG, **MCP (`ClientSessionGroup`)** for **GitHub**, **Zotero/arXiv**, and **Obsidian**, plus a local **LLM + `MemoryStore` Outlook `email_draft`** (`.eml`/`mailto:`) and **`screen_snip_analyze`**.
4. **Surface metadata & CPU voice commands (`SPEC-04`)** via a **4-Tab PySide6 Study Hub** (`Chat`, `Dashboard`, `Assignments`, `Settings`) and **Eloquent CPU-only STT** (`provider="cpu"`, GTCRN denoiser, selection-aware `Ctrl+Alt+U`).

The strongest hackathon MVP is not the one with 40 half-tested tools—it is the one with **concise, subgraph-scoped, verified tools** that reliably take a real Moodle assignment from brief -> rubric -> tested artifact -> natural-voice report -> Socratic walkthrough -> 1-click approved draft upload.

---

## 2. The Product in Plain Language

UniMate is a local-first desktop AI companion that sits on a student's screen, syncs directly with Moodle, captures lectures locally on CPU, and actually completes, verifies, and teaches coursework:
- **On the Dashboard:** Students see urgency-sorted deadlines (`<24h`, `<72h`, `>3d`), a cached daily briefing, grades, and personalized study blocks tuned to their major (`DSC`, `SWE`, `IT`, `ENG`) and preferred study hours.
- **On Assignments:** Given a Moodle assignment, UniMate extracts the rubric into `submissions.rubric_json`, flags any *"AI is forbidden"* clause via an advisory banner (Option C, never blocking full execution), researches slides/lectures/arXiv, writes and runs code/reports in an isolated workspace, calibrates prose to the student's writing voice, passes a Rubric Critic check, and then delivers a **Socratic breakdown** before asking to upload the Moodle draft.
- **On Voice & Screen:** Pressing `Ctrl+Alt+U` triggers Eloquent's CPU-only STT (with optional highlighted text context), while `snip` explains diagrams/errors on screen and `email_draft` writes grounded professor emails straight from course memory.

### MVP Success From Two Viewpoints
- **Product evidence:** In a live Windows 11 video walkthrough, a student triggers Moodle sync, completes a real coding/report assignment end-to-end in `Execute + Socratic` mode, edits/approves the Moodle draft, drafts a TA Outlook email, and runs a CPU voice command over highlighted text.
- **Engineering evidence:** Repeatable `pytest` integration & trajectory tests verifying `SqliteSaver` pause/resume, path-jail safety, `<<LOCK_n>>` preservation, missing-runtime honesty, `Docling`+`sqlite-vec` retrieval, and headless Qt UI states (`WA_DontShowOnScreen`).

---

## 3. What to Build

### V1 Feature Boundary
1. **Stateful Supervisor & Subgraphs (`core/graph.py`):** LangGraph Supervisor routing between Course/Logistics, Assignment Execution, and Lecture/Study subgraphs with `SqliteSaver` checkpoints (`data/unimate_checkpoints.db`), `SummarizationNode`/`trim_messages`, `policy_scanner` (Option C advisory banner), `Rubric Critic` (`<= 2` iterations), and `socratic_debrief`.
2. **Hybrid Assist Mode Toggle:** Explicit selector (`Execute + Socratic` [default], `Socratic Only`, `Direct Execute`) persisted in `preferences`, with soft intent override when the user explicitly asks to only quiz or only patch.
3. **Tier-1 Assignment Sandbox & Concise Toolset (`core/sandbox.py`, `tools/assignment_tools.py`):** Jailed `data/workspaces/<course>/<assign_id>/` execution with Windows/POSIX process-group timeout cleanup across `python`, `ipynb`, `sql`, `r`, `cpp`, `java`, and `custom` (`CONFIRM`-gated), plus `workspace_file_op`, `rubric_manage`, and `report_build_document` (`.pdf`/`.docx`).
4. **Natural-Voice Calibration (`core/style.py`):** `VoiceFingerprint` from `data/voice_samples/`, deterministic AI-slop/burstiness linter, `<<LOCK_n>>` protection for code/LaTeX/numbers/citations, executed *before* `Rubric Critic`.
5. **Hybrid Retrieval (`core/retrieval.py`):** `Docling` (`DocumentConverter`) for `.pdf`/`.pptx`/`.docx` + `sqlite-vec` `vec0` cosine KNN fused with existing `chunks_fts` BM25 via Reciprocal Rank Fusion (RRF).
6. **Prioritized MCP + API-Key Outlook Email & Snip (`core/mcp_client.py`, `tools/capture_tools.py`):** `ClientSessionGroup` mounting **GitHub**, **Zotero/arXiv**, and **Obsidian/Filesystem** MCP servers (scoped per subgraph, `RiskTier`-wrapped); `email_draft` powered by configured cloud LLM API key (`DynamicFallbackProvider`, no local SLM/LLM) + `MemoryStore` (`.eml`/`mailto:` Outlook launch); `screen_snip_analyze` via Qt screen grab + multimodal LLM API.
7. **CPU-Only Eloquent STT (`core/voice_commands.py`, `core/speech.py`):** Direct CPU-only (`provider="cpu"`) integration of `EllouziMedAmin/Eloquent` (Parakeet INT8 + Silero VAD + optional GTCRN CPU denoiser) with active-selection context capture on `Ctrl+Alt+U`.
8. **4-Tab PySide6 Hub (`ui/companion_window.py`):** Live token streaming + step progress in `Chat`, **Dashboard ("Today")** triage + cached daily briefing + `student_profile`, **Assignments** (rubric checklist, artifacts, policy banner, voice calibration badge), and **Settings** (voice samples, MCP/runtime health, audit/undo).

### Explicitly Not in V1
Tier-2 Docker container execution (documented stretch goal only); Microsoft Work IQ Outlook Mail MCP; Playwright SSO Moodle scraping; macOS `ScreenCaptureKit` / Linux `PipeWire` system-audio loopback; proprietary CAD/MATLAB cloud VMs; Tauri/React UI rewrite; commercial paraphraser APIs; multi-tenant cloud deployment/payments.

---

## 4. Suggested Architecture

```text
PySide6 Mascot + 4-Tab Study Hub (Chat / Dashboard / Assignments / Settings)
   │  QtEventBridge (TOKEN_DELTA, STEP_PROGRESS, RUBRIC_UPDATED, APPROVAL_REQUESTED)
   ▼
AgentRuntime  ◄──  Eloquent CPU STT (Ctrl+Alt+U + GTCRN + Active Selection)
   │
   ▼
LangGraph Supervisor (SqliteSaver: data/unimate_checkpoints.db)
   ├── SummarizationNode + trim_messages + <workspace_manifest> re-hydration
   ├── policy_scanner (Option C: advisory banner, full execution proceeds)
   │
   ├──► Course & Logistics Subgraph (Moodle WS + Calendar + email_draft)
   ├──► Lecture & Study Subgraph (Parakeet + Anki CSV + Obsidian MCP)
   └──► Assignment Execution Subgraph
           ├── rubric_manage -> submissions.rubric_json
           ├── workspace_file_op + sandbox_execute (Tier-1 Jail)
           ├── style_calibrate (core/style.py + <<LOCK_n>> integrity check)
           ├── rubric_critic (<= 2 fix loops)
           ├── socratic_debrief (citations + check questions)
           └── interrupt() -> CONFIRM Approval Card -> Command(resume=...) -> moodle_submit_draft
   │
   ├──► Hybrid RAG (core/retrieval.py: Docling + FTS5 + sqlite-vec RRF)
   └──► MCP Hub (core/mcp_client.py: ClientSessionGroup -> GitHub / Zotero-arXiv / Obsidian)
```

---

## 5. Technology Choices & Alternatives

| Area | Recommended V1 | Alternatives Considered | Why This Fits UniMate's 4-Day Sprint |
| :--- | :--- | :--- | :--- |
| **Orchestration & HITL** | **LangGraph** (`StateGraph` + `SqliteSaver` + `interrupt()`/`Command`) | Pydantic AI + DBOS; custom `AgentLoop` | Solves UniMate's exact blocker: resuming multi-step tool runs after `CONFIRM` approvals while persisting `artifacts` & `rubric_items` per `thread_id`. |
| **LLM Routing** | Existing **`DynamicFallbackProvider`** wrapped in LangChain `BaseChatModel` | Single provider SDK; LiteLLM proxy | Preserves UniMate's tested Gemini/Groq/OpenAI/Ollama cooldown & failover without running a separate proxy server. |
| **Sandbox** | **Tier-1 Jailed Subprocess Runner** (`core/sandbox.py`) | Tier-2 Docker per run; E2B cloud microVMs | Works natively on Windows 11 & macOS/Linux with zero Docker daemon dependency; Tier-2 Docker hooks cleanly as a stretch driver. |
| **Document Parsing** | **Docling** (`DocumentConverter`) + fast PyMuPDF fallback | PyMuPDF-only; LlamaParse cloud | Adds `.docx`, `.pptx`, table/layout, and OCR PDF extraction locally. |
| **Hybrid Search** | **SQLite FTS5 + `sqlite-vec` (`vec0`)** with RRF | ChromaDB / Qdrant; FTS5-only | Single-file SQLite persistence inside existing `data/unimate.db`; zero external vector DB daemon. |
| **External Tools** | **MCP Python SDK** (`ClientSessionGroup` + `FastMCP`) | Custom REST wrappers per app | Mounts GitHub, Zotero/arXiv, and Obsidian with uniform `RiskTier` wrapping and subgraph scoping. |
| **Email** | **Cloud LLM API Key + `MemoryStore` -> `.eml` / `mailto:`** | Work IQ Outlook MCP; on-device SLM; raw SMTP | Work IQ MCP requires org Microsoft 365 admin consent and on-device SLMs are too heavy on student laptops; cloud API-key drafting (`DynamicFallbackProvider`) is lightweight and uses `courses`/`announcements`/`chunks`. |
| **Humanization** | **`core/style.py`** (`VoiceFingerprint` + slop linter + `<<LOCK_n>>`) | Dual-LLM + 1 GB RoBERTa detector; paid APIs | Preserves math/code/citations deterministically in <2s without extra 1 GB downloads or paid keys. |
| **Voice Commands** | **Eloquent CPU STT** (`sherpa-onnx` Parakeet INT8 + Silero VAD + GTCRN) | Whisper GPU; cloud STT API | Teammate-built, 100% CPU, offline, low latency, reuses existing local model cache. |
| **Desktop UI** | **PySide6** (extend existing `MascotWindow` & `_CompanionDrawer`) | Tauri v2 + React/Next.js | Avoids a multi-week UI rewrite while preserving the procedural `MascotCanvas` and hover dock. |

### 4-Day Parallel Ownership Paths `[Estimate]`

| Track | Spec | Engineer Focus | Primary Files Owned |
| :--- | :--- | :--- | :--- |
| **A** | [`SPEC-01`](./plans/SPEC-01-langgraph-brain-hitl.md) | LangGraph Brain, Checkpointing, Policy Advisory & Socratic Debrief | `core/graph.py`, `core/policy_guard.py`, `core/runtime.py`, `core/events.py` |
| **B** | [`SPEC-02`](./plans/SPEC-02-sandbox-workspace-tools.md) | Tier-1 Multi-Language Sandbox, Workspace Tools & Voice Calibrator | `core/sandbox.py`, `core/style.py`, `tools/assignment_tools.py`, `core/memory.py` (artifacts/rubric) |
| **C** | [`SPEC-03`](./plans/SPEC-03-rag-mcp-email-snip.md) | Docling + `sqlite-vec` Hybrid RAG, MCP Hub, Email & Screen Snip | `core/retrieval.py`, `core/mcp_client.py`, `mcp_server.py`, `tools/capture_tools.py`, `data/mcp_servers.json` |
| **D** | [`SPEC-04`](./plans/SPEC-04-eloquent-stt-and-ui-hub.md) | Eloquent CPU STT Commands, 4-Tab Study Hub UI & E2E Tests | `core/voice_commands.py`, `core/speech.py`, `ui/companion_window.py`, `tests/test_*.py` |

---

## 6. Retrieval, Rubric, Persistence & Humanization Design

### Hybrid Retrieval (`core/retrieval.py`)
1. `Docling` (`DocumentConverter`) converts `.pdf`, `.pptx`, `.docx` into Markdown with page/slide locators; simple digital PDFs can fast-path through existing `extract_document_pages` (`core/moodle.py`) for speed.
2. `MemoryStore` maintains `chunks_fts` (BM25) and `chunks_vec` (`sqlite-vec` `vec0` cosine distance) in `data/unimate.db`, fused via Reciprocal Rank Fusion (`1 / (60 + rank)`). If `sqlite-vec` or embeddings are unavailable offline, retrieval degrades cleanly to FTS5.

### Multi-Step Rubric & Artifact Persistence
1. **Ingestion & Decomposition:** `moodle_get_assignment_details` + attached brief pages -> `rubric_manage` writes structured `RubricItem`s into `submissions.rubric_json`.
2. **5-Layer Persistence Across Turns:**
   - Permanent paths in `data/workspaces/<course>/<assign_id>/` tracked in `workspace_artifacts` (SHA-256).
   - Shared LangGraph typed state channels (`artifacts`, `rubric_items`, `last_exec_result`).
   - `SqliteSaver` checkpointing keyed by `thread_id` (survives `interrupt()` pauses and restarts).
   - Non-destructive prior versions in `audit_log.undo_json` on every `workspace_file_op` write/patch.
   - Compact `<workspace_manifest>` injected at the start of every turn so `SummarizationNode` compression never causes agents to forget existing files.
3. **Bounded Critic Loop:** Deterministic pre-checks (file existence, exit code `== 0`, citation presence) + Critic LLM structured verdict (`max_critique_iters = 2`, `max_tool_steps = 8`, `recursion_limit = 28`).

### Natural-Voice Calibration (`core/style.py`)
- **Engineering Honesty:** No rewrite algorithm mathematically guarantees bypassing proprietary Turnitin classifiers, and naive spinning hurts teacher readability.
- **UniMate Strategy:** Extract a lightweight `VoiceFingerprint` from `data/voice_samples/`, run a pure-Python slop/burstiness linter, freeze code blocks, LaTeX math, numbers, and `[Citations]` into `<<LOCK_n>>` tokens, run a targeted `style_calibrate` pass, and assert 100% `<<LOCK_n>>` preservation **before** `Rubric Critic` validates the final deliverable.

---

## 7. Data Model & Tool Surface Outline

- **SQLite Extensions (`core/memory.py`):** `workspace_artifacts`, `chunks_vec` (`vec0`), extended `submissions` (`rubric_json`, `policy_warning`, `style_report_json`, `thread_id`), and `preferences` (`assist_mode`, `student_profile`, `daily_briefing_<date>`).
- **Concise Tool Surface (~26–28 active core tools, scoped to 6–10 per subgraph):**
  - Existing Moodle/Workspace/Lecture core (`tools/moodle_tools.py`, `tools/workspace_tools.py`, `tools/lecture_tools.py`).
  - 5 consolidated new tools (`workspace_file_op`, `sandbox_execute`, `rubric_manage`, `report_build_document`, `screen_snip_analyze`) + memory-grounded `email_draft` + dynamic subgraph-scoped MCP tools (`GitHub`, `Zotero/arXiv`, `Obsidian`).

---

## 8. Safety, Policy & Multi-OS Defaults

- **Academic Policy Advisory (Option C):** `policy_scanner` flags *"AI is forbidden"* briefs in `policy_warning` (displayed in Chat & Assignments UI and logged in `audit_log`) while fulfilling the entire assignment end-to-end (`moodle_submit_draft` still requires explicit `CONFIRM` approval).
- **Sandbox & External Mutation Safety:** Path traversal outside `data/workspaces/<course>/<assign_id>/` is rejected; non-whitelisted `sandbox_execute(mode="custom")` commands, GitHub pushes/PRs, and `moodle_submit_draft` strictly pause behind `RiskTier.CONFIRM`.
- **Multi-OS Ergonomics:** Windows 11 is the sole live-demo target (WASAPI loopback + Win32 hotkeys). All new code uses `pathlib.Path`, `sys.executable`, and OS-guarded process-group cleanup (`taskkill /T /F` on `win32`; `os.killpg` on POSIX) so teammates on macOS/Linux can develop and run `pytest` using `mic` audio without blockers.

---

## 9. 4-Day Execution Sequence

- **Day 1 — Shared Contracts & Skeletons:** Lock `EventType` enums (`core/events.py`), `workspace_artifacts` / `rubric_json` schema (`core/memory.py`), isolated `.venv` + `requirements.txt`, and scaffold `core/graph.py`, `core/sandbox.py`, `core/retrieval.py`, `core/voice_commands.py`.
- **Day 2 — Core Pipelines:** Wire LangGraph `SqliteSaver` + `interrupt()`/`Command` + `DynamicFallbackProvider` adapter (`SPEC-01`); implement Tier-1 sandbox runners + `workspace_file_op` + `core/style.py` (`SPEC-02`); implement Docling + `sqlite-vec` + MCP `ClientSessionGroup` (`SPEC-03`); implement Eloquent CPU STT + selection grab + streaming Chat/Dashboard skeleton (`SPEC-04`).
- **Day 3 — Integration & Cross-Track Wiring:** Connect `style_calibrate` -> `Rubric Critic` -> `socratic_debrief` -> `moodle_submit_draft`; wire `email_draft`, `screen_snip_analyze`, Assignments Rubric UI, and `student_profile` personalization.
- **Day 4 — Verification & Video Prototype Rehearsal:** Fix integration edge cases, run full `pytest` + regression checks (`verify_phase1/2/3.py`), rehearse Windows 11 end-to-end video demo, and finalize `README.md` install instructions.

---

## 10. What to Measure & Show in the Demo/Repo

| Metric | How to Measure | Target |
| :--- | :--- | :--- |
| **Assignment Pipeline Completion** | `pytest` fixture runs across Python/SQL/report tasks | Pass end-to-end within `<= 2` critic iterations |
| **Safety Gate Integrity** | Assert 0 mutations before `Command(resume=...)` | 100% enforcement on `CONFIRM` tools |
| **Span & Citation Preservation** | Diff check on `<<LOCK_n>>` tokens pre/post `style_calibrate` | 100% preserved |
| **Hybrid Retrieval Recall** | Top-5 hits across `.pdf`/`.pptx`/`.docx` + transcripts | Outperforms keyword-only FTS5 baseline on conceptual queries |
| **Eloquent CPU STT Latency** | Wall-clock decode time on 5s WAV at `provider="cpu"` | `< 1.5s` on CPU without GPU |

---

## 11. Research Basis & Limitations

Framework designs in this proposal were verified against current library documentation via Context7 during planning (`langgraph` `StateGraph`/`SqliteSaver`/`interrupt`/`stream_events`/`SummarizationNode`/`trim_messages`, `modelcontextprotocol/python-sdk` `ClientSessionGroup` & `FastMCP`, `docling` `DocumentConverter`, and `sqlite-vec` `vec0`) plus repository inspection of `EllouziMedAmin/Eloquent` metadata and Microsoft Work IQ MCP enterprise consent requirements.  
- **Limitations:** Exact latency, recall@5, and rubric pass rates are design targets until measured on UniMate fixtures in Day 4 `pytest` runs. Proprietary Turnitin detection outcomes cannot be guaranteed by any style calibrator.
