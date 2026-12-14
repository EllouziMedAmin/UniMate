# SPEC-02: Tier-1 Multi-OS Sandbox, Assignment Workspace Tools & Voice Calibrator

**Track:** B (Engineer 2)  
**Context:** UniMate must actually execute student coursework across DSC (Python/R), IT (C++/SQL), SWE (Java), Engineering (Octave/Python), and written reports (PDF/DOCX), track artifacts durably, and calibrate prose against AI-slop tells without corrupting citations or math.  
**References:** `PRD.md` §2.1–2.2 & §4–5, `MVP.md` §5–7, `core/memory.py`, `core/tools.py`.

---

## 1. Behavior (Given / When / Then)

### Happy Paths
- **HP-1 (Jailed Workspace Ops):** Given `course_code` and `assign_id`, when `workspace_file_op(op="init"|"write"|"patch"|"read"|"list", ...)` runs, then paths are resolved strictly inside `data/workspaces/<course>/<assign_id>/`; writes/patches compute SHA-256 into `workspace_artifacts` (`core/memory.py`), store previous file bytes in `undo_data` for 1-click Undo, and emit `ARTIFACT_UPDATED`.
- **HP-2 (Tier-1 Sandbox Execution):** Given a valid workspace file, when `sandbox_execute(mode="python"|"ipynb"|"sql"|"r"|"cpp"|"java"|"octave"|"custom", ...)` runs, then `core/sandbox.py` executes in `cwd=assignment_dir` with sanitized env, `20s` (`60s` for notebooks/builds) timeout, and returns `{ok, exit_code, stdout, stderr, generated_files}` (output capped at `16 KB`).
- **HP-3 (Rubric Management):** Given extracted brief text, when `rubric_manage(op="set"|"update_status"|"get", ...)` runs, then structured `RubricItem`s persist in `submissions.rubric_json` and emit `RUBRIC_UPDATED`.
- **HP-4 (Report Builder):** Given Markdown + local plot PNGs + bibliography, when `report_build_document(format="pdf"|"docx", ...)` runs, then `.pdf` (`pymupdf`) or `.docx` (`python-docx`) is written to `deliverables/` and registered in `workspace_artifacts`.
- **HP-5 (Voice Calibration — `core/style.py`):** Given a Markdown draft and optional `data/voice_samples/`, when `calibrate_markdown(text, voice_fingerprint)` runs before `Rubric Critic`, then:
  1. Fenced code blocks, LaTeX (`$...$`, `$$...$$`), numbers/tables, URLs, and `[Course · Page]` citations are locked into `<<LOCK_n>>`.
  2. Deterministic linter computes `burstiness_std`, `ai_cliche_hits`, and `em_dash_count`.
  3. Targeted LLM calibration rewrites flagged prose paragraphs, restores `<<LOCK_n>>`, and verifies 100% span integrity.

### Edge Cases & Failure States
- **EC-1 (Path Traversal Attempt):** Any `rel_path` containing `..` or resolving outside `workspace_root` immediately returns `ToolResult(ok=False, error="Path escapes assignment workspace.")`.
- **EC-2 (Missing Compiler/Runtime):** When `shutil.which` finds no `Rscript`/`g++`/`javac`/`octave-cli`, `sandbox_execute` returns `ok=False, missing_runtime=True` with exact install/run instructions—never fakes success—and marks rubric verification `"needs_local_run"`.
- **EC-3 (Timeout / Infinite Loop):** On timeout, `taskkill /T /F` (Windows `CREATE_NEW_PROCESS_GROUP`) or `os.killpg` (POSIX `start_new_session=True`) kills the entire process tree and returns `timed_out=True` + partial `stdout`/`stderr`.
- **FS-1 (`<<LOCK_n>>` Mismatch After Rewrite):** If any locked token is altered or dropped by the LLM, `core/style.py` discards the rewrite, logs a warning, and keeps the original text so equations/citations are never corrupted.
- **FS-2 (Tier-2 Docker Deferred):** `DockerSandboxDriver` interface stub may exist in `core/sandbox.py`, disabled by default (`UNIMATE_SANDBOX_TIER=1`) and implemented only if sprint time remains.

---

## 2. API / Tool Contracts (`tools/assignment_tools.py`)

| Tool Name | RiskTier | Required / Key Inputs | Output `data` Shape |
| :--- | :--- | :--- | :--- |
| `workspace_file_op` | `READ` (`list`/`read`) / `REVERSIBLE` (`init`/`write`/`patch`) | `assign_id, course_code, op, rel_path?, content?, target?, replacement?, start_line?, end_line?` | `{workspace_dir, files?, content?, sha256?, artifact_id?}` |
| `sandbox_execute` | `REVERSIBLE` (whitelisted jailed modes) / `CONFIRM` (`mode="custom"`) | `assign_id, course_code, mode ("detect"|"python"|"ipynb"|"sql"|"r"|"cpp"|"java"|"octave"|"custom"), entry_file?, command?, args?` | `{exit_code, stdout, stderr, timed_out, duration_ms, runtimes?, missing_runtime?, generated_files}` |
| `rubric_manage` | `READ` (`get`) / `REVERSIBLE` (`set`/`update_status`) | `assign_id, course_code, op, items?` | `{assign_id, rubric: list[RubricItem], policy_warning?}` |
| `report_build_document` | `REVERSIBLE` | `assign_id, course_code, source_md_path, output_format ("pdf"|"docx"), output_name` | `{output_path, size_kb, format}` |

- **Error Shape:** `ToolResult(ok=False, summary=..., error=...)` with zero unhandled exceptions.

---

## 3. Data Changes (`core/memory.py`)

```sql
CREATE TABLE IF NOT EXISTS workspace_artifacts (
    id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL DEFAULT '',
    assign_id TEXT NOT NULL,
    course_code TEXT NOT NULL,
    rel_path TEXT NOT NULL,
    abs_path TEXT NOT NULL,
    sha256 TEXT NOT NULL DEFAULT '',
    produced_by TEXT NOT NULL DEFAULT 'agent',
    status TEXT NOT NULL DEFAULT 'draft',
    updated_at TEXT NOT NULL
);
```
- Migrate `submissions` with `policy_warning TEXT NOT NULL DEFAULT ''`, `style_report_json TEXT NOT NULL DEFAULT '{}'`, `thread_id TEXT NOT NULL DEFAULT ''`.
- Add `MemoryStore.upsert_artifact()`, `list_artifacts(assign_id, thread_id)`, `upsert_rubric(assign_id, course_code, items)`, `update_submission_meta(...)`.

---

## 4. UI States (Emitted via `EventBus` for Track D)

- `ARTIFACT_UPDATED(assign_id, rel_path, sha256, status)` updates the workspace file list in Assignments tab.
- `RUBRIC_UPDATED(assign_id, rubric)` updates checklist badges (`pending` / `passed` / `failed` / `needs_local_run`).
- `StyleReport` (`cliche_count`, `burstiness_std`, `locked_spans_preserved`) surfaces on the Assignments deliverable card.

---

## 5. Non-Goals

- Tier-2 Docker container execution (stretch only after Day 4 MVP is green).
- Cloud microVMs (E2B/Modal), proprietary MATLAB/CAD licenses, or paid humanizer REST APIs.

---

## 6. Acceptance Checklist

- [ ] `workspace_file_op` blocks `../` path escape and restores previous file contents on `PolicyEngine.undo()`.
- [ ] `sandbox_execute` runs Python, `.ipynb`, and SQLite scripts cleanly in `tests/test_sandbox_tools.py` and kills an infinite-loop process within timeout.
- [ ] Missing runtime (e.g., `octave-cli` absent) returns `missing_runtime=True` without faking execution.
- [ ] `report_build_document` generates valid non-empty `.pdf` and `.docx` files with embedded image plots.
- [ ] `core/style.py` detects AI clichés, computes sentence-length std dev, and guarantees 100% `<<LOCK_n>>` preservation (auto-reverting on tampered rewrite).
