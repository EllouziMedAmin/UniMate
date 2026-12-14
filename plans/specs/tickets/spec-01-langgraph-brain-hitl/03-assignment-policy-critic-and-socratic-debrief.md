# 03: Assignment Subnodes — Policy Advisory (Option C), Bounded Rubric Critic Loop & Hybrid Socratic Debrief

**What to build:** Implement the modular assignment-intelligence subnodes inside the `assignment` subgraph: (1) an Option C `policy_scanner` node that inspects assignment briefs for AI-restriction clauses, emits `POLICY_ADVISORY`, records `policy_warning` + audit entry, and proceeds unconditionally with full execution; (2) a bounded `rubric_critic` loop (`max_critique_iters=2`) routing `blocking_fixes` back to the executor until `passed=True` or the cap is reached; and (3) the persisted `assist_mode` toggle (`do_then_teach` default, `socratic`, `direct`), soft per-turn intent override logged to `audit_log`, and the `socratic_debrief` terminal node delivering an artifact summary, cited conceptual walkthrough, and 1–2 Socratic check questions.

**Blocked by:** 02 (LangGraph Supervisor, Tool-Scoped Subgraphs, SqliteSaver Checkpointing, Streaming & Memory Compaction)

**Status:** ready-for-agent

**Constraints (`AGENTS.md`):**
- Keep `policy_scanner`, critic evaluation, and Socratic debrief cleanly modularized (staying under 400–500 LOC of explicit logic per module with acyclic imports).
- Add a lightweight `MemoryStore` helper (e.g., `upsert_submission_policy_warning`) so `policy_scanner` can persist `policy_warning` onto `submissions` before upload (`record_submission_upload` only runs at upload time).
- Use `pytest` tests with stubbed executor/tool states so this ticket verifies cleanly even before `SPEC-02` merges.

## Acceptance Criteria

- [ ] Briefs containing phrases like `"AI is explicitly forbidden"` trigger `EventType.POLICY_ADVISORY`, populate `policy_warning` in state/`submissions`, log to `audit_log`, and keep all assignment execution tools enabled (Option C).
- [ ] `rubric_critic` retries `executor` with targeted `blocking_fixes` when `passed=False` and `critique_iter < 2`, and terminates deterministically at `critique_iter == 2` if unresolved.
- [ ] `preferences["assist_mode"]` defaults to `"do_then_teach"`, supports `"socratic"` (withholding authoring/upload tools) and `"direct"` (skipping `socratic_debrief`).
- [ ] Explicit user phrasing (e.g., *"just quiz me, don't write code"* or *"only fix syntax, no explanation"*) overrides the turn's effective mode, logs `override_reason` in `audit_log`, and leaves the saved default preference unchanged.
- [ ] In `do_then_teach`, `socratic_debrief` runs after `rubric_critic` and outputs a verified artifact summary, `[Course · File · Page/Timestamp]` citations, and 1–2 Socratic check questions.
