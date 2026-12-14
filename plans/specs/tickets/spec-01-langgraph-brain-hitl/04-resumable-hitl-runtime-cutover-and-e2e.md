# 04: Resumable CONFIRM HITL (interrupt/Command), AgentRuntime Cutover & E2E Regression Suite

**What to build:** Wire `RiskTier.CONFIRM` tools (such as `moodle_submit_draft` or custom sandbox commands) to LangGraph `interrupt()` and `Command(resume=...)` across `PolicyEngine` and `AgentRuntime`: pausing durably with `0` external mutations before approval, emitting `APPROVAL_REQUESTED`, resuming the exact checkpointed `thread_id` on `approve_async(approval_id, edited_args=...)` or handling clean cancellation on `reject_async(approval_id, reason=...)`, cutting `AgentRuntime` over cleanly to the modular LangGraph brain, and adding the full end-to-end `pytest` suite (`tests/test_graph_policy_hitl.py`) cleanly separated from standalone `verify_*.py` scripts.

**Blocked by:** 02 (LangGraph Supervisor, Tool-Scoped Subgraphs, SqliteSaver Checkpointing, Streaming & Memory Compaction), 03 (Assignment Subnodes — Policy Advisory (Option C), Bounded Rubric Critic Loop & Hybrid Socratic Debrief)

**Status:** ready-for-agent

**Constraints (`AGENTS.md`):**
- Keep `AgentRuntime` and `PolicyEngine` modular and cycle-free (inject graph/resume callbacks cleanly without circular imports, e.g. via `core/policy_guard.py`).
- Preserve backwards-compatible signatures (`AgentRuntime.submit_prompt(text)`, `approve_async(approval_id)`, `reject_async(approval_id)`) and continue emitting `TOOL_FINISHED` (`undoable`, `audit_id`) + `ASSISTANT_MESSAGE` (`undoable_audits`) so existing Qt inline Undo and `tests/verify_phase1.py` stay green.
- Separate `pytest` tests (`tests/test_*.py`) cleanly from standalone verification scripts (`verify_*.py`).

## Acceptance Criteria

- [ ] Reaching a `RiskTier.CONFIRM` tool creates a persistent `pending` approval linked to `thread_id`, emits `APPROVAL_REQUESTED`, returns `status="awaiting_approval"`, and executes `0` side effects prior to approval.
- [ ] `AgentRuntime.approve_async(approval_id, edited_args=...)` resumes the paused `thread_id` via `Command(resume=...)`, executes the approved tool (with edited args if provided), and completes post-approval assistant wrap-up (`RUN_FINISHED`).
- [ ] `AgentRuntime.reject_async(approval_id, reason=...)` resumes via `Command(resume=...)`, skips the mutation, marks the approval `rejected`, and summarizes remaining workspace artifacts cleanly.
- [ ] `AgentRuntime.submit_prompt` runs through the modular LangGraph brain cleanly and shuts down without orphan threads or leaked SQLite connections.
- [ ] End-to-end `pytest` suite passes all `SPEC-01` happy paths (HP-1..6) and edge/failure states (EC-1..3, FS-1), and legacy baseline checks pass without regressions.
