# SPEC-01: LangGraph Brain, Checkpointed HITL, Policy Advisory & Socratic Debrief

**Track:** A (Engineer 1)  
**Context:** University students need UniMate to execute multi-step assignment plans, survive `CONFIRM` pauses without restarting, remember artifacts across turns, warn on AI policies without blocking, and teach via Socratic debrief after finishing work.  
**References:** `PRD.md` §2.1 & §2.3, `MVP.md` §4 & §6, `core/agent.py`, `core/llm.py`, `core/policy.py`, `core/runtime.py`.

---

## 1. Behavior (Given / When / Then)

### Happy Paths
- **HP-1 (Supervisor Routing & Subgraphs):** Given a user prompt and `thread_id`, when `AgentRuntime.submit_prompt` invokes `core/graph.py`, then the Supervisor injects `<workspace_manifest>` and routes to the matching subgraph (`course`, `assignment`, or `lecture`) scoped to only its 6–10 relevant tools, streaming `TOKEN_DELTA` and `STEP_PROGRESS` events via `EventBus`.
- **HP-2 (Hybrid Assist Mode `do_then_teach` Default):** Given `assist_mode="do_then_teach"`, when the Assignment subgraph finishes `sandbox_execute` + `style_calibrate` + `rubric_critic`, then `socratic_debrief` outputs: (a) verified artifact summary, (b) conceptual walkthrough citing `[Course · File · Page/Timestamp]`, and (c) 1–2 Socratic check questions.
- **HP-3 (Soft Intent Override):** Given `assist_mode="do_then_teach"`, when the prompt explicitly requests *"just quiz me, don't write code"* or *"only fix syntax, no explanation"*, then the Supervisor overrides that turn to `socratic` or `direct` and logs `override_reason` in `audit_log`.
- **HP-4 (Resumable `CONFIRM` HITL):** Given an execution reaching `moodle_submit_draft` or `sandbox_execute(mode="custom")` (`RiskTier.CONFIRM`), when `PolicyEngine` creates a SQLite `approvals` row, then the graph pauses via LangGraph `interrupt(...)`, emits `APPROVAL_REQUESTED`, and on `AgentRuntime.approve_async(approval_id)` resumes the exact checkpoint via `Command(resume={"action": "approve", ...})` to complete post-approval verification.
- **HP-5 (Bounded Critic Loop):** Given `rubric_critic` finds missing rubric items (`passed=False`), when `critique_iter < 2`, then the graph routes back to `executor` with exact `blocking_fixes`; when `passed=True` or `critique_iter >= 2`, it exits to `socratic_debrief`.
- **HP-6 (Academic Policy Advisory — Option C):** Given an assignment brief containing *"AI is explicitly forbidden"*, when `policy_scanner` inspects the brief, then it emits `POLICY_ADVISORY` (`policy_warning`), saves it on `submissions`, logs it in `audit_log`, and **proceeds with full assignment execution**.

### Edge Cases & Failure States
- **EC-1 (Rejection on `interrupt()`):** When user clicks Reject, `Command(resume={"action": "reject", "reason": ...})` runs; the graph skips the mutation and summarizes remaining workspace artifacts without crashing.
- **EC-2 (Recursion / Step Budget Hit):** If `recursion_limit=28` or `max_tool_steps=8` is reached, `GraphRecursionError` is caught cleanly; partial `workspace_artifacts` are preserved and summarized honestly.
- **EC-3 (Context Window Growth):** When message history exceeds `~6,000` tokens, a local `summarization_node` helper folds older turns into `running_summary` while `langchain_core.messages.trim_messages(..., strategy="last", start_on="human", end_on=("human", "tool"))` preserves intact tool-call pairs and `<workspace_manifest>` keeps file paths visible.
- **FS-1 (LLM Failover & Unconfigured Key):** Wrapped `DynamicFallbackProvider` (`core/llm.py`) via `FallbackChatModel` (`core/llm_adapter.py`) handles `429`/`402`/`503`/`404`/`401` cooldowns; if `UnconfiguredProvider`, emits `RUN_ERROR` honestly without fabricating tool calls.

---

## 2. API / Internal Contract

- **`SupervisorState` (`TypedDict` exported by `core/graph.py`, optionally defined in `core/graph_state.py` to stay under the 400–500 LOC cap):**
  ```python
  class SupervisorState(TypedDict):
      messages: Annotated[list[AnyMessage], add_messages]
      running_summary: str
      thread_id: str
      assist_mode: Literal["do_then_teach", "socratic", "direct"]
      active_course: str
      active_assign_id: str
      policy_warning: str
      rubric_items: list[dict[str, Any]]
      artifacts: Annotated[dict[str, dict[str, Any]], _merge_dict]
      last_exec_result: dict[str, Any]
      critique_iter: int
      blocking_fixes: list[str]
      pending_approval_id: str
  ```
- **`AgentRuntime` Methods (`core/runtime.py`):**
  - `submit_prompt(text: str, *, thread_id: str = "default", assist_mode: str | None = None) -> Future[AgentRunResult]`
  - `approve_async(approval_id: str, *, edited_args: dict | None = None) -> Future[ExecutionOutcome]` -> resumes `graph.stream_events(Command(resume=...), config={"configurable": {"thread_id": tid}}, version="v3")`
  - `reject_async(approval_id: str, reason: str = ...) -> Future[tuple[bool, str]]` -> resumes `Command(resume={"action": "reject", "reason": reason})`
- **`EventBus` Payloads (`core/events.py`):**
  - `TOKEN_DELTA(run_id, text)`
  - `STEP_PROGRESS(run_id, node, label, iter)`
  - `POLICY_ADVISORY(run_id, assign_id, warning)`
- **Errors:** `GraphRecursionError` -> `AgentRunResult(status="max_steps")`; `LLMNotConfiguredError` -> `AgentRunResult(status="error")`.

---

## 3. Data Changes

- New checkpoint SQLite DB `data/unimate_checkpoints.db` managed by `langgraph.checkpoint.sqlite.SqliteSaver`.
- `preferences` key `assist_mode` (`"do_then_teach"` default).
- `approvals` table (`core/memory.py`) stores `thread_id` (or `run_id` mapped to `thread_id`) so `approve_async` knows which LangGraph thread to resume.

---

## 4. UI States (Consumed by Track D)

- **Loading:** Emits `STEP_PROGRESS` (`Planning...`, `Checking Rubric...`, `Calibrating Voice...`, `Reviewing...`) + `TOKEN_DELTA` stream.
- **Empty:** New `thread_id` initializes clean `SupervisorState` with `assist_mode` loaded from `preferences`.
- **Error:** `RUN_ERROR` emitted with exact failure reason; `SqliteSaver` keeps last valid checkpoint intact.
- **Success:** `ASSISTANT_MESSAGE` (including `undoable_audits` and `TOOL_FINISHED` compatibility for inline Qt Undo) + `RUN_FINISHED(status="completed"|"awaiting_approval")` + `MascotState.HAPPY` or `NEEDS_APPROVAL`.

---

## 5. Non-Goals

- Does NOT build sandbox execution logic (`SPEC-02`), Docling/MCP/email (`SPEC-03`), or Qt widgets (`SPEC-04`).
- Does NOT downgrade/block execution on Option C policy warnings.

---

## 6. Acceptance Checklist

- [x] `DynamicFallbackProvider` wrapped in `FallbackChatModel` (`core/llm_adapter.py`) passes `tests/verify_phase1.py` and `tests/test_llm_adapter.py` cooldown/failover tests.
- [ ] `interrupt()` pauses before `moodle_submit_draft` (`0` Moodle uploads before approval) and `Command(resume=...)` completes execution after `approve_async`.
- [ ] `max_critique_iters=2` and `recursion_limit=28` prevent runaway loops in `tests/test_graph_policy_hitl.py`.
- [x] Local `summarization_node` + `trim_messages` keeps `<workspace_manifest>` artifacts visible after 15+ synthetic turns.
- [ ] `policy_scanner` flags `"AI is explicitly forbidden"` via `POLICY_ADVISORY` and still finishes full execution.
- [ ] `socratic_debrief` runs in `do_then_teach` mode and is skipped in `direct` mode.
