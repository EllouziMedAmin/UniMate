# 01: Shared Event/Schema Expansion, Fallback ChatModel Adapter & LLM Failover Tests

**What to build:** Expand `EventBus` event types and SQLite thread-tracking columns non-destructively (so existing callers stay green), wrap `DynamicFallbackProvider` in a modular LangChain `BaseChatModel` adapter supporting `ToolRegistry` schemas and Gemini 3+ thought-signature replay, and add focused `pytest` unit tests covering tool-binding, multi-provider failover (`429`/`402`/`503`/`404`/`401` cooldowns), and honest `UnconfiguredProvider` errors.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

**Constraints (`AGENTS.md`):**
- Place the LangChain adapter in its own dedicated module (do not bloat the existing provider module past 400–500 lines of explicit logic).
- Maintain acyclic imports (`events`/`config` -> `memory`/`tools` -> `llm` -> adapter).
- Write automated `pytest` tests cleanly separated from standalone `verify_*.py` verification scripts.

## Acceptance Criteria

- [ ] `EventType` includes `TOKEN_DELTA`, `STEP_PROGRESS`, `RUBRIC_UPDATED`, `ARTIFACT_UPDATED`, and `POLICY_ADVISORY`.
- [ ] SQLite `approvals` and `submissions` schemas track `thread_id` (plus `policy_warning` and `style_report_json` on `submissions`) via idempotent migrations without breaking existing databases.
- [ ] The `BaseChatModel` adapter binds `ToolRegistry` tool schemas accurately and passes scripted tool-calling + Gemini thought-signature handling.
- [ ] Cooldown and cross-provider failover (`429`, `402`, `503`, `404`, `401`) and `UnconfiguredProvider` (`LLMNotConfiguredError`) behave identically to `DynamicFallbackProvider` under `pytest`.
- [ ] Existing baseline verification scripts remain green with zero regressions.
