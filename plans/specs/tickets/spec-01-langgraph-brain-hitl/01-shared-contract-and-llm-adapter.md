# 01: Shared Event/Schema Expansion, Fallback ChatModel Adapter & LLM Failover Tests

**What to build:** Expand `EventBus` event types and SQLite thread-tracking columns non-destructively (so existing callers stay green), wrap `DynamicFallbackProvider` in a modular LangChain `BaseChatModel` adapter supporting `ToolRegistry` schemas and Gemini 3+ thought-signature replay, and add focused `pytest` unit tests covering tool-binding, multi-provider failover (`429`/`402`/`503`/`404`/`401` cooldowns), and honest `UnconfiguredProvider` errors.

**Blocked by:** None (can start immediately)

**Status:** resolved

**Constraints (`AGENTS.md`):**
- Place the LangChain adapter in its own dedicated module (do not bloat the existing provider module past 400–500 lines of explicit logic).
- Maintain acyclic imports (`events`/`config` -> `memory`/`tools` -> `llm` -> adapter).
- Write automated `pytest` tests cleanly separated from standalone `verify_*.py` verification scripts.

## Acceptance Criteria

- [x] `EventType` includes `TOKEN_DELTA`, `STEP_PROGRESS`, `RUBRIC_UPDATED`, `ARTIFACT_UPDATED`, and `POLICY_ADVISORY`.
- [x] SQLite `approvals` and `submissions` schemas track `thread_id` (plus `policy_warning` and `style_report_json` on `submissions`) via idempotent migrations without breaking existing databases.
- [x] The `BaseChatModel` adapter binds `ToolRegistry` tool schemas accurately and passes scripted tool-calling + Gemini thought-signature handling.
- [x] Cooldown and cross-provider failover (`429`, `402`, `503`, `404`, `401`) and `UnconfiguredProvider` (`LLMNotConfiguredError`) behave identically to `DynamicFallbackProvider` under `pytest`.
- [x] Existing baseline verification scripts remain green with zero regressions.

## Comments

- Implemented `FallbackChatModel` and `build_chat_model` in `core/llm_adapter.py` (with `JsonPlusSerializer`-safe Gemini `types.Content` thought-signature serialization via `model_dump(mode="json")` / `model_validate`, plus `ToolRegistry` / `ToolSpec` / name / OpenAI-dict / `@tool` binding).
- Expanded `EventType` in `core/events.py` and added idempotent `ALTER TABLE` migrations + optional `thread_id` / `policy_warning` params in `core/memory.py`.
- Added `pytest.ini`, `tests/test_llm_adapter.py` (6/6 passing, covering `ToolRegistry`/`ToolSpec`/empty/unknown `bind_tools`, list-block content, `ToolMessage` variants, opaque `_RAW_CACHE`, `ainvoke`/`stream`, `MemoryStore` non-destructive updates, Gemini thought-signature serialization, and `503`/`402`/`429`/`404`/`401` failover), and `tests/verify_llm_adapter_contracts.py` (CLI offline + live `.env` verification); verified `tests/verify_phase1.py` and `tests/verify_phase3_moodle.py` pass under `QT_QPA_PLATFORM=offscreen`.
- Locked compatible dependency versions in `requirements.txt` (`PySide6==6.10.3`, `google-genai==2.32.0`, `langchain-core==1.7.7`, `langgraph==1.2.25`, `langgraph-checkpoint-sqlite==3.1.3`, `pytest==9.2.0`, etc.).
