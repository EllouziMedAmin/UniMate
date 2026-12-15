# 02: LangGraph Supervisor, Tool-Scoped Subgraphs, SqliteSaver Checkpointing, Streaming & Memory Compaction

**What to build:** Initialize the modular LangGraph orchestration brain (`SupervisorState` re-exported from `core/graph.py` and compiled with `SqliteSaver`), wire `FallbackChatModel` (`core/llm_adapter.py`) to route prompts across tool-scoped `course`, `assignment`, and `lecture` subgraphs (each bound via `FallbackChatModel.bind_tools(...)` to only its 6–10 relevant tools), stream `STEP_PROGRESS` and `TOKEN_DELTA` events onto `EventBus`, enforce `recursion_limit=28` / `max_tool_steps=8`, and prevent context overflow via a local `summarization_node` helper + `langchain_core.messages.trim_messages` paired with per-turn `<workspace_manifest>` re-hydration from `MemoryStore`.

**Blocked by:** 01 (Shared Event/Schema Expansion, Fallback ChatModel Adapter & LLM Failover Tests) — resolved

**Status:** resolved

**Prototype State Contract (`SPEC-01`):**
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

**Constraints (`AGENTS.md`):**
- Split state definitions (`core/graph_state.py`), subgraph builders (`core/graph_nodes.py`), and compaction/manifest helpers into focused modules if combined explicit logic exceeds 400–500 LOC, with zero circular imports (re-export `SupervisorState` from `core/graph.py`).
- `langmem` is not installed in `requirements.txt`; implement the `summarization_node` locally using `FallbackChatModel` + `langchain_core.messages.trim_messages` + `RemoveMessage`.
- For token streaming inside subgraphs, either use `stream_events(..., version="v3")` on inner subgraphs or invoke `chat_model.stream(...)` explicitly (per `langgraph==1.2.25` `CompiledStateGraph.stream_events` behavior).

## Acceptance Criteria

- [x] Submitting a prompt with a `thread_id` checkpoints state into `data/unimate_checkpoints.db` via `SqliteSaver` and preserves state across turns on the same `thread_id`.
- [x] Supervisor routes turns to `course`, `assignment`, and `lecture` subgraphs, binding only each subgraph's scoped tool subset.
- [x] `graph.stream_events(..., version="v3")` emits ordered `STEP_PROGRESS` and `TOKEN_DELTA` events onto `EventBus`, and `GraphRecursionError` at `recursion_limit=28` returns `status="max_steps"` cleanly without crashing.
- [x] Over 15+ synthetic turns with large tool outputs, local `summarization_node` folds older history into `running_summary` while `trim_messages(..., strategy="last", start_on="human", end_on=("human", "tool"))` preserves intact tool-call/result pairs.
- [x] Every new turn re-hydrates a `<workspace_manifest>` from `MemoryStore` so artifact paths and rubric progress remain visible after summarization.
- [x] `pytest` unit/integration tests cover routing, checkpoint persistence, recursion guard, and compaction independently of manual verification scripts.

## Comments

- Implemented modular LangGraph orchestration brain across `core/graph_state.py` (`SupervisorState`, `_merge_dict`, `SUBGRAPH_TOOLS`, `build_workspace_manifest`), `core/graph_memory.py` (`summarization_node`, `trim_for_context` with `trim_messages(..., strategy="last", start_on="human", end_on=("human", "tool"))` + `RemoveMessage`), `core/graph_nodes.py` (`classify_route`, `prepare_turn`, `route_supervisor`, shared `build_scoped_subgraph` for `course` [10 tools], `assignment` [9 tools], and `lecture` [10 tools]), and `core/graph.py` (`build_supervisor_graph`, `create_sqlite_checkpointer`, `run_supervisor_turn`, `UniMateSupervisor`, re-exporting `SupervisorState`).
- Wired `SqliteSaver` (`data/unimate_checkpoints.db`) with `stream_events(..., version="v3", transformers=[UpdatesTransformer, CustomTransformer])` emitting ordered `STEP_PROGRESS` and `TOKEN_DELTA` events onto `EventBus`, plus clean `GraphRecursionError` (`recursion_limit=28`) and `max_tool_steps=8` budget guards preserving partial checkpoint/stream artifacts (`status="max_steps"`).
- Added automated `pytest` suite `tests/test_graph_supervisor.py` (6 tests, 12 total passing with `tests/test_llm_adapter.py`) and cleanly separated CLI/SLA scripts in `scripts/` (`scripts/run_supervisor_cli.py`, `scripts/verify_spec01_slas.py`).
- Verified offline SLAs, live Gemini + Moodle execution (`scripts/run_supervisor_cli.py --live`), and baseline `tests/verify_phase1.py`, `tests/verify_phase3_moodle.py`, and `tests/verify_llm_adapter_contracts.py`.
