# UniMate V1 Implementation Specs (`plans/`)

Specs are the source of truth (`PRD.md` -> `MVP.md` -> `plans/SPEC-*.md`). Implement strictly what each spec defines; if reality forces a deviation, update the spec first and align with the team before coding.

## Parallel Workstream Split (4 Engineers, Minimal Merge Conflicts)

| Track | Spec | Primary Ownership (Exclusive New Files) | Shared Touchpoints (Lock on Day 1 Morning) |
| :--- | :--- | :--- | :--- |
| **Track A** | [`SPEC-01-langgraph-brain-hitl.md`](./SPEC-01-langgraph-brain-hitl.md) | `core/graph.py`, `core/policy_guard.py`, `tests/test_graph_policy_hitl.py` | `core/events.py` (new `EventType`s), `core/runtime.py` (`AgentRuntime` orchestration) |
| **Track B** | [`SPEC-02-sandbox-workspace-tools.md`](./SPEC-02-sandbox-workspace-tools.md) | `core/sandbox.py`, `core/style.py`, `tools/assignment_tools.py`, `tests/test_sandbox_tools.py` | `core/memory.py` (`workspace_artifacts` + `submissions` rubric/style helpers), `tools/__init__.py` |
| **Track C** | [`SPEC-03-rag-mcp-email-snip.md`](./SPEC-03-rag-mcp-email-snip.md) | `core/retrieval.py`, `core/mcp_client.py`, `mcp_server.py`, `tools/capture_tools.py`, `data/mcp_servers.json`, `tests/test_retrieval_mcp.py` | `core/memory.py` (`chunks_vec` table), `tools/__init__.py` |
| **Track D** | [`SPEC-04-eloquent-stt-and-ui-hub.md`](./SPEC-04-eloquent-stt-and-ui-hub.md) | `core/voice_commands.py`, `tests/test_ui_dashboard.py`, `tests/test_voice_eloquent_cpu.py` | `core/speech.py`, `core/lecture.py`, `ui/companion_window.py` |

## Day-1 Morning Shared Contract (Freeze First in 1 Commit)
Before branching into Tracks A–D, agree on:
1. **`core/events.py` enums:** `TOKEN_DELTA`, `STEP_PROGRESS`, `RUBRIC_UPDATED`, `ARTIFACT_UPDATED`, `POLICY_ADVISORY`.
2. **`core/memory.py` schema additions:** `workspace_artifacts`, `chunks_vec`, and `submissions` columns (`policy_warning`, `style_report_json`, `thread_id`).
3. **`core/runtime.py` tool registration:** Keep `ToolSpec` / `RiskTier` / `ToolRegistry` in `core/tools.py` as the universal adapter so Track B & Track C tools register cleanly into Track A's LangGraph subgraphs.
