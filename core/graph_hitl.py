"""LangGraph HITL approval gate (`interrupt()` / `Command(resume=...)`) helpers (SPEC-01)."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any, Optional

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from .graph_common import (
    GraphNodeContext,
    current_turn_messages,
    emit_step_progress,
    extract_artifact_update,
    extract_last_exec_fields,
    resolve_run_id,
    resolve_thread_id,
    safe_stream_write,
)
from .graph_state import RouteName, SupervisorState
from .policy import ExecutionOutcome
from .policy_guard import (
    build_confirm_interrupt_payload,
    normalize_resume_decision,
    resolve_confirm_gate,
)

_SUBGRAPH_MERGE_KEYS = (
    "route",
    "artifacts",
    "last_exec_result",
    "tool_steps",
    "active_course",
    "active_assign_id",
    "rubric_items",
    "running_summary",
    "policy_warning",
    "critique_iter",
    "blocking_fixes",
    "assist_mode",
    "override_reason",
    "pending_approval_id",
    "pending_approval_request",
    "undoable_audits",
    "workspace_manifest",
)


def merge_snapshot_values(snap: Any) -> dict[str, Any]:
    """Merge parent and active subgraph StateSnapshot values cleanly."""
    if snap is None or not isinstance(getattr(snap, "values", None), Mapping):
        return {}
    merged = dict(snap.values)
    for task in getattr(snap, "tasks", None) or ():
        sub_state = getattr(task, "state", None)
        if sub_state is None:
            continue
        sub_vals = merge_snapshot_values(sub_state)
        for key in _SUBGRAPH_MERGE_KEYS:
            if sub_vals.get(key):
                merged[key] = sub_vals[key]
        sub_msgs = sub_vals.get("messages")
        if isinstance(sub_msgs, list) and len(sub_msgs) >= len(merged.get("messages") or []):
            merged["messages"] = list(sub_msgs)
    return merged


def _collect_task_interrupts(snap: Any) -> list[Any]:
    found: list[Any] = []
    if snap is None:
        return found
    for task in getattr(snap, "tasks", None) or ():
        for intr in getattr(task, "interrupts", None) or ():
            found.append(intr)
        sub_state = getattr(task, "state", None)
        if sub_state is not None:
            found.extend(_collect_task_interrupts(sub_state))
    return found


def extract_pending_interrupt(
    graph: CompiledStateGraph,
    thread_id: str,
) -> Optional[dict[str, Any]]:
    """Return merged state + active interrupt payloads if `thread_id` is paused at `interrupt()`."""
    tid = (thread_id or "default").strip() or "default"
    try:
        snap = graph.get_state({"configurable": {"thread_id": tid}}, subgraphs=True)
    except Exception:
        return None
    interrupts = _collect_task_interrupts(snap)
    if not interrupts:
        return None
    values = merge_snapshot_values(snap)
    intr_values = [getattr(intr, "value", intr) for intr in interrupts]
    return {"interrupts": intr_values, "values": values}


def has_pending_interrupt(
    graph: CompiledStateGraph,
    thread_id: str,
    approval_id: str = "",
) -> bool:
    """Return True if `thread_id` has an active LangGraph interrupt (optionally matching `approval_id`)."""
    info = extract_pending_interrupt(graph, thread_id)
    if info is None:
        return False
    target = (approval_id or "").strip()
    if not target:
        return True
    vals = info.get("values") or {}
    if str(vals.get("pending_approval_id") or "").strip() == target:
        return True
    for item in info.get("interrupts") or ():
        if isinstance(item, Mapping) and str(item.get("approval_id") or "").strip() == target:
            return True
    return False


def pending_tool_calls_remaining(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    """Return any tool calls on the latest AIMessage in the current turn lacking a ToolMessage."""
    turn_msgs = current_turn_messages(messages)
    last_ai_idx = -1
    last_ai_calls: list[dict[str, Any]] = []
    for idx, msg in enumerate(turn_msgs):
        if isinstance(msg, AIMessage) or getattr(msg, "type", "") == "ai":
            tcs = list(getattr(msg, "tool_calls", None) or [])
            if tcs:
                last_ai_idx = idx
                last_ai_calls = tcs
    if last_ai_idx < 0:
        return []
    answered = {
        str(getattr(m, "tool_call_id", "") or "")
        for m in turn_msgs[last_ai_idx + 1 :]
        if isinstance(m, ToolMessage) or getattr(m, "type", "") == "tool"
    }
    return [dict(tc) for tc in last_ai_calls if str(tc.get("id") or "") not in answered]


def build_approval_gate_node(
    scope_name: RouteName,
    ctx: GraphNodeContext,
) -> Callable[[SupervisorState, RunnableConfig], dict[str, Any]]:
    """Create the subgraph `approval_gate` node that pauses via `interrupt()` and resumes cleanly."""

    def approval_gate(state: SupervisorState, config: RunnableConfig) -> dict[str, Any]:
        run_id = resolve_run_id(state, config)
        thread_id = resolve_thread_id(state, config)
        req = dict(state.get("pending_approval_request") or {})
        approval_id = str(state.get("pending_approval_id") or req.get("approval_id") or "").strip()
        if not approval_id:
            return {"pending_approval_id": "", "pending_approval_request": {}}

        step = int(req.get("step") or state.get("tool_steps") or 1)
        tc_id = str(req.get("tc_id") or "")
        tool_name = str(req.get("tool_name") or "")
        tool_args = dict(req.get("args") or {})

        interrupt_payload = req.get("interrupt_payload")
        if not isinstance(interrupt_payload, Mapping):
            row = ctx.memory.get_approval(approval_id) or {
                "id": approval_id,
                "run_id": run_id,
                "tool_name": tool_name,
                "title": f"Approve {tool_name}",
                "summary": "",
                "args": tool_args,
            }
            interrupt_payload = build_confirm_interrupt_payload(
                row,
                tc_id=tc_id,
                step=step,
                thread_id=thread_id,
                route=scope_name,
            )

        # Durable LangGraph suspension point: zero side effects occur prior to resume.
        raw_decision = interrupt(dict(interrupt_payload))

        decision = normalize_resume_decision(raw_decision, default_approval_id=approval_id)
        emit_step_progress(
            ctx.bus,
            run_id=run_id,
            node=f"{scope_name}.approval_gate",
            label=f"Resumed ({decision.action}): {tool_name or approval_id}",
            iter_num=step,
        )

        ok, summary, outcome = resolve_confirm_gate(ctx.policy, decision, approval_id=approval_id)
        safe_stream_write(
            {
                "kind": "approval_outcome",
                "approval_id": approval_id,
                "action": decision.action,
                "ok": ok,
                "summary": summary,
                "outcome": outcome,
            }
        )

        effective_args = dict(tool_args)
        if decision.edited_args:
            effective_args.update(dict(decision.edited_args))
        if outcome is not None and outcome.tool_name:
            tool_name = outcome.tool_name

        out_messages: list[ToolMessage] = []
        undoable = list(state.get("undoable_audits") or [])
        artifact_delta: dict[str, dict[str, Any]] = {}
        last_exec: dict[str, Any] = {}

        if decision.action == "approve":
            payload = outcome.llm_payload if outcome is not None else {"ok": ok, "summary": summary}
            if tc_id:
                out_messages.append(
                    ToolMessage(
                        content=json.dumps(payload, ensure_ascii=False),
                        tool_call_id=tc_id,
                        name=tool_name,
                    )
                )
            if outcome is not None:
                last_exec = extract_last_exec_fields(tool_name, outcome, run_id=run_id)
                if outcome.undoable and outcome.audit_id:
                    undoable.append(outcome.audit_id)
                artifact_delta.update(extract_artifact_update(tool_name, effective_args, outcome, run_id=run_id))
            else:
                last_exec = {"run_id": run_id, "tool": tool_name, "status": "error", "summary": summary, "ok": False}
        else:
            rej_payload = {
                "ok": False,
                "status": "rejected",
                "approval_id": approval_id,
                "reason": decision.reason,
                "summary": summary,
            }
            if tc_id:
                out_messages.append(
                    ToolMessage(
                        content=json.dumps(rej_payload, ensure_ascii=False),
                        tool_call_id=tc_id,
                        name=tool_name,
                    )
                )
            # Ensure any later tool calls in the same AIMessage stay paired cleanly on rejection.
            for rem in pending_tool_calls_remaining(list(state.get("messages") or [])):
                rem_id = str(rem.get("id") or "")
                rem_name = str(rem.get("name") or "")
                if rem_id and rem_id != tc_id:
                    out_messages.append(
                        ToolMessage(
                            content=json.dumps(
                                {
                                    "ok": False,
                                    "status": "skipped",
                                    "summary": f"Skipped '{rem_name}' because user rejected '{tool_name}'.",
                                },
                                ensure_ascii=False,
                            ),
                            tool_call_id=rem_id,
                            name=rem_name,
                        )
                    )
            last_exec = {
                "run_id": run_id,
                "tool": tool_name,
                "status": "rejected",
                "ok": True,
                "rejected": True,
                "reason": decision.reason,
                "summary": summary,
            }

        update: dict[str, Any] = {
            "messages": out_messages,
            "pending_approval_id": "",
            "pending_approval_request": {},
            "last_exec_result": last_exec,
            "undoable_audits": undoable,
        }
        if artifact_delta:
            update["artifacts"] = artifact_delta
        return update

    return approval_gate


def build_fallback_outcome(
    policy_summary: str,
    *,
    approval_row: Optional[Mapping[str, Any]],
    ok: bool,
) -> ExecutionOutcome:
    """Reconstruct an `ExecutionOutcome` from SQLite if stream custom payload was absent."""
    from .tools import RiskTier

    row = dict(approval_row or {})
    return ExecutionOutcome(
        status="executed" if ok else "error",
        tool_name=str(row.get("tool_name") or ""),
        risk_tier=RiskTier.CONFIRM,
        summary=policy_summary or str(row.get("resolution_summary") or ""),
        llm_payload={"ok": ok, "summary": policy_summary or str(row.get("resolution_summary") or "")},
    )


__all__ = [
    "build_approval_gate_node",
    "build_fallback_outcome",
    "extract_pending_interrupt",
    "has_pending_interrupt",
    "merge_snapshot_values",
    "pending_tool_calls_remaining",
]
