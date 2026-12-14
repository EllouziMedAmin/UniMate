"""Cycle-free HITL policy guard helpers bridging PolicyEngine and LangGraph interrupts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Optional

if TYPE_CHECKING:
    from .policy import ExecutionOutcome, PolicyEngine


@dataclass(frozen=True)
class ResumeDecision:
    """Normalized human decision returned from LangGraph `Command(resume=...)`."""

    action: Literal["approve", "reject"]
    edited_args: Optional[dict[str, Any]] = None
    reason: str = "Rejected by user."
    approval_id: str = ""


def normalize_resume_decision(raw: Any, *, default_approval_id: str = "") -> ResumeDecision:
    """Coerce bool, str, or mapping resume payloads into a canonical `ResumeDecision`."""
    if isinstance(raw, bool):
        return ResumeDecision(
            action="approve" if raw else "reject",
            reason="Rejected by user." if not raw else "",
            approval_id=default_approval_id,
        )
    if isinstance(raw, str):
        low = raw.strip().lower()
        is_approve = low in {"approve", "approved", "yes", "true", "ok", "confirm"}
        return ResumeDecision(
            action="approve" if is_approve else "reject",
            reason="" if is_approve else (raw.strip() or "Rejected by user."),
            approval_id=default_approval_id,
        )
    if isinstance(raw, Mapping):
        raw_action = str(raw.get("action") or "").strip().lower()
        if raw_action in {"approve", "approved", "yes", "confirm"} or raw.get("approved") is True:
            edited = raw.get("edited_args")
            clean_edited = dict(edited) if isinstance(edited, Mapping) else None
            return ResumeDecision(
                action="approve",
                edited_args=clean_edited,
                reason="",
                approval_id=str(raw.get("approval_id") or default_approval_id),
            )
        reason = str(raw.get("reason") or "Rejected by user.").strip() or "Rejected by user."
        return ResumeDecision(
            action="reject",
            edited_args=None,
            reason=reason,
            approval_id=str(raw.get("approval_id") or default_approval_id),
        )
    return ResumeDecision(
        action="reject",
        reason="Invalid approval resume payload.",
        approval_id=default_approval_id,
    )


def build_confirm_interrupt_payload(
    approval: Mapping[str, Any],
    *,
    tc_id: str,
    step: int,
    thread_id: str,
    route: str = "",
) -> dict[str, Any]:
    """Build the JSON-serializable payload passed to LangGraph `interrupt(...)`."""
    return {
        "kind": "confirm_tool",
        "approval_id": str(approval.get("id") or ""),
        "run_id": str(approval.get("run_id") or ""),
        "thread_id": thread_id,
        "route": route,
        "tc_id": tc_id,
        "step": int(step),
        "tool_name": str(approval.get("tool_name") or ""),
        "badge": str(approval.get("badge_key") or ""),
        "title": str(approval.get("title") or ""),
        "summary": str(approval.get("summary") or ""),
        "approve_label": str(approval.get("approve_label") or "Approve"),
        "args": dict(approval.get("args") or {}),
    }


def resolve_confirm_gate(
    policy: PolicyEngine,
    decision: ResumeDecision,
    *,
    approval_id: str,
) -> tuple[bool, str, Optional[ExecutionOutcome]]:
    """Execute or reject a paused `RiskTier.CONFIRM` approval inside `approval_gate`."""
    target_id = (decision.approval_id or approval_id).strip()
    if decision.action == "approve":
        outcome = policy.execute_approved(target_id, edited_args=decision.edited_args)
        ok = outcome.status == "executed"
        return ok, outcome.summary, outcome
    ok, msg = policy.reject_local(target_id, reason=decision.reason)
    return ok, msg, None


__all__ = [
    "ResumeDecision",
    "build_confirm_interrupt_payload",
    "normalize_resume_decision",
    "resolve_confirm_gate",
]
