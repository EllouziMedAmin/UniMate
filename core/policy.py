"""3-tier human-in-the-loop Safety Gate, approval queue, undo snapshots, and audit log."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .events import EventBus, EventType
from .memory import MemoryStore
from .tools import RiskTier, ToolRegistry, ToolResult, ToolSpec

log = logging.getLogger(__name__)


@dataclass
class ExecutionOutcome:
    status: str  # "executed" | "pending_approval" | "error" | "denied"
    tool_name: str
    risk_tier: RiskTier
    summary: str
    llm_payload: dict[str, Any] = field(default_factory=dict)
    audit_id: str = ""
    undoable: bool = False
    approval: Optional[dict[str, Any]] = None
    duration_ms: int = 0


class PolicyEngine:
    """Enforces READ / REVERSIBLE / CONFIRM safety policies around every tool call."""

    def __init__(
        self,
        memory: MemoryStore,
        registry: ToolRegistry,
        bus: EventBus,
        *,
        tier_overrides: Optional[dict[str, str]] = None,
    ) -> None:
        self.memory = memory
        self.registry = registry
        self.bus = bus
        self._lock = threading.RLock()
        self._overrides: dict[str, RiskTier] = {}
        self._can_resume_fn: Optional[Callable[[str, str], bool]] = None
        self._on_approve_fn: Optional[Callable[..., ExecutionOutcome]] = None
        self._on_reject_fn: Optional[Callable[..., tuple[bool, str]]] = None
        for name, tier in (tier_overrides or {}).items():
            self.set_tier_override(name, tier)

    def bind_resume_callbacks(
        self,
        *,
        can_resume: Optional[Callable[[str, str], bool]],
        on_approve: Optional[Callable[..., ExecutionOutcome]],
        on_reject: Optional[Callable[..., tuple[bool, str]]],
    ) -> None:
        """Register LangGraph checkpoint resume callbacks without introducing circular imports."""
        with self._lock:
            self._can_resume_fn = can_resume
            self._on_approve_fn = on_approve
            self._on_reject_fn = on_reject

    def set_tier_override(self, tool_name: str, tier: str | RiskTier | None) -> None:
        with self._lock:
            if tier is None:
                self._overrides.pop(tool_name, None)
            else:
                self._overrides[tool_name] = tier if isinstance(tier, RiskTier) else RiskTier(str(tier).lower())

    def effective_tier(self, spec: ToolSpec, args: Optional[dict[str, Any]] = None) -> RiskTier:
        with self._lock:
            if spec.name in self._overrides:
                return self._overrides[spec.name]
            resolver = spec.tier_resolver or spec.risk_tier_resolver
            if resolver is not None and args is not None:
                return resolver(args)
            return spec.risk_tier

    def execute_or_queue(
        self,
        tool_name: str,
        raw_args: Optional[dict[str, Any]],
        *,
        run_id: str,
        step: int,
        thread_id: str = "",
    ) -> ExecutionOutcome:
        spec = self.registry.get(tool_name)
        if spec is None:
            msg = f"Unknown tool '{tool_name}'."
            self.bus.publish(
                EventType.TOOL_FINISHED,
                run_id=run_id,
                step=step,
                tool=tool_name,
                badge="search",
                tier="read",
                ok=False,
                summary=msg,
                duration_ms=0,
                audit_id="",
                undoable=False,
            )
            return ExecutionOutcome(
                status="denied",
                tool_name=tool_name,
                risk_tier=RiskTier.READ,
                summary=msg,
                llm_payload={"ok": False, "error": msg},
            )

        clean_args, err = spec.validate_and_clean(raw_args)
        tier = self.effective_tier(spec, clean_args if not err else (raw_args if isinstance(raw_args, dict) else None))
        if err:
            aid = self.memory.add_audit(
                run_id=run_id,
                tool_name=spec.name,
                risk_tier=tier.value,
                status="validation_error",
                args=raw_args if isinstance(raw_args, dict) else {"raw": str(raw_args)},
                result={"ok": False, "error": err},
            )
            self.bus.publish(
                EventType.TOOL_FINISHED,
                run_id=run_id,
                step=step,
                tool=spec.name,
                badge=spec.badge_key,
                tier=tier.value,
                ok=False,
                summary=err,
                duration_ms=0,
                audit_id=aid,
                undoable=False,
            )
            return ExecutionOutcome(
                status="error",
                tool_name=spec.name,
                risk_tier=tier,
                summary=err,
                llm_payload={"ok": False, "error": err},
                audit_id=aid,
            )

        # Optional per-tool pre-check: refuse before running or showing an approval card.
        if spec.precheck is not None:
            try:
                deny_reason = spec.precheck(clean_args)
            except Exception as exc:
                deny_reason = f"Pre-check failed: {exc}"
            if deny_reason:
                aid = self.memory.add_audit(
                    run_id=run_id,
                    tool_name=spec.name,
                    risk_tier=tier.value,
                    status="denied",
                    args=clean_args,
                    result={"ok": False, "error": deny_reason},
                )
                self.bus.publish(
                    EventType.TOOL_FINISHED,
                    run_id=run_id,
                    step=step,
                    tool=spec.name,
                    badge=spec.badge_key,
                    tier=tier.value,
                    ok=False,
                    summary=deny_reason,
                    duration_ms=0,
                    audit_id=aid,
                    undoable=False,
                )
                return ExecutionOutcome(
                    status="denied",
                    tool_name=spec.name,
                    risk_tier=tier,
                    summary=deny_reason,
                    llm_payload={"ok": False, "error": deny_reason},
                    audit_id=aid,
                )

        args_summary = self.registry.format_args_summary(clean_args)
        self.bus.publish(
            EventType.STATE_CHANGED,
            state="working",
            tool=spec.badge_key,
            reason=f"Running {spec.name}",
        )
        self.bus.publish(
            EventType.TOOL_STARTED,
            run_id=run_id,
            step=step,
            tool=spec.name,
            badge=spec.badge_key,
            tier=tier.value,
            args_summary=args_summary,
        )

        # Tier 3 (CONFIRM): hold for explicit human-in-the-loop approval!
        if tier == RiskTier.CONFIRM:
            if spec.preview_builder is not None:
                title, summary, approve_label = spec.preview_builder(clean_args)
            else:
                title = f"Approve {spec.name}"
                summary = args_summary or spec.description
                approve_label = "Approve"

            approval = self.memory.create_approval(
                run_id=run_id,
                thread_id=thread_id,
                tool_name=spec.name,
                badge_key=spec.badge_key,
                risk_tier=tier.value,
                title=title,
                summary=summary,
                args=clean_args,
                approve_label=approve_label,
            )
            audit_id = self.memory.add_audit(
                run_id=run_id,
                approval_id=approval["id"],
                tool_name=spec.name,
                risk_tier=tier.value,
                status="pending_approval",
                args=clean_args,
                result={"approval_id": approval["id"], "title": title, "summary": summary},
            )
            self.bus.publish(
                EventType.STATE_CHANGED,
                state="needs_approval",
                tool=spec.badge_key,
                reason=title,
            )
            self.bus.publish(
                EventType.APPROVAL_REQUESTED,
                approval_id=approval["id"],
                run_id=run_id,
                thread_id=thread_id,
                tool=spec.name,
                badge=spec.badge_key,
                tier=tier.value,
                title=title,
                summary=summary,
                args=clean_args,
                approve_label=approve_label,
            )
            self.bus.publish(EventType.MEMORY_UPDATED, table="approvals")
            llm_payload = {
                "ok": True,
                "status": "pending_approval",
                "approval_id": approval["id"],
                "message": (
                    f"Action paused by safety gate awaiting user approval ({title}). "
                    "Do NOT claim it has already been sent or submitted; ask the user to click Approve or Reject."
                ),
            }
            return ExecutionOutcome(
                status="pending_approval",
                tool_name=spec.name,
                risk_tier=tier,
                summary=f"Queued for approval: {title}",
                llm_payload=llm_payload,
                audit_id=audit_id,
                approval=approval,
            )

        # Tier 1 (READ) and Tier 2 (REVERSIBLE): execute immediately and record audit (+ undo snapshot)
        return self._run_spec(spec, clean_args, tier=tier, run_id=run_id, step=step, approval_id="")

    def _run_spec(
        self,
        spec: ToolSpec,
        clean_args: dict[str, Any],
        *,
        tier: RiskTier,
        run_id: str,
        step: int,
        approval_id: str,
    ) -> ExecutionOutcome:
        t0 = time.perf_counter()
        try:
            result = spec.handler(clean_args)
        except Exception as exc:
            log.exception("Tool '%s' raised an exception", spec.name)
            result = ToolResult(ok=False, summary=f"{spec.name} failed: {exc}", error=str(exc))
        elapsed_ms = int((time.perf_counter() - t0) * 1000)

        undo_data = result.undo_data if (result.ok and spec.undo_handler is not None) else None
        audit_id = self.memory.add_audit(
            run_id=run_id,
            approval_id=approval_id,
            tool_name=spec.name,
            risk_tier=tier.value,
            status="executed" if result.ok else "error",
            args=clean_args,
            result=result.to_llm_payload(),
            undo_data=undo_data,
            duration_ms=elapsed_ms,
        )
        undoable = bool(undo_data and spec.undo_handler is not None)
        self.bus.publish(
            EventType.TOOL_FINISHED,
            run_id=run_id,
            step=step,
            tool=spec.name,
            badge=spec.badge_key,
            tier=tier.value,
            ok=result.ok,
            summary=result.summary,
            duration_ms=elapsed_ms,
            audit_id=audit_id,
            undoable=undoable,
        )
        if result.ok and tier in (RiskTier.REVERSIBLE, RiskTier.CONFIRM):
            self.bus.publish(EventType.MEMORY_UPDATED, table=spec.badge_key)

        return ExecutionOutcome(
            status="executed" if result.ok else "error",
            tool_name=spec.name,
            risk_tier=tier,
            summary=result.summary,
            llm_payload=result.to_llm_payload(),
            audit_id=audit_id,
            undoable=undoable,
            duration_ms=elapsed_ms,
        )

    def execute_approved(
        self,
        approval_id: str,
        *,
        edited_args: Optional[dict[str, Any]] = None,
    ) -> ExecutionOutcome:
        """Execute a pending approval (with optional edited args) and resolve SQLite/EventBus state."""
        with self._lock:
            row = self.memory.get_approval(approval_id)
            if row is None:
                return ExecutionOutcome(
                    status="error",
                    tool_name="",
                    risk_tier=RiskTier.CONFIRM,
                    summary=f"Approval '{approval_id}' not found.",
                )
            if row["status"] != "pending":
                return ExecutionOutcome(
                    status="denied",
                    tool_name=row["tool_name"],
                    risk_tier=RiskTier.CONFIRM,
                    summary=f"Approval already resolved ({row['status']}).",
                )
            spec = self.registry.get(row["tool_name"])
            if spec is None:
                self.memory.resolve_approval(approval_id, status="failed", resolution_summary="Tool no longer registered.")
                return ExecutionOutcome(
                    status="error",
                    tool_name=row["tool_name"],
                    risk_tier=RiskTier.CONFIRM,
                    summary=f"Tool '{row['tool_name']}' is not registered.",
                )
            merged_args = dict(row["args"])
            if edited_args:
                merged_args.update(dict(edited_args))
            clean_args, err = spec.validate_and_clean(merged_args)
            if err:
                self.memory.resolve_approval(approval_id, status="failed", resolution_summary=err)
                audit_id = self.memory.add_audit(
                    run_id=row["run_id"],
                    approval_id=approval_id,
                    tool_name=spec.name,
                    risk_tier=RiskTier.CONFIRM.value,
                    status="validation_error",
                    args=merged_args,
                    result={"ok": False, "error": err},
                )
                self.bus.publish(
                    EventType.APPROVAL_RESOLVED,
                    approval_id=approval_id,
                    decision="failed",
                    tool=spec.name,
                    badge=spec.badge_key,
                    ok=False,
                    summary=err,
                    audit_id=audit_id,
                )
                self.bus.publish(EventType.STATE_CHANGED, state="error", tool=spec.badge_key, reason=err)
                self.bus.publish(EventType.MEMORY_UPDATED, table="approvals")
                return ExecutionOutcome(
                    status="error",
                    tool_name=spec.name,
                    risk_tier=RiskTier.CONFIRM,
                    summary=err,
                    llm_payload={"ok": False, "error": err},
                    audit_id=audit_id,
                )
            if edited_args:
                self.memory.update_approval_args(approval_id, clean_args)
            # Mark in-progress immediately so concurrent clicks cannot double-execute.
            self.memory.resolve_approval(approval_id, status="executing", resolution_summary="Executing approved action...")

        self.bus.publish(
            EventType.STATE_CHANGED,
            state="working",
            tool=spec.badge_key,
            reason=f"Executing approved {spec.name}",
        )
        outcome = self._run_spec(
            spec,
            clean_args,
            tier=RiskTier.CONFIRM,
            run_id=row["run_id"],
            step=0,
            approval_id=approval_id,
        )
        ok = outcome.status == "executed"
        self.memory.resolve_approval(
            approval_id,
            status="approved" if ok else "failed",
            resolution_summary=outcome.summary,
        )
        self.bus.publish(
            EventType.APPROVAL_RESOLVED,
            approval_id=approval_id,
            decision="approved" if ok else "failed",
            tool=spec.name,
            badge=spec.badge_key,
            ok=ok,
            summary=outcome.summary,
            audit_id=outcome.audit_id,
        )
        self.bus.publish(
            EventType.STATE_CHANGED,
            state="happy" if ok else "error",
            tool=spec.badge_key,
            reason=outcome.summary,
        )
        self.bus.publish(EventType.MEMORY_UPDATED, table="approvals")
        return outcome

    def approve(self, approval_id: str, *, edited_args: Optional[dict[str, Any]] = None) -> ExecutionOutcome:
        row = self.memory.get_approval(approval_id)
        if row is not None and row["status"] == "pending":
            tid = str(row.get("thread_id") or "").strip()
            with self._lock:
                can_fn = self._can_resume_fn
                on_approve = self._on_approve_fn
            if tid and can_fn is not None and on_approve is not None and can_fn(tid, approval_id):
                return on_approve(approval_id, edited_args=edited_args)
        return self.execute_approved(approval_id, edited_args=edited_args)

    def reject_local(self, approval_id: str, reason: str = "Rejected by user.") -> tuple[bool, str]:
        with self._lock:
            row = self.memory.get_approval(approval_id)
            if row is None:
                return False, f"Approval '{approval_id}' not found."
            if row["status"] != "pending":
                return False, f"Approval already resolved ({row['status']})."
            self.memory.resolve_approval(approval_id, status="rejected", resolution_summary=reason)
            audit_id = self.memory.add_audit(
                run_id=row["run_id"],
                approval_id=approval_id,
                tool_name=row["tool_name"],
                risk_tier=row["risk_tier"],
                status="rejected",
                args=row["args"],
                result={"ok": False, "summary": reason},
            )

        msg = f"Rejected: {row['title']}"
        self.bus.publish(
            EventType.APPROVAL_RESOLVED,
            approval_id=approval_id,
            decision="rejected",
            tool=row["tool_name"],
            badge=row["badge_key"],
            ok=True,
            summary=msg,
            audit_id=audit_id,
        )
        pending_left = len(self.memory.list_approvals(status="pending"))
        self.bus.publish(
            EventType.STATE_CHANGED,
            state="needs_approval" if pending_left > 0 else "idle",
            tool="",
            reason=msg,
        )
        self.bus.publish(EventType.MEMORY_UPDATED, table="approvals")
        return True, msg

    def reject(self, approval_id: str, reason: str = "Rejected by user.") -> tuple[bool, str]:
        row = self.memory.get_approval(approval_id)
        if row is not None and row["status"] == "pending":
            tid = str(row.get("thread_id") or "").strip()
            with self._lock:
                can_fn = self._can_resume_fn
                on_reject = self._on_reject_fn
            if tid and can_fn is not None and on_reject is not None and can_fn(tid, approval_id):
                return on_reject(approval_id, reason=reason)
        return self.reject_local(approval_id, reason=reason)

    def undo(self, audit_id: str) -> tuple[bool, str]:
        with self._lock:
            entry = self.memory.get_audit(audit_id)
            if entry is None:
                return False, f"Audit entry '{audit_id}' not found."
            if entry["undone"]:
                return False, "Action was already undone."
            undo_data = entry.get("undo_data")
            if not undo_data:
                return False, f"'{entry['tool_name']}' is not undoable."
            spec = self.registry.get(entry["tool_name"])
            if spec is None or spec.undo_handler is None:
                return False, f"No undo handler registered for '{entry['tool_name']}'."
            try:
                summary = spec.undo_handler(undo_data)
            except Exception as exc:
                log.exception("Undo failed for audit %s", audit_id)
                return False, f"Undo failed: {exc}"
            self.memory.mark_audit_undone(audit_id)
            self.memory.add_audit(
                run_id=entry["run_id"],
                tool_name=spec.name,
                risk_tier=RiskTier.REVERSIBLE.value,
                status="undone",
                args=undo_data,
                result={"ok": True, "summary": summary},
            )

        self.bus.publish(
            EventType.ACTION_UNDONE,
            audit_id=audit_id,
            tool=spec.name,
            ok=True,
            summary=summary,
        )
        self.bus.publish(EventType.MEMORY_UPDATED, table=spec.badge_key)
        return True, summary
