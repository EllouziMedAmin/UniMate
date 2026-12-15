"""Bounded ReAct tool-calling AgentLoop with duplicate-call guards and approval awareness."""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from .config import UniMateConfig
from .events import EventBus, EventType
from .llm import LLMMessage, LLMProvider
from .memory import MemoryStore
from .notifications import build_turn_notification, format_notification_preview
from .policy import PolicyEngine
from .tools import ToolRegistry

log = logging.getLogger(__name__)


def build_system_prompt(config: UniMateConfig) -> str:
    now_str = datetime.now().strftime("%A, %Y-%m-%d %H:%M")
    tutor_rule = (
        "When explaining exercises or concepts, default to Socratic tutoring: ground explanations in retrieved "
        "professor slides/lecture citations and end with one concise check-for-understanding question instead of "
        "writing complete verbatim graded homework answers."
        if config.socratic_default
        else "Explain concepts clearly using retrieved slide/lecture citations."
    )
    return (
        f"You are UniMate, a concise desktop AI study agent for a university student.\n"
        f"Current local date/time: {now_str}.\n\n"
        f"Rules:\n"
        f"1. Use your available tools for Moodle courses, assignments, grades, announcements, files, PDF reading, "
        f"calendar slots, notes, lecture note-taking, and flashcards. Never fabricate data or pretend a missing "
        f"integration (like sending email) exists.\n"
        f"2. When a tool returns status='pending_approval', never claim it already ran; ask the user to confirm.\n"
        f"3. {tutor_rule}\n"
        f"4. Cite slide, page, or timestamp locators when pulling from course_search or document_read_pages.\n"
        f"5. Only call lecture_start when the user explicitly asks to start recording or take notes. "
        f"Analyze transcripts directly in whatever language they were spoken and choose the right tools based purely on what was said.\n"
        f"6. Reply in the same language the user used. Keep replies short and direct.\n"
    )


@dataclass
class AgentRunResult:
    run_id: str
    status: str  # "completed" | "awaiting_approval" | "max_steps" | "error" | "cancelled"
    reply: str
    steps: int
    duration_ms: int
    provider: str
    model: str
    pending_approvals: list[dict[str, Any]] = field(default_factory=list)
    undoable_audits: list[str] = field(default_factory=list)
    error: str = ""
    thread_id: str = "default"
    route: str = ""
    assist_mode: str = "do_then_teach"
    policy_warning: str = ""
    critique_iter: int = 0
    artifacts: dict[str, dict[str, Any]] = field(default_factory=dict)


class AgentLoop:
    """Executes bounded multi-step ReAct turns through ``PolicyEngine`` and ``EventBus``."""

    def __init__(
        self,
        *,
        config: UniMateConfig,
        provider: LLMProvider,
        registry: ToolRegistry,
        policy: PolicyEngine,
        memory: MemoryStore,
        bus: EventBus,
    ) -> None:
        self.config = config
        self.provider = provider
        self.registry = registry
        self.policy = policy
        self.memory = memory
        self.bus = bus

    def run(
        self,
        user_text: str,
        *,
        history_limit: int = 8,
        cancel_event: Optional[threading.Event] = None,
    ) -> AgentRunResult:
        prompt = (user_text or "").strip()
        run_id = f"run_{uuid.uuid4().hex[:8]}"
        t0 = time.perf_counter()

        if not prompt:
            return AgentRunResult(
                run_id=run_id,
                status="error",
                reply="Enter a question or task for UniMate.",
                steps=0,
                duration_ms=0,
                provider=self.provider.provider_id,
                model=self.provider.model_name,
                error="Empty prompt.",
            )

        # Capture prior chat turns before saving the current user prompt.
        prior_rows = self.memory.list_messages(limit=history_limit)
        self.memory.add_message(role="user", content=prompt, run_id=run_id)
        self.bus.publish(
            EventType.RUN_STARTED,
            run_id=run_id,
            prompt=prompt,
            provider=self.provider.provider_id,
            model=self.provider.model_name,
        )
        self.bus.publish(EventType.STATE_CHANGED, state="thinking", tool="", reason="Planning next step...")

        messages: list[LLMMessage] = []
        for row in prior_rows:
            if row["role"] in ("user", "assistant") and row["content"]:
                messages.append(LLMMessage(role=row["role"], content=row["content"]))
        messages.append(LLMMessage(role="user", content=prompt))

        system_prompt = build_system_prompt(self.config)
        seen_calls: set[str] = set()
        pending_approvals: list[dict[str, Any]] = []
        undoable_audits: list[str] = []
        tool_summaries: list[str] = []
        steps_used = 0
        final_reply = ""
        status = "completed"

        try:
            for step in range(1, self.config.max_steps + 1):
                if cancel_event is not None and cancel_event.is_set():
                    status = "cancelled"
                    final_reply = "Run cancelled."
                    break

                steps_used = step
                self.bus.publish(
                    EventType.STATE_CHANGED,
                    state="thinking",
                    tool="",
                    reason=f"Step {step}/{self.config.max_steps}: reasoning...",
                )
                resp = self.provider.generate(system_prompt, messages, self.registry, allow_tools=True)

                used_model = resp.model_used or self.provider.model_name
                if resp.thought:
                    self.bus.publish(EventType.PLAN_THOUGHT, run_id=run_id, step=step, text=resp.thought)

                if not resp.tool_calls:
                    final_reply = (resp.text or "").strip() or "Done."
                    break

                messages.append(
                    LLMMessage(
                        role="assistant",
                        content=resp.text,
                        tool_calls=resp.tool_calls,
                        raw=resp.raw_message,
                        raw_model=used_model,
                    )
                )

                for tc in resp.tool_calls:
                    sig = f"{tc.name}:{json.dumps(tc.args, sort_keys=True, ensure_ascii=False)}"
                    if sig in seen_calls:
                        dup_msg = f"Duplicate tool call '{tc.name}' skipped; reuse the earlier result."
                        self.bus.publish(
                            EventType.PLAN_THOUGHT,
                            run_id=run_id,
                            step=step,
                            text=dup_msg,
                        )
                        messages.append(
                            LLMMessage(
                                role="tool",
                                tool_call_id=tc.id,
                                tool_name=tc.name,
                                tool_payload={"ok": False, "error": dup_msg},
                            )
                        )
                        continue
                    seen_calls.add(sig)

                    outcome = self.policy.execute_or_queue(tc.name, tc.args, run_id=run_id, step=step)
                    tool_summaries.append(outcome.summary)
                    if outcome.approval is not None:
                        pending_approvals.append(outcome.approval)
                    if outcome.undoable and outcome.audit_id:
                        undoable_audits.append(outcome.audit_id)

                    messages.append(
                        LLMMessage(
                            role="tool",
                            tool_call_id=tc.id,
                            tool_name=tc.name,
                            tool_payload=outcome.llm_payload,
                        )
                    )
            else:
                # Reached max_steps while still calling tools -> ask once for a concise wrap-up with tools disabled.
                status = "max_steps"
                try:
                    wrap = self.provider.generate(system_prompt, messages, self.registry, allow_tools=False)
                    final_reply = (wrap.text or "").strip()
                except Exception:
                    final_reply = ""
                if not final_reply:
                    bullets = "\n".join(f"- {s}" for s in tool_summaries[-4:])
                    final_reply = f"Stopped at step budget ({self.config.max_steps} steps).\n{bullets}" if bullets else f"Stopped at step budget ({self.config.max_steps} steps)."

        except Exception as exc:
            log.exception("AgentLoop run %s failed", run_id)
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            err_text = f"Could not complete that request: {exc}"
            self.memory.add_message(role="assistant", content=err_text, run_id=run_id, meta={"error": True})
            self.bus.publish(EventType.RUN_ERROR, run_id=run_id, error=str(exc))
            self.bus.publish(EventType.STATE_CHANGED, state="error", tool="", reason="Error")
            err_body, _ = format_notification_preview(str(exc), max_chars=180, max_lines=3)
            self.bus.publish(
                EventType.BUBBLE_NOTICE,
                tag="",
                title="Couldn't complete that",
                body=err_body or "Something went wrong.",
                auto_hide_ms=4500,
                approval_id="",
                approve_label="",
            )
            self.bus.publish(EventType.RUN_FINISHED, run_id=run_id, status="error", steps=steps_used, duration_ms=elapsed_ms)
            return AgentRunResult(
                run_id=run_id,
                status="error",
                reply=err_text,
                steps=steps_used,
                duration_ms=elapsed_ms,
                provider=self.provider.provider_id,
                model=self.provider.model_name,
                error=str(exc),
            )

        if pending_approvals and status == "completed":
            status = "awaiting_approval"

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        self.memory.add_message(
            role="assistant",
            content=final_reply,
            run_id=run_id,
            meta={
                "status": status,
                "steps": steps_used,
                "provider": self.provider.provider_id,
                "model": self.provider.model_name,
                "pending_approvals": [a["id"] for a in pending_approvals],
            },
        )
        self.bus.publish(
            EventType.ASSISTANT_MESSAGE,
            run_id=run_id,
            text=final_reply,
            provider=self.provider.provider_id,
            model=self.provider.model_name,
            steps=steps_used,
            pending_approvals=[a["id"] for a in pending_approvals],
            undoable_audits=list(undoable_audits),
        )

        if pending_approvals:
            first = pending_approvals[0]
            self.bus.publish(EventType.STATE_CHANGED, state="needs_approval", tool=first["badge_key"], reason=first["title"])
            self.bus.publish(
                EventType.BUBBLE_NOTICE,
                tag="APPROVAL",
                title=first["title"],
                body=first["summary"],
                auto_hide_ms=0,
                approval_id=first["id"],
                approve_label=first["approve_label"],
            )
        elif status in ("completed", "max_steps"):
            note = build_turn_notification(final_reply)
            self.bus.publish(EventType.STATE_CHANGED, state="happy", tool="", reason="Done")
            self.bus.publish(
                EventType.BUBBLE_NOTICE,
                tag="",
                title=note["title"],
                body=note["body"],
                auto_hide_ms=7000 if note["truncated"] else 5000,
                approval_id="",
                approve_label="",
                open_chat=True,
                truncated=note["truncated"],
            )
        else:
            self.bus.publish(EventType.STATE_CHANGED, state="idle", tool="", reason="Cancelled")

        self.bus.publish(
            EventType.RUN_FINISHED,
            run_id=run_id,
            status=status,
            steps=steps_used,
            duration_ms=elapsed_ms,
        )
        return AgentRunResult(
            run_id=run_id,
            status=status,
            reply=final_reply,
            steps=steps_used,
            duration_ms=elapsed_ms,
            provider=self.provider.provider_id,
            model=self.provider.model_name,
            pending_approvals=pending_approvals,
            undoable_audits=undoable_audits,
        )
