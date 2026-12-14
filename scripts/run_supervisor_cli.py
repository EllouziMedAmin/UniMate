"""Direct CLI runner feeding prompts into UniMate's LangGraph Supervisor (core.graph).

Examples:
  .venv/bin/python scripts/run_supervisor_cli.py --prompt "List my DS201 deadlines" --thread-id demo-1
  .venv/bin/python scripts/run_supervisor_cli.py --prompts "Save note on SVD for DS201" "What did we just save?" --thread-id demo-2
  .venv/bin/python scripts/run_supervisor_cli.py --confirm-calendar --hitl-action approve --prompt "Schedule a DS201 study block on my calendar" --thread-id hitl-1
  .venv/bin/python scripts/run_supervisor_cli.py --live --prompt "List my Moodle deadlines" --thread-id live-1
  .venv/bin/python scripts/run_supervisor_cli.py --live --interactive --thread-id live-repl
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import UniMateConfig, load_config  # noqa: E402
from core.events import EventBus, EventType  # noqa: E402
from core.graph import SUBGRAPH_TOOLS, GraphTurnResult, UniMateSupervisor, build_workspace_manifest  # noqa: E402
from core.lecture import LectureSessionManager  # noqa: E402
from core.llm import LLMMessage, LLMProvider, LLMResponse, ToolCall  # noqa: E402
from core.memory import MemoryStore  # noqa: E402
from core.moodle import MoodleService  # noqa: E402
from core.policy import PolicyEngine  # noqa: E402
from core.speech import ParakeetEngine  # noqa: E402
from core.tools import ToolRegistry  # noqa: E402
from tools import build_lecture_tools, build_moodle_tools, build_workspace_tools  # noqa: E402


class _OfflineSupervisorStub(LLMProvider):
    """Deterministic offline provider exercising real UniMate ToolRegistry & SqliteSaver."""

    provider_id = "offline-stub"
    model_name = "supervisor-smoke-v1"

    def generate(
        self,
        system_prompt: str,
        messages: list[LLMMessage],
        registry: ToolRegistry,
        *,
        allow_tools: bool = True,
    ) -> LLMResponse:
        if "socratic debrief coach" in system_prompt.lower():
            return LLMResponse(
                text="Reviewed verified outputs.",
                provider_used=self.provider_id,
                model_used=self.model_name,
            )
        last = messages[-1] if messages else LLMMessage(role="user", content="")
        if last.role == "tool":
            return LLMResponse(
                text=f"[{last.tool_name}] {last.content[:220]}",
                provider_used=self.provider_id,
                model_used=self.model_name,
            )
        low = (last.content or "").lower()
        if allow_tools and "study block" in low and registry.get("calendar_create_study_block") is not None:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="cli_cal_1",
                        name="calendar_create_study_block",
                        args={
                            "course_code": "DS201",
                            "title": "DS201 Study Session",
                            "start_at": "2026-12-21 10:00",
                            "end_at": "2026-12-21 11:30",
                        },
                    )
                ],
                provider_used=self.provider_id,
                model_used=self.model_name,
            )
        if allow_tools and ("save note" in low or "draft" in low) and registry.get("notes_save") is not None:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="cli_note_1",
                        name="notes_save",
                        args={
                            "course_code": "DS201",
                            "title": "CLI Draft Note",
                            "content_md": last.content,
                        },
                    )
                ],
                provider_used=self.provider_id,
                model_used=self.model_name,
            )
        if allow_tools and any(k in low for k in ("deadline", "due")) and registry.get("moodle_list_deadlines") is not None:
            return LLMResponse(
                tool_calls=[ToolCall(id="cli_dl_1", name="moodle_list_deadlines", args={})],
                provider_used=self.provider_id,
                model_used=self.model_name,
            )
        if allow_tools and registry.get("course_search") is not None:
            return LLMResponse(
                tool_calls=[ToolCall(id="cli_cs_1", name="course_search", args={"query": last.content[:40]})],
                provider_used=self.provider_id,
                model_used=self.model_name,
            )
        return LLMResponse(
            text=f"Offline reply across {len(messages)} checkpointed messages (tools={len(registry.names())}).",
            provider_used=self.provider_id,
            model_used=self.model_name,
        )


def _build_supervisor(
    work_dir: Path,
    *,
    live: bool,
    checkpoint_db: str = "",
    confirm_calendar: bool = False,
) -> tuple[MemoryStore, EventBus, ToolRegistry, PolicyEngine, UniMateSupervisor]:
    if live:
        cfg = load_config(ROOT)
        mem = MemoryStore(cfg.db_path)
        prov: LLMProvider | None = None
    else:
        data_dir = work_dir / "data"
        cfg = UniMateConfig(
            root_dir=ROOT,
            data_dir=data_dir,
            db_path=data_dir / "unimate.db",
            provider="unconfigured",
        )
        mem = MemoryStore(cfg.db_path)
        mem.upsert_moodle_course(moodle_id="201", code="DS201", name="Data Science 201")
        mem.upsert_deadline(
            course_code="DS201",
            title="Homework 2: Regression",
            due_at="2026-12-20 23:59",
            deadline_id="dl_ds201_hw2",
        )
        mem.save_note(
            course_code="DS201",
            title="SVD & Gradient Descent",
            content_md="Gradient descent minimizes loss; SVD decomposes A = U S V^T.",
        )
        mem.index_chunk(
            source_type="material",
            source_id="cli_svd_slides",
            course_code="DS201",
            title="Lecture03_SVD.pdf",
            locator="p.12",
            content="Singular Value Decomposition factors matrix A into U, Sigma, and V^T.",
        )
        prov = _OfflineSupervisorStub()

    bus = EventBus()
    moodle = MoodleService(config=cfg, memory=mem)
    speech = ParakeetEngine(cfg.root_dir, models_dir=cfg.models_dir, threads=cfg.stt_threads)
    lec = LectureSessionManager(memory=mem, bus=bus, speech=speech, notes_dir=Path(cfg.data_dir) / "notes")
    reg = ToolRegistry()
    reg.register_many(build_moodle_tools(mem, moodle))
    reg.register_many(build_workspace_tools(mem))
    reg.register_many(build_lecture_tools(mem, lec, flashcards_dir=Path(cfg.data_dir) / "flashcards"))
    pol = PolicyEngine(
        mem,
        reg,
        bus,
        tier_overrides={"calendar_create_study_block": "confirm"} if confirm_calendar else None,
    )

    ckpt_target = Path(checkpoint_db) if checkpoint_db else (Path(cfg.data_dir) / "unimate_checkpoints.db")
    sup = UniMateSupervisor(
        config=cfg,
        memory=mem,
        registry=reg,
        policy=pol,
        bus=bus,
        provider=prov,
        checkpoint_db_path=ckpt_target,
    )
    return mem, bus, reg, pol, sup


def _print_turn_summary(res: GraphTurnResult, mem: MemoryStore, steps: list[str], tokens: list[str], advisories: list[str], rubric_evts: list[dict[str, Any]]) -> None:
    scoped_count = len(SUBGRAPH_TOOLS.get(res.route, ()))  # type: ignore[arg-type]
    print(f"--- Turn (thread={res.thread_id}, run={res.run_id}) ---")
    print(
        f"route={res.route} (scoped_tools={scoped_count}) | assist_mode={res.assist_mode} "
        f"(saved_pref={mem.get_pref('assist_mode')}) | status={res.status} | tool_steps={res.tool_steps} | "
        f"critique_iter={res.critique_iter} | {res.duration_ms}ms"
    )
    print(f"provider={res.provider} | model={res.model}")
    if res.override_reason:
        print(f"OverrideReason: {res.override_reason}")
    if res.policy_warning or advisories:
        print(f"POLICY_ADVISORY: {res.policy_warning or advisories[0]}")
    if rubric_evts:
        print(f"RUBRIC_UPDATED: {len(rubric_evts)} event(s), last_passed={rubric_evts[-1].get('passed')}")
    if res.blocking_fixes:
        print(f"BlockingFixes: {res.blocking_fixes}")
    if res.pending_approval_id:
        print(f"PendingApproval: {res.pending_approval_id}")
    print("STEP_PROGRESS:", " -> ".join(steps))
    print(f"TOKEN_DELTA chars={len(''.join(tokens))}")
    print(f"Reply: {res.reply}")
    if res.artifacts:
        print(f"Artifacts: {list(res.artifacts.keys())}")
    if res.running_summary:
        print(f"RunningSummary: {res.running_summary[:180]}")


def _run_and_print(
    sup: UniMateSupervisor,
    mem: MemoryStore,
    bus: EventBus,
    prompt: str,
    *,
    thread_id: str,
    assist_mode: str | None,
    initial_state: dict[str, Any] | None = None,
    hitl_action: str = "",
) -> GraphTurnResult:
    steps: list[str] = []
    tokens: list[str] = []
    advisories: list[str] = []
    rubric_evts: list[dict[str, Any]] = []
    unsub_step = bus.subscribe(EventType.STEP_PROGRESS, lambda ev: steps.append(f"{ev.payload['node']}({ev.payload['iter']}): {ev.payload['label']}"))
    unsub_tok = bus.subscribe(EventType.TOKEN_DELTA, lambda ev: tokens.append(ev.payload["text"]))
    unsub_pol = bus.subscribe(EventType.POLICY_ADVISORY, lambda ev: advisories.append(str(ev.payload.get("warning") or "")))
    unsub_rub = bus.subscribe(EventType.RUBRIC_UPDATED, lambda ev: rubric_evts.append(dict(ev.payload)))
    try:
        res = sup.run_turn(prompt, thread_id=thread_id, assist_mode=assist_mode, initial_state=initial_state)  # type: ignore[arg-type]
        _print_turn_summary(res, mem, steps, tokens, advisories, rubric_evts)
        if res.status == "awaiting_approval" and res.pending_approval_id and hitl_action in {"approve", "reject"}:
            steps.clear()
            tokens.clear()
            res = sup.resume_approval(
                res.pending_approval_id,
                thread_id=thread_id,
                action=hitl_action,  # type: ignore[arg-type]
                reason="Rejected via CLI." if hitl_action == "reject" else "",
            )
            _print_turn_summary(res, mem, steps, tokens, advisories, rubric_evts)
        return res
    finally:
        unsub_step()
        unsub_tok()
        unsub_pol()
        unsub_rub()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run prompts directly through UniMate's LangGraph Supervisor.")
    parser.add_argument("--live", action="store_true", help="Use real .env LLM provider and data/unimate.db.")
    parser.add_argument("--prompt", type=str, default="", help="Single prompt to run.")
    parser.add_argument("--prompts", nargs="*", default=[], help="Sequence of prompts on the same thread_id.")
    parser.add_argument("--thread-id", type=str, default="cli_thread", help="LangGraph SqliteSaver thread_id.")
    parser.add_argument("--assist-mode", choices=["do_then_teach", "socratic", "direct"], default=None)
    parser.add_argument("--set-assist-mode", choices=["do_then_teach", "socratic", "direct"], default=None, help="Persist preferences['assist_mode'] before running.")
    parser.add_argument("--seed-rubric-fail", action="store_true", help="Seed a failing rubric item & exec result to exercise the bounded critic loop.")
    parser.add_argument("--confirm-calendar", action="store_true", help="Gate calendar_create_study_block behind RiskTier.CONFIRM HITL interrupt.")
    parser.add_argument("--hitl-action", choices=["", "approve", "reject"], default="", help="Auto-resume paused CONFIRM interrupts in non-interactive runs.")
    parser.add_argument("--checkpoint-db", type=str, default="", help="Optional path to SqliteSaver DB.")
    parser.add_argument("--interactive", action="store_true", help="Interactive multi-turn REPL.")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as td:
        mem, bus, reg, _pol, sup = _build_supervisor(
            Path(td),
            live=args.live,
            checkpoint_db=args.checkpoint_db,
            confirm_calendar=args.confirm_calendar,
        )
        try:
            if args.set_assist_mode:
                mem.set_assist_mode(args.set_assist_mode)
            seeded_state: dict[str, Any] | None = None
            if args.seed_rubric_fail:
                seeded_state = {
                    "rubric_items": [{"id": "r1", "label": "Unit tests", "status": "failed", "fix": "Fix failing test assertion"}],
                    "last_exec_result": {"tool": "sandbox_execute", "ok": False, "exit_code": 1, "stderr": "AssertionError"},
                }
            print(f"UniMate Supervisor ready (tools={len(reg.names())}, thread={args.thread_id}, saved_assist_mode={mem.get_assist_mode()})")
            if args.interactive:
                print("Commands: /manifest, /state, /pending, /approve [id], /reject [id], /quit")
                while True:
                    try:
                        line = input("\nYou> ").strip()
                    except (EOFError, KeyboardInterrupt):
                        break
                    if not line or line.lower() in {"exit", "quit", "/quit"}:
                        break
                    if line == "/manifest":
                        st = sup.get_thread_state(args.thread_id)
                        print(build_workspace_manifest(
                            mem,
                            thread_id=args.thread_id,
                            active_course=str(st.get("active_course") or ""),
                            active_assign_id=str(st.get("active_assign_id") or ""),
                            policy_warning=str(st.get("policy_warning") or ""),
                            state_artifacts=st.get("artifacts"),
                            state_rubric=st.get("rubric_items"),
                        ))
                        continue
                    if line == "/state":
                        st = sup.get_thread_state(args.thread_id)
                        print({k: v for k, v in st.items() if k != "messages"}, f"messages={len(st.get('messages', []))}")
                        continue
                    if line == "/pending":
                        print(mem.list_approvals(status="pending", limit=10))
                        continue
                    if line.startswith("/approve") or line.startswith("/reject"):
                        parts = line.split(maxsplit=1)
                        action = "approve" if parts[0] == "/approve" else "reject"
                        aid = parts[1].strip() if len(parts) > 1 else ""
                        if not aid:
                            pending = mem.list_approvals(status="pending", limit=1)
                            aid = pending[0]["id"] if pending else ""
                        if not aid:
                            print("No pending approval found.")
                            continue
                        res = sup.resume_approval(aid, thread_id=args.thread_id, action=action)  # type: ignore[arg-type]
                        print(f"[{action}] status={res.status} reply={res.reply}")
                        continue
                    _run_and_print(sup, mem, bus, line, thread_id=args.thread_id, assist_mode=args.assist_mode, initial_state=seeded_state)
                return 0

            prompts = list(args.prompts or [])
            if args.prompt:
                prompts.insert(0, args.prompt)
            if not prompts:
                prompts = ["List my DS201 deadlines", "Save note on Eigenvalues for DS201"]

            for p in prompts:
                _run_and_print(
                    sup,
                    mem,
                    bus,
                    p,
                    thread_id=args.thread_id,
                    assist_mode=args.assist_mode,
                    initial_state=seeded_state,
                    hitl_action=args.hitl_action,
                )
        finally:
            sup.close()
            mem.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
