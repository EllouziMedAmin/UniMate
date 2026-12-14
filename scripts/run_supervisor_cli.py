"""Direct CLI runner feeding prompts into UniMate's LangGraph Supervisor (core.graph).

Examples:
  .venv/bin/python scripts/run_supervisor_cli.py --prompt "List my DS201 deadlines" --thread-id demo-1
  .venv/bin/python scripts/run_supervisor_cli.py --prompts "Save note on SVD for DS201" "What did we just save?" --thread-id demo-2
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
from core.graph import SUBGRAPH_TOOLS, UniMateSupervisor, build_workspace_manifest  # noqa: E402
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
        last = messages[-1] if messages else LLMMessage(role="user", content="")
        if last.role == "tool":
            return LLMResponse(
                text=f"[{last.tool_name}] {last.content[:220]}",
                provider_used=self.provider_id,
                model_used=self.model_name,
            )
        low = (last.content or "").lower()
        if allow_tools and "save note" in low and registry.get("notes_save") is not None:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="cli_note_1",
                        name="notes_save",
                        args={
                            "course_code": "DS201",
                            "title": "CLI Note",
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
            text=f"Offline reply across {len(messages)} checkpointed messages.",
            provider_used=self.provider_id,
            model_used=self.model_name,
        )


def _build_supervisor(
    work_dir: Path,
    *,
    live: bool,
    checkpoint_db: str = "",
) -> tuple[MemoryStore, EventBus, ToolRegistry, UniMateSupervisor]:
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
        prov = _OfflineSupervisorStub()

    bus = EventBus()
    moodle = MoodleService(config=cfg, memory=mem)
    speech = ParakeetEngine(cfg.root_dir, models_dir=cfg.models_dir, threads=cfg.stt_threads)
    lec = LectureSessionManager(memory=mem, bus=bus, speech=speech, notes_dir=Path(cfg.data_dir) / "notes")
    reg = ToolRegistry()
    reg.register_many(build_moodle_tools(mem, moodle))
    reg.register_many(build_workspace_tools(mem))
    reg.register_many(build_lecture_tools(mem, lec, flashcards_dir=Path(cfg.data_dir) / "flashcards"))
    pol = PolicyEngine(mem, reg, bus)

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
    return mem, bus, reg, sup


def _run_and_print(
    sup: UniMateSupervisor,
    bus: EventBus,
    prompt: str,
    *,
    thread_id: str,
    assist_mode: str | None,
) -> None:
    steps: list[str] = []
    tokens: list[str] = []
    unsub_step = bus.subscribe(EventType.STEP_PROGRESS, lambda ev: steps.append(f"{ev.payload['node']}({ev.payload['iter']}): {ev.payload['label']}"))
    unsub_tok = bus.subscribe(EventType.TOKEN_DELTA, lambda ev: tokens.append(ev.payload["text"]))
    try:
        res = sup.run_turn(prompt, thread_id=thread_id, assist_mode=assist_mode)  # type: ignore[arg-type]
    finally:
        unsub_step()
        unsub_tok()

    scoped_count = len(SUBGRAPH_TOOLS.get(res.route, ()))  # type: ignore[arg-type]
    print(f"--- Turn (thread={res.thread_id}, run={res.run_id}) ---")
    print(f"route={res.route} (scoped_tools={scoped_count}) | status={res.status} | tool_steps={res.tool_steps} | {res.duration_ms}ms")
    print(f"provider={res.provider} | model={res.model}")
    print("STEP_PROGRESS:", " -> ".join(steps))
    print(f"TOKEN_DELTA chars={len(''.join(tokens))}")
    print(f"Reply: {res.reply}")
    if res.artifacts:
        print(f"Artifacts: {list(res.artifacts.keys())}")
    if res.running_summary:
        print(f"RunningSummary: {res.running_summary[:180]}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run prompts directly through UniMate's LangGraph Supervisor.")
    parser.add_argument("--live", action="store_true", help="Use real .env LLM provider and data/unimate.db.")
    parser.add_argument("--prompt", type=str, default="", help="Single prompt to run.")
    parser.add_argument("--prompts", nargs="*", default=[], help="Sequence of prompts on the same thread_id.")
    parser.add_argument("--thread-id", type=str, default="cli_thread", help="LangGraph SqliteSaver thread_id.")
    parser.add_argument("--assist-mode", choices=["do_then_teach", "socratic", "direct"], default=None)
    parser.add_argument("--checkpoint-db", type=str, default="", help="Optional path to SqliteSaver DB.")
    parser.add_argument("--interactive", action="store_true", help="Interactive multi-turn REPL.")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as td:
        mem, bus, reg, sup = _build_supervisor(Path(td), live=args.live, checkpoint_db=args.checkpoint_db)
        try:
            print(f"UniMate Supervisor ready (tools={len(reg.names())}, thread={args.thread_id})")
            if args.interactive:
                print("Commands: /manifest, /state, /quit")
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
                            state_artifacts=st.get("artifacts"),
                            state_rubric=st.get("rubric_items"),
                        ))
                        continue
                    if line == "/state":
                        st = sup.get_thread_state(args.thread_id)
                        print({k: v for k, v in st.items() if k != "messages"}, f"messages={len(st.get('messages', []))}")
                        continue
                    _run_and_print(sup, bus, line, thread_id=args.thread_id, assist_mode=args.assist_mode)
                return 0

            prompts = list(args.prompts or [])
            if args.prompt:
                prompts.insert(0, args.prompt)
            if not prompts:
                prompts = ["List my DS201 deadlines", "Save note on Eigenvalues for DS201"]

            for p in prompts:
                _run_and_print(sup, bus, p, thread_id=args.thread_id, assist_mode=args.assist_mode)
        finally:
            sup.close()
            mem.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
