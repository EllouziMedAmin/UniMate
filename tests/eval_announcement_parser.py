"""LIVE accuracy evaluation of the announcement parser (uses the configured LLM, ~12 calls).

Run:  .venv\\Scripts\\python.exe tests\\eval_announcement_parser.py
Prints per-announcement results and: fully-correct announcements, event precision/recall,
and the number of WRONG events that would have been auto-added (the safety number).
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.announcement_parser import extract_events  # noqa: E402
from core.config import load_config  # noqa: E402
from core.llm import build_llm_provider  # noqa: E402

SAME_KIND = {"exam": {"exam", "other_event"}, "other_event": {"exam", "other_event"}}


def _norm(s: str) -> str:
    return "".join(ch for ch in (s or "").lower() if ch.isalnum())


def _match(exp: dict, ev) -> tuple[bool, bool]:
    """(same event?, all stated fields right?)"""
    if ev.kind not in SAME_KIND.get(exp["kind"], {exp["kind"]}) or ev.start_at[:10] != exp["date"]:
        return False, False
    ok = True
    if exp.get("start") and ev.start_at[11:16] != exp["start"]:
        ok = False
    if exp.get("location") and _norm(exp["location"]) not in _norm(ev.location):
        ok = False
    return True, ok


def main() -> None:
    data = json.loads((ROOT / "tests" / "fixtures" / "announcement_eval.json").read_text(encoding="utf-8"))["items"]
    llm = build_llm_provider(load_config(ROOT))
    tp = fp = fn = full = wrong_auto = 0
    t_total = 0.0
    for it in data:
        posted = datetime.strptime(it["posted_at"], "%Y-%m-%d %H:%M")
        t0 = time.time()
        try:
            evs = extract_events(llm, subject=it["subject"], message=it["message"], posted_at=posted,
                                 course_code=it["course"], now=posted + timedelta(minutes=5))
        except Exception as exc:
            print(f"{it['id']:>4}  ERROR {exc}")
            fn += len(it["expected"])
            continue
        t_total += time.time() - t0
        evs = [e for e in evs if e.status != "invalid"]
        used, item_ok = set(), True
        for exp in it["expected"]:
            hit = None
            for i, ev in enumerate(evs):
                same, right = _match(exp, ev)
                if same and i not in used:
                    hit = (i, right)
                    break
            if hit is None:
                fn += 1
                item_ok = False
                continue
            used.add(hit[0])
            if hit[1]:
                tp += 1
            else:
                fp += 1
                fn += 1
                item_ok = False
                if evs[hit[0]].status == "auto":
                    wrong_auto += 1
        for i, ev in enumerate(evs):
            if i not in used:
                fp += 1
                item_ok = False
                if ev.status == "auto" and ev.kind != "class_cancelled":
                    wrong_auto += 1
        full += item_ok
        got = "; ".join(f"{e.kind}@{e.start_at}{' '+e.location if e.location else ''}[{e.status}]" for e in evs) or "-"
        print(f"{it['id']:>4}  {'OK ' if item_ok else 'BAD'}  {got}")
    n = len(data)
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    print(f"\nAnnouncements fully correct: {full}/{n} ({full / n:.0%})")
    print(f"Event precision {prec:.0%}, recall {rec:.0%}  (tp={tp} fp={fp} fn={fn})")
    print(f"Wrong events that would be auto-added: {wrong_auto}")
    print(f"Average LLM time per announcement: {t_total / n:.1f}s")


if __name__ == "__main__":
    main()
