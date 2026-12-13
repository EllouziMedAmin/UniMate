"""Natural-voice calibration ("humanization") with deterministic span locking (SPEC-02).

Pipeline:
1. Extract optional `VoiceFingerprint` from `data/voice_samples/`.
2. Freeze fenced code blocks, LaTeX math, inline code, tables, citations, URLs, and numeric
   metrics into `<<LOCK_n>>` tokens.
3. Run deterministic AI-slop / burstiness linter (`burstiness_std`, `ai_cliche_hits`, `em_dash_count`).
4. Optionally run targeted LLM rewrite on flagged prose paragraphs and assert 100% `<<LOCK_n>>`
   preservation (auto-reverting to the original text if any locked token is altered or dropped).
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

log = logging.getLogger(__name__)

AI_CLICHE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (phrase, re.compile(rf"\b{re.escape(phrase)}\b", re.IGNORECASE))
    for phrase in (
        "delve",
        "delving",
        "tapestry",
        "pivotal role",
        "testament to",
        "in today's fast-paced",
        "it is important to note",
        "it is worth noting",
        "comprehensive overview",
        "underscore the importance",
        "underscores the importance",
        "realm of",
        "embark on",
        "navigating the complexities",
        "a myriad of",
        "foster a sense of",
        "in conclusion",
        "furthermore",
        "moreover",
        "utilize",
        "leverage",
        "multifaceted",
        "intricate",
        "seamless",
        "game-changer",
    )
)

_LOCK_TOKEN_RE = re.compile(r"<<LOCK_\d+>>")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_CONTRACTION_RE = re.compile(r"\b[A-Za-z]+'(?:t|re|ve|ll|d|m|s)\b", re.IGNORECASE)
_FIRST_PERSON_RE = re.compile(r"\b(?:I|my|me|we|our|us)\b")

# Ordered from largest/outermost structures to smallest inline tokens.
_PROTECTED_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Fenced code blocks (``` or ~~~)
    re.compile(r"(?ms)^[ \t]*(?:```|~~~)[^\n]*\n.*?^[ \t]*(?:```|~~~)[ \t]*$"),
    # Display LaTeX $$...$$ or \[...\]
    re.compile(r"(?s)\$\$.*?\$\$"),
    re.compile(r"(?s)\\\[.*?\\\]"),
    # Markdown tables (2+ contiguous lines starting with |)
    re.compile(r"(?m)(?:^[ \t]*\|[^\n]+\|[ \t]*(?:\n|$)){2,}"),
    # Inline code `...`
    re.compile(r"`[^`\n]+`"),
    # Inline LaTeX $...$ (avoid matching plain currency like $100 followed by space)
    re.compile(r"(?<!\\)\$(?!\s)([^$\n]+?)(?<!\s)\$"),
    re.compile(r"\\\([^\n]+?\\\)"),
    # Citations like [Course · File · Page 4], [Smith, 2024], [1], [12, 14]
    re.compile(r"\[[^\]]*(?:·|Page|Slide|\d{4}|\d+)[^\]]*\]"),
    # URLs
    re.compile(r"https?://[^\s)\]>]+"),
    # Explicit numeric metrics / decimals / percentages / ISO dates
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d+(?:\.\d+)?%|\b\d+\.\d+\b"),
)


@dataclass
class VoiceFingerprint:
    sample_count: int = 0
    avg_sentence_len: float = 16.0
    sentence_len_std: float = 6.5
    contraction_rate: float = 0.0
    first_person_rate: float = 0.0
    sample_excerpts: list[str] = field(default_factory=list)

    def to_prompt_guidance(self) -> str:
        if self.sample_count <= 0:
            return (
                "Write in clear, natural university-student academic prose: vary sentence length "
                "(mix short direct sentences with longer analytical ones), avoid generic AI clichés "
                "and excessive em-dashes, and keep claims concrete."
            )
        return (
            f"Match the student's writing voice from {self.sample_count} sample(s): "
            f"target average sentence length ~{self.avg_sentence_len:.1f} words "
            f"(std dev ~{self.sentence_len_std:.1f}), contraction rate ~{self.contraction_rate:.2%}, "
            f"first-person rate ~{self.first_person_rate:.2%}. Avoid AI-slop clichés and em-dash overuse."
        )


@dataclass
class StyleLintReport:
    burstiness_std: float
    avg_sentence_len: float
    sentence_count: int
    ai_cliche_hits: list[str] = field(default_factory=list)
    cliche_count: int = 0
    em_dash_count: int = 0
    flagged_paragraphs: list[int] = field(default_factory=list)
    needs_calibration: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CalibrationResult:
    text: str
    changed: bool
    reverted: bool
    warning: str
    locked_spans_total: int
    locked_spans_preserved: int
    before_report: StyleLintReport
    after_report: StyleLintReport

    def to_style_report_dict(self) -> dict[str, Any]:
        return {
            "changed": self.changed,
            "reverted": self.reverted,
            "warning": self.warning,
            "cliche_count": self.after_report.cliche_count,
            "ai_cliche_hits": list(self.after_report.ai_cliche_hits),
            "burstiness_std": self.after_report.burstiness_std,
            "em_dash_count": self.after_report.em_dash_count,
            "locked_spans_total": self.locked_spans_total,
            "locked_spans_preserved": self.locked_spans_preserved,
            "before": self.before_report.to_dict(),
            "after": self.after_report.to_dict(),
        }


# -- Protected span locking --------------------------------------------------

def lock_protected_spans(text: str) -> tuple[str, dict[str, str]]:
    """Replace code, LaTeX, tables, citations, URLs, and numeric metrics with ``<<LOCK_n>>``."""
    locks: dict[str, str] = {}
    counter = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal counter
        token = f"<<LOCK_{counter}>>"
        counter += 1
        locks[token] = match.group(0)
        return token

    working = text or ""
    for pat in _PROTECTED_PATTERNS:
        working = pat.sub(_replace, working)
    return working, locks


def restore_protected_spans(text: str, locks: dict[str, str]) -> tuple[str, bool, list[str]]:
    """Restore ``<<LOCK_n>>`` tokens and verify 100% integrity (exact count == 1 for each)."""
    issues: list[str] = []
    found_tokens = _LOCK_TOKEN_RE.findall(text or "")
    expected_set = set(locks.keys())

    # Check for invented/corrupted lock tokens
    for tok in found_tokens:
        if tok not in expected_set:
            issues.append(f"unexpected:{tok}")

    # Check every expected token appears exactly once
    for tok in locks:
        cnt = (text or "").count(tok)
        if cnt != 1:
            issues.append(f"count({tok})={cnt}")

    if issues:
        return text, False, issues

    # Restore in reverse order so nested locks (if any) unpack cleanly.
    restored = text
    for tok in reversed(list(locks.keys())):
        restored = restored.replace(tok, locks[tok], 1)
    return restored, True, []


# -- Sentence statistics & VoiceFingerprint ----------------------------------

def _extract_prose_sentences(locked_text: str) -> list[str]:
    sentences: list[str] = []
    for raw_para in re.split(r"\n\s*\n", locked_text or ""):
        para = raw_para.strip()
        if not para or para.startswith("#"):
            continue
        # Strip lock tokens when measuring prose sentence length
        clean = _LOCK_TOKEN_RE.sub(" TOKEN ", para)
        clean = re.sub(r"^\s*[-*+]\s+", "", clean, flags=re.MULTILINE)
        for sent in _SENTENCE_SPLIT_RE.split(clean):
            words = _WORD_RE.findall(sent)
            if len(words) >= 3:
                sentences.append(sent.strip())
    return sentences


def _mean_std(values: list[int | float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    if len(values) < 2:
        return round(mean, 2), 0.0
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return round(mean, 2), round(math.sqrt(var), 2)


def extract_voice_fingerprint(samples_source: Path | str | list[Path | str] | None) -> VoiceFingerprint:
    paths: list[Path] = []
    if samples_source is None:
        return VoiceFingerprint()
    if isinstance(samples_source, (str, Path)):
        p = Path(samples_source)
        if p.is_dir():
            paths = sorted(
                f for f in p.iterdir()
                if f.is_file() and f.suffix.lower() in {".md", ".txt"}
            )[:10]
        elif p.is_file():
            paths = [p]
    else:
        for item in samples_source:
            p = Path(item)
            if p.is_file():
                paths.append(p)

    if not paths:
        return VoiceFingerprint()

    all_lengths: list[int] = []
    total_words = 0
    contractions = 0
    first_person = 0
    excerpts: list[str] = []

    for p in paths:
        try:
            raw = p.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if not raw:
            continue
        locked, _ = lock_protected_spans(raw)
        sents = _extract_prose_sentences(locked)
        for s in sents:
            w = _WORD_RE.findall(s)
            all_lengths.append(len(w))
            total_words += len(w)
            contractions += len(_CONTRACTION_RE.findall(s))
            first_person += len(_FIRST_PERSON_RE.findall(s))
        excerpts.append(raw[:280])

    if not all_lengths:
        return VoiceFingerprint(sample_count=len(excerpts), sample_excerpts=excerpts)

    avg_len, std_len = _mean_std(all_lengths)
    return VoiceFingerprint(
        sample_count=len(excerpts),
        avg_sentence_len=avg_len,
        sentence_len_std=std_len,
        contraction_rate=round(contractions / max(1, total_words), 4),
        first_person_rate=round(first_person / max(1, total_words), 4),
        sample_excerpts=excerpts[:3],
    )


# -- Deterministic style linter ----------------------------------------------

def lint_markdown_style(text: str) -> StyleLintReport:
    locked, _ = lock_protected_spans(text or "")
    sentences = _extract_prose_sentences(locked)
    lengths = [len(_WORD_RE.findall(s)) for s in sentences]
    avg_len, std_len = _mean_std(lengths)

    cliche_hits: list[str] = []
    cliche_total = 0
    for phrase, pat in AI_CLICHE_PATTERNS:
        matches = pat.findall(locked)
        if matches:
            cliche_hits.append(phrase)
            cliche_total += len(matches)

    em_dash_count = locked.count("—") + locked.count(" -- ")

    flagged: list[int] = []
    paragraphs = re.split(r"\n\s*\n", locked)
    for idx, para in enumerate(paragraphs):
        p = para.strip()
        if not p or p.startswith("#"):
            continue
        has_cliche = any(pat.search(p) for _, pat in AI_CLICHE_PATTERNS)
        too_many_em = (p.count("—") + p.count(" -- ")) >= 2
        if has_cliche or too_many_em:
            flagged.append(idx)

    uniform_prose = len(lengths) >= 4 and std_len < 3.5
    needs_cal = bool(cliche_total > 0 or em_dash_count >= 3 or uniform_prose)

    return StyleLintReport(
        burstiness_std=std_len,
        avg_sentence_len=avg_len,
        sentence_count=len(lengths),
        ai_cliche_hits=cliche_hits,
        cliche_count=cliche_total,
        em_dash_count=em_dash_count,
        flagged_paragraphs=flagged,
        needs_calibration=needs_cal,
    )


# -- Targeted calibration with strict <<LOCK_n>> rollback --------------------

def calibrate_markdown(
    text: str,
    *,
    voice_fingerprint: Optional[VoiceFingerprint] = None,
    rewriter: Optional[Callable[[str, str], str]] = None,
    provider: Optional[Any] = None,
    force: bool = False,
) -> CalibrationResult:
    """Calibrate Markdown prose while guaranteeing 100% ``<<LOCK_n>>`` span preservation."""
    original = text or ""
    locked_text, locks = lock_protected_spans(original)
    total_locks = len(locks)
    before_report = lint_markdown_style(original)

    if not force and not before_report.needs_calibration:
        return CalibrationResult(
            text=original,
            changed=False,
            reverted=False,
            warning="",
            locked_spans_total=total_locks,
            locked_spans_preserved=total_locks,
            before_report=before_report,
            after_report=before_report,
        )

    if rewriter is None and provider is None:
        return CalibrationResult(
            text=original,
            changed=False,
            reverted=False,
            warning="No rewriter/LLM provider supplied; lint report returned without modifying text.",
            locked_spans_total=total_locks,
            locked_spans_preserved=total_locks,
            before_report=before_report,
            after_report=before_report,
        )

    fp = voice_fingerprint or VoiceFingerprint()
    sys_prompt = (
        "You are calibrating a university student's Markdown report to sound natural and human.\n"
        f"{fp.to_prompt_guidance()}\n"
        "CRITICAL RULES:\n"
        "1. Preserve EVERY `<<LOCK_n>>` token verbatim, in place, exactly once. Never edit, split, or drop any `<<LOCK_n>>` token.\n"
        "2. Do not invent new facts, citations, or numbers.\n"
        "3. Return ONLY the revised Markdown text with no surrounding explanation."
    )
    user_prompt = (
        f"Lint findings: clichés={before_report.ai_cliche_hits}, "
        f"burstiness_std={before_report.burstiness_std}, em_dashes={before_report.em_dash_count}.\n\n"
        f"Rewrite the prose naturally while keeping all `<<LOCK_n>>` tokens intact:\n\n{locked_text}"
    )

    try:
        if rewriter is not None:
            candidate_locked = rewriter(sys_prompt, user_prompt)
        else:
            from .llm import LLMMessage
            from .tools import ToolRegistry

            resp = provider.generate(
                sys_prompt,
                [LLMMessage(role="user", content=user_prompt)],
                ToolRegistry(),
                allow_tools=False,
            )
            candidate_locked = (resp.text or "").strip()
    except Exception as exc:
        log.warning("Voice calibration rewrite failed; keeping original text: %s", exc)
        return CalibrationResult(
            text=original,
            changed=False,
            reverted=True,
            warning=f"Rewrite failed ({exc}); reverted to original text.",
            locked_spans_total=total_locks,
            locked_spans_preserved=total_locks,
            before_report=before_report,
            after_report=before_report,
        )

    restored, ok, issues = restore_protected_spans(candidate_locked, locks)
    if not ok or not restored.strip():
        warn = f"Locked span integrity check failed ({', '.join(issues) or 'empty output'}); reverted to original text."
        log.warning(warn)
        return CalibrationResult(
            text=original,
            changed=False,
            reverted=True,
            warning=warn,
            locked_spans_total=total_locks,
            locked_spans_preserved=total_locks,
            before_report=before_report,
            after_report=before_report,
        )

    after_report = lint_markdown_style(restored)
    return CalibrationResult(
        text=restored,
        changed=(restored != original),
        reverted=False,
        warning="",
        locked_spans_total=total_locks,
        locked_spans_preserved=total_locks,
        before_report=before_report,
        after_report=after_report,
    )
