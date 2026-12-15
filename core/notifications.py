"""Clean notification summary & Markdown sanitization helpers for UniMate bubbles."""

from __future__ import annotations

import os
import re
from typing import Any

_FENCED_BLOCK_RE = re.compile(r"```[^\n]*\n[\s\S]*?```|```[\s\S]*?```")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$")
_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_BULLET_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(.+?)\s*$")
_BLOCKQUOTE_RE = re.compile(r"^\s*(?:>\s*)+")

_CODE_PATH_RE = re.compile(r"`([^`\n]+)`")
_WIN_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z]:\\(?:[^\\\s`'\"<>]+\\)+[^\\\s`'\"<>]+)")
_POSIX_PATH_RE = re.compile(r"(?:(?<=^)|(?<=[\s(]))(/(?:[^/\s`'\"<>]+/){2,}[^/\s`'\"<>]+)")

# Inline tokenization order preserves math, inline code, bold, and italic spans cleanly.
_INLINE_TOKEN_RE = re.compile(
    r"(\$\$[\s\S]+?\$\$"
    r"|\\\[[\s\S]+?\\\]"
    r"|\\\(.+?\\\)"
    r"|(?<!\\)\$(?!\s)(?:\\.|[^$\n\\])+?(?<!\s)\$"
    r"|`[^`\n]+`"
    r"|\*\*[^*\n]+?\*\*"
    r"|__[^_\n]+?__"
    r"|\*[^*\n]+?\*)"
)
_CURRENCY_ONLY_RE = re.compile(r"^\d+(?:[.,]\d+)?(?:\s*(?:%|k|m|b|rm|usd|myr))?$", re.IGNORECASE)


def strip_markdown_for_plain(text: str) -> str:
    """Convert Markdown text into compact readable plain text (e.g. for lengths and tray toasts)."""
    s = (text or "").strip()
    if not s:
        return ""
    s = _FENCED_BLOCK_RE.sub(" ", s)
    s = _MD_LINK_RE.sub(r"\1", s)
    lines: list[str] = []
    for raw in s.splitlines():
        ln = raw.strip()
        if not ln or _TABLE_SEP_RE.match(ln):
            continue
        ln = _BLOCKQUOTE_RE.sub("", ln).strip()
        m_head = _HEADING_RE.match(ln)
        if m_head:
            ln = m_head.group(2).strip()
        ln = re.sub(r"^\s*[-*+]\s+", "• ", ln)
        ln = ln.replace("`", "")
        ln = re.sub(r"\*\*([^*]+)\*\*", r"\1", ln)
        ln = re.sub(r"__([^_]+)__", r"\1", ln)
        ln = re.sub(r"\*([^*]+)\*", r"\1", ln)
        if ln:
            lines.append(" ".join(ln.split()))
    return "\n".join(lines)


def _shorten_long_paths(text: str) -> tuple[str, bool]:
    """Shorten verbose local file paths to their basename while keeping short spans untouched."""
    changed = False

    def _code_sub(m: re.Match[str]) -> str:
        nonlocal changed
        inner = m.group(1).strip()
        if ("\\" in inner or inner.startswith("/")) and not inner.startswith(("http://", "https://")):
            sep_count = inner.count("\\") + inner.count("/")
            if len(inner) > 34 and sep_count >= 2:
                base = os.path.basename(inner.rstrip("\\/"))
                if base:
                    changed = True
                    return f"`{base}`"
        return m.group(0)

    out = _CODE_PATH_RE.sub(_code_sub, text)

    def _bare_sub(m: re.Match[str]) -> str:
        nonlocal changed
        raw = m.group(1)
        if len(raw) > 38:
            base = os.path.basename(raw.rstrip("\\/"))
            if base:
                changed = True
                return f"`{base}`"
        return raw

    out = _WIN_PATH_RE.sub(_bare_sub, out)
    out = _POSIX_PATH_RE.sub(_bare_sub, out)
    return out, changed


def _cut_word_boundary(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    cut = text[:limit].rstrip()
    if " " in cut:
        word_cut = cut.rsplit(" ", 1)[0].rstrip()
        if len(word_cut) >= max(4, limit // 2):
            cut = word_cut
    return cut.rstrip(".,;:!?- ")


def _token_visible_len(tok: str) -> int:
    if tok.startswith(("$$", r"\[", r"\(", "$")):
        inner = tok[2:-2] if tok.startswith(("$$", r"\[", r"\(")) else tok[1:-1]
        if tok.startswith("$") and not tok.startswith("$$") and _CURRENCY_ONLY_RE.match(inner.strip()):
            return len(tok)
        return max(3, min(24, len(inner.strip())))
    if tok.startswith("`") and tok.endswith("`"):
        return len(tok[1:-1])
    if (tok.startswith("**") and tok.endswith("**")) or (tok.startswith("__") and tok.endswith("__")):
        return len(tok[2:-2])
    if tok.startswith("*") and tok.endswith("*"):
        return len(tok[1:-1])
    return len(tok)


def _truncate_markdown_line(line: str, max_visible: int) -> tuple[str, bool]:
    """Truncate a single Markdown line at a word boundary without breaking formatting or math."""
    s = line.strip()
    if not s:
        return "", False
    if max_visible <= 0:
        return "", True

    prefix = ""
    content = s
    if content.startswith("- "):
        prefix = "- "
        content = content[2:].strip()

    parts: list[tuple[str, str]] = []
    pos = 0
    for m in _INLINE_TOKEN_RE.finditer(content):
        if m.start() > pos:
            parts.append(("plain", content[pos:m.start()]))
        tok = m.group(0)
        if tok.startswith("$") and not tok.startswith("$$") and _CURRENCY_ONLY_RE.match(tok[1:-1].strip()):
            parts.append(("plain", tok))
        else:
            parts.append(("span", tok))
        pos = m.end()
    if pos < len(content):
        parts.append(("plain", content[pos:]))

    out_chunks: list[str] = []
    used = len(prefix)
    truncated = False

    for kind, tok in parts:
        vis = len(tok) if kind == "plain" else _token_visible_len(tok)
        if used + vis <= max_visible:
            out_chunks.append(tok)
            used += vis
            continue

        rem = max_visible - used
        truncated = True

        if kind == "span":
            if (tok.startswith("**") and tok.endswith("**")) or (tok.startswith("__") and tok.endswith("__")):
                delim = tok[:2]
                inner = tok[2:-2]
                if rem >= 7:
                    cut = _cut_word_boundary(inner, rem - 3)
                    if cut:
                        out_chunks.append(f"{delim}{cut}{delim}...")
                        break
            elif tok.startswith("*") and tok.endswith("*"):
                inner = tok[1:-1]
                if rem >= 7:
                    cut = _cut_word_boundary(inner, rem - 3)
                    if cut:
                        out_chunks.append(f"*{cut}*...")
                        break
            elif not out_chunks:
                # First token in line is a protected math/code span: keep it intact cleanly.
                out_chunks.append(tok)
                used += vis
                continue

            # Do not split inside math or inline code; stop cleanly before this token.
            if out_chunks:
                prev = out_chunks[-1].rstrip()
                out_chunks[-1] = prev
                out_chunks.append("...")
            break

        # Plain text slice
        if rem <= 4 and out_chunks:
            out_chunks[-1] = out_chunks[-1].rstrip(".,;:!? ")
            out_chunks.append("...")
            break
        cut = _cut_word_boundary(tok, max(4, rem - 3))
        if cut:
            out_chunks.append(cut + "...")
        elif out_chunks:
            out_chunks[-1] = out_chunks[-1].rstrip()
            out_chunks.append("...")
        break

    rendered = (prefix + "".join(out_chunks)).strip()
    if truncated and not rendered.endswith("..."):
        rendered = rendered.rstrip() + "..."
    return rendered, truncated


def format_notification_preview(
    text: str,
    *,
    max_chars: int = 190,
    max_lines: int = 3,
) -> tuple[str, bool]:
    """Condense a Markdown reply into a crisp notification preview (preview_md, is_truncated)."""
    raw = (text or "").strip()
    if not raw:
        return "", False

    truncated = False

    def _strip_code_block(_m: re.Match[str]) -> str:
        nonlocal truncated
        truncated = True
        return ""

    cleaned = _FENCED_BLOCK_RE.sub(_strip_code_block, raw)
    cleaned = _MD_LINK_RE.sub(lambda m: m.group(1), cleaned)
    cleaned, path_shortened = _shorten_long_paths(cleaned)
    if path_shortened:
        truncated = True

    entries: list[tuple[str, bool]] = []
    for raw_line in cleaned.splitlines():
        ln = raw_line.strip()
        if not ln:
            continue
        if _TABLE_SEP_RE.match(ln):
            truncated = True
            continue
        if ln.startswith(">"):
            ln = _BLOCKQUOTE_RE.sub("", ln).strip()
            if not ln:
                continue
        if ln.startswith("|") and ln.endswith("|") and ln.count("|") >= 2:
            cells = [c.strip() for c in ln.strip("|").split("|") if c.strip()]
            if not cells:
                continue
            ln = " · ".join(cells)
            truncated = True
        m_head = _HEADING_RE.match(ln)
        if m_head:
            htxt = m_head.group(2).strip()
            if not (htxt.startswith("**") and htxt.endswith("**")):
                ln = f"**{htxt}**"
            else:
                ln = htxt
            entries.append((ln, False))
            continue
        m_bul = _BULLET_RE.match(ln)
        if m_bul:
            entries.append((f"- {m_bul.group(1).strip()}", True))
            continue
        entries.append((ln, False))

    if not entries:
        if truncated:
            return "Code snippet ready in Chat.", True
        return "", False

    selected: list[tuple[str, bool]] = []
    used_chars = 0

    for idx, (ln, is_bullet) in enumerate(entries):
        if len(selected) >= max_lines:
            truncated = True
            break
        remaining = max_chars - used_chars
        if remaining < 18 and selected:
            truncated = True
            break

        vis = len(strip_markdown_for_plain(ln))
        has_more_after = idx + 1 < len(entries)
        # Reserve space if we can fit another line cleanly, otherwise allow the full remaining budget.
        if vis <= remaining:
            selected.append((ln, is_bullet))
            used_chars += vis + 1
        else:
            cut_ln, did_cut = _truncate_markdown_line(ln, remaining)
            if cut_ln:
                selected.append((cut_ln, is_bullet))
            truncated = truncated or did_cut or has_more_after
            if has_more_after:
                truncated = True
            break

    if not selected:
        first_ln, first_bul = entries[0]
        cut_ln, _ = _truncate_markdown_line(first_ln, max_chars)
        selected.append((cut_ln or first_ln[:max_chars], first_bul))
        truncated = True

    # Ensure paragraph -> bullet transition uses a blank line so Python-Markdown builds a <ul>.
    out_parts: list[str] = []
    prev_was_bullet = False
    for i, (ln, is_bullet) in enumerate(selected):
        if i == 0:
            out_parts.append(ln)
        elif is_bullet and not prev_was_bullet:
            out_parts.append("\n\n" + ln)
        elif not is_bullet and prev_was_bullet:
            out_parts.append("\n\n" + ln)
        else:
            out_parts.append("\n" + ln)
        prev_was_bullet = is_bullet

    return "".join(out_parts), truncated


def build_turn_notification(
    reply: str,
    *,
    default_title: str = "UniMate",
    max_chars: int = 190,
    max_lines: int = 3,
) -> dict[str, Any]:
    """Build title, concise Markdown preview body, and truncation flag for a finished turn."""
    raw = (reply or "").strip()
    if not raw:
        return {"title": default_title, "body": "Done.", "truncated": False}

    lines = raw.splitlines()
    title = default_title
    body_source = raw
    for idx, ln in enumerate(lines):
        stripped = ln.strip()
        if not stripped:
            continue
        m_head = _HEADING_RE.match(stripped)
        if m_head:
            plain_heading = strip_markdown_for_plain(m_head.group(2))
            rest = "\n".join(lines[idx + 1 :]).strip()
            if plain_heading and len(plain_heading) <= 42 and rest:
                title = plain_heading
                body_source = rest
        break

    preview_md, is_truncated = format_notification_preview(
        body_source,
        max_chars=max_chars,
        max_lines=max_lines,
    )
    if not preview_md:
        preview_md = "Done."
    return {
        "title": title,
        "body": preview_md,
        "truncated": is_truncated,
    }
