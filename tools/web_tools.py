"""Live web search (DuckDuckGo) and SSRF-safe webpage reader tools."""

from __future__ import annotations

import ipaddress
import logging
import socket
import urllib.parse
from typing import Any, Callable, Optional

import requests
from bs4 import BeautifulSoup

from core.tools import RiskTier, ToolResult, ToolSpec

log = logging.getLogger(__name__)

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def _is_public_host(hostname: str) -> tuple[bool, str]:
    """Resolve hostname and ensure it does not point to loopback, private, or link-local IPs."""
    host = (hostname or "").strip().lower().rstrip(".")
    if not host:
        return False, "Missing hostname in URL."
    if host in {"localhost", "127.0.0.1", "::1", "0.0.0.0"} or host.endswith(".local"):
        return False, f"Blocked local/internal hostname '{hostname}'."
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError as exc:
        return False, f"Could not resolve hostname '{hostname}': {exc}"
    if not infos:
        return False, f"No DNS records resolved for '{hostname}'."
    for _fam, _type, _proto, _canon, sockaddr in infos:
        ip_raw = sockaddr[0].split("%", 1)[0]
        try:
            ip = ipaddress.ip_address(ip_raw)
        except ValueError:
            continue
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            return False, f"Blocked non-public target address ({ip})."
    return True, ""


def _validate_public_url(url: str) -> tuple[Optional[str], Optional[str]]:
    raw = (url or "").strip()
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme.lower() not in {"http", "https"}:
        return None, "URL must start with http:// or https://."
    if not parsed.hostname:
        return None, "URL is missing a hostname."
    ok, reason = _is_public_host(parsed.hostname)
    if not ok:
        return None, reason
    return raw, None


def _default_ddgs_search(query: str, max_results: int, timelimit: Optional[str]) -> list[dict[str, Any]]:
    ddgs_cls = None
    try:
        from ddgs import DDGS  # type: ignore[import-untyped]

        ddgs_cls = DDGS
    except ImportError:
        from duckduckgo_search import DDGS  # type: ignore[import-untyped]

        ddgs_cls = DDGS

    kwargs: dict[str, Any] = {"max_results": max_results}
    if timelimit:
        kwargs["timelimit"] = timelimit
    with ddgs_cls() as client:
        rows = list(client.text(query, **kwargs) or [])
    out: list[dict[str, Any]] = []
    for r in rows[:max_results]:
        out.append({
            "title": str(r.get("title") or "").strip(),
            "url": str(r.get("href") or r.get("link") or "").strip(),
            "snippet": str(r.get("body") or r.get("snippet") or "").strip(),
        })
    return out


def _extract_readable_html(html_text: str) -> tuple[str, str]:
    soup = BeautifulSoup(html_text, "html.parser")
    title = soup.title.string.strip() if soup.title and soup.title.string else ""
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "aside"]):
        tag.decompose()
    lines = [ln.strip() for ln in soup.get_text("\n").splitlines() if ln.strip()]
    return title, "\n".join(lines)


def build_web_tools(
    *,
    search_fn: Optional[Callable[[str, int, Optional[str]], list[dict[str, Any]]]] = None,
    allow_private_urls: bool = False,
) -> list[ToolSpec]:
    """Build live web search and SSRF-guarded webpage reader tools."""
    run_search = search_fn or _default_ddgs_search

    def _web_search(args: dict[str, Any]) -> ToolResult:
        query = str(args.get("query") or "").strip()
        if not query:
            return ToolResult(ok=False, summary="Provide a non-empty search query.", error="empty_query")
        max_results = max(1, min(10, int(args.get("max_results", 5))))
        timelimit = str(args.get("timelimit") or "").strip().lower() or None
        if timelimit and timelimit not in {"d", "w", "m", "y"}:
            timelimit = None
        try:
            results = run_search(query, max_results, timelimit)
        except Exception as exc:
            log.warning("web_search failed: %s", exc)
            return ToolResult(ok=False, summary=f"Web search failed: {exc}", error=str(exc))

        if not results:
            return ToolResult(
                ok=True,
                summary=f"No web results found for '{query}'.",
                data={"query": query, "results": []},
            )
        return ToolResult(
            ok=True,
            summary=f"Found {len(results)} web result(s) for '{query}'.",
            data={"query": query, "results": results},
        )

    def _web_fetch_page(args: dict[str, Any]) -> ToolResult:
        raw_url = str(args.get("url") or "").strip()
        max_chars = max(500, min(15_000, int(args.get("max_chars", 8000))))
        if allow_private_urls:
            parsed = urllib.parse.urlparse(raw_url)
            if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
                return ToolResult(ok=False, summary="URL must start with http:// or https://.", error="invalid_url")
            clean_url = raw_url
        else:
            clean_url, err = _validate_public_url(raw_url)
            if err or not clean_url:
                return ToolResult(ok=False, summary=err or "Invalid URL.", error="blocked_url")

        try:
            resp = requests.get(
                clean_url,
                timeout=12,
                headers={"User-Agent": _USER_AGENT, "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9"},
                allow_redirects=True,
            )
            resp.raise_for_status()
            if not allow_private_urls and resp.url:
                _, redir_err = _validate_public_url(resp.url)
                if redir_err:
                    return ToolResult(ok=False, summary=redir_err, error="blocked_redirect")
        except Exception as exc:
            return ToolResult(ok=False, summary=f"Failed to fetch webpage: {exc}", error=str(exc))

        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "html" in ctype or not ctype or "<html" in resp.text[:400].lower():
            title, text = _extract_readable_html(resp.text)
        elif "text/" in ctype or "json" in ctype:
            title, text = "", resp.text.strip()
        else:
            return ToolResult(
                ok=False,
                summary=f"Unsupported webpage content type '{ctype}'.",
                error="unsupported_content_type",
            )

        truncated = len(text) > max_chars
        clipped = text[:max_chars] + ("\n[...truncated...]" if truncated else "")
        return ToolResult(
            ok=True,
            summary=f"Fetched '{title or resp.url}' ({len(clipped)} chars).",
            data={
                "url": resp.url or clean_url,
                "title": title,
                "text": clipped,
                "char_count": len(text),
                "truncated": truncated,
            },
        )

    return [
        ToolSpec(
            name="web_search",
            description=(
                "Search the live web (internships, jobs, documentation, papers, public university info) "
                "and return titles, URLs, and snippets."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Web search query."},
                    "max_results": {"type": "integer", "description": "Number of results (1-10, default 5)."},
                    "timelimit": {
                        "type": "string",
                        "enum": ["d", "w", "m", "y"],
                        "description": "Optional recency filter: d=day, w=week, m=month, y=year.",
                    },
                },
                "required": ["query"],
            },
            risk_tier=RiskTier.READ,
            badge_key="search",
            handler=_web_search,
        ),
        ToolSpec(
            name="web_fetch_page",
            description=(
                "Fetch and extract clean readable text from a public http/https webpage (e.g. a job posting "
                "or documentation page returned by web_search)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Public http:// or https:// URL to fetch."},
                    "max_chars": {"type": "integer", "description": "Maximum text characters to return (500-15000, default 8000)."},
                },
                "required": ["url"],
            },
            risk_tier=RiskTier.READ,
            badge_key="search",
            handler=_web_fetch_page,
        ),
    ]
