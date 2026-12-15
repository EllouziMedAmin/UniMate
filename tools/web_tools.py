"""Live multi-tier web search (Bright Data SERP / Gemini Grounding / DuckDuckGo) & SSRF-safe page reader."""

from __future__ import annotations

import logging
import ipaddress
import socket
import urllib.parse
from typing import Any, Callable, Optional

import requests
from bs4 import BeautifulSoup

from core.tools import RiskTier, ToolResult, ToolSpec
from core.web_search import WebSearchResponse, WebSearchRouter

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
    config: Any = None,
    search_router: Optional[WebSearchRouter] = None,
    allow_private_urls: bool = False,
) -> list[ToolSpec]:
    """Build live web search and SSRF-guarded webpage reader tools."""
    router = search_router if search_router is not None else WebSearchRouter.from_config(config)

    def _run_search(query: str, max_results: int, timelimit: Optional[str], country: Optional[str]) -> WebSearchResponse:
        if search_fn is not None:
            rows = list(search_fn(query, max_results, timelimit) or [])
            return WebSearchResponse(query=query, results=rows, backend="custom", queries_used=[query])
        return router.search(query, max_results=max_results, timelimit=timelimit, country=country)

    def _web_search(args: dict[str, Any]) -> ToolResult:
        query = str(args.get("query") or "").strip()
        if not query:
            return ToolResult(ok=False, summary="Provide a non-empty search query.", error="empty_query")
        max_results = max(1, min(20, int(args.get("max_results", 10))))
        timelimit = str(args.get("timelimit") or "").strip().lower() or None
        if timelimit and timelimit not in {"d", "w", "m", "y"}:
            timelimit = None
        country = str(args.get("country") or "").strip().lower() or None
        if country and (len(country) != 2 or not country.isalpha()):
            country = None

        try:
            res = _run_search(query, max_results, timelimit, country)
        except Exception as exc:
            log.warning("web_search failed: %s", exc)
            return ToolResult(ok=False, summary=f"Web search failed: {exc}", error=str(exc))

        data: dict[str, Any] = {
            "query": query,
            "results": res.results,
            "queries_used": res.queries_used or [query],
        }
        if res.summary:
            data["grounded_summary"] = res.summary

        if not res.results and not res.summary:
            return ToolResult(
                ok=True,
                summary=f"No web results found for '{query}'.",
                data=data,
            )
        count = len(res.results)
        summary = (
            f"Found {count} web result(s) for '{query}'."
            if count
            else f"Retrieved grounded web answer for '{query}'."
        )
        return ToolResult(ok=True, summary=summary, data=data)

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

        final_url = clean_url
        ctype = ""
        raw_body = ""
        try:
            resp = requests.get(
                clean_url,
                timeout=12,
                headers={"User-Agent": _USER_AGENT, "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9"},
                allow_redirects=True,
            )
            if not allow_private_urls and resp.url:
                _, redir_err = _validate_public_url(resp.url)
                if redir_err:
                    return ToolResult(ok=False, summary=redir_err, error="blocked_redirect")

            if resp.status_code in {401, 403, 429, 503} and not allow_private_urls:
                unblocked = router.unblock_fetch(clean_url)
                if unblocked is not None:
                    ctype, raw_body = unblocked
                    final_url = clean_url
                else:
                    resp.raise_for_status()
            else:
                resp.raise_for_status()
                final_url = resp.url or clean_url
                ctype = (resp.headers.get("Content-Type") or "").lower()
                raw_body = resp.text
        except Exception as exc:
            return ToolResult(ok=False, summary=f"Failed to fetch webpage: {exc}", error=str(exc))

        if "html" in ctype or not ctype or "<html" in raw_body[:400].lower():
            title, text = _extract_readable_html(raw_body)
        elif "text/" in ctype or "json" in ctype:
            title, text = "", raw_body.strip()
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
            summary=f"Fetched '{title or final_url}' ({len(clipped)} chars).",
            data={
                "url": final_url,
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
                "Search the live web with high-precision Google/Gemini-grounded search and automatic fallback. "
                "Write specific queries including location, year, and company/role/site terms (e.g. 'data science "
                "internship Malaysia 2026 site:my.jobstreet.com'). For large lists (e.g. 15-20+ openings), run "
                "multiple distinct queries across different job boards/angles, then call web_fetch_page on "
                "promising URLs for exact requirements, salaries, and deadlines."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Specific web search query."},
                    "max_results": {"type": "integer", "description": "Number of results (1-20, default 10)."},
                    "timelimit": {
                        "type": "string",
                        "enum": ["d", "w", "m", "y"],
                        "description": "Optional recency filter: d=day, w=week, m=month, y=year.",
                    },
                    "country": {
                        "type": "string",
                        "description": "Optional 2-letter ISO country code to localize results (e.g. 'my', 'sg', 'us').",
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
