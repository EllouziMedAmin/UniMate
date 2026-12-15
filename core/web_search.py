"""Resilient multi-tier live web search & Bright Data Unlocker failover."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import requests
from bs4 import BeautifulSoup

log = logging.getLogger(__name__)

DEFAULT_SEARCH_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3-flash-preview",
    "gemini-2.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite-preview",
)

_COUNTRY_TO_DDGS_REGION: dict[str, str] = {
    "my": "my-en",
    "sg": "sg-en",
    "us": "us-en",
    "uk": "uk-en",
    "gb": "uk-en",
    "au": "au-en",
    "ca": "ca-en",
    "in": "in-en",
    "id": "id-en",
    "cn": "cn-zh",
    "jp": "jp-jp",
}


@dataclass
class WebSearchResponse:
    """Normalized response returned by WebSearchRouter."""

    query: str
    results: list[dict[str, Any]]
    summary: str = ""
    backend: str = ""
    queries_used: list[str] = field(default_factory=list)
    fallback_notes: list[str] = field(default_factory=list)


def _normalize_url(url: str) -> str:
    raw = (url or "").strip()
    if not raw:
        return ""
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return raw
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}{parsed.path}".rstrip("/") + (
        f"?{parsed.query}" if parsed.query else ""
    )


def _unwrap_google_href(href: str) -> str:
    raw = (href or "").strip()
    if not raw:
        return ""
    if raw.startswith("/url?") or raw.startswith("https://www.google.com/url?"):
        parsed = urllib.parse.urlparse(raw)
        qs = urllib.parse.parse_qs(parsed.query)
        target = (qs.get("q") or qs.get("url") or [""])[0]
        if target.startswith(("http://", "https://")):
            return target.strip()
    if raw.startswith(("http://", "https://")):
        return raw
    return ""


def _dedupe_results(rows: list[dict[str, Any]], max_results: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        url = str(row.get("url") or "").strip()
        title = str(row.get("title") or "").strip()
        snippet = str(row.get("snippet") or "").strip()
        if not url and not title and not snippet:
            continue
        key = _normalize_url(url) if url else title.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append({"title": title or url, "url": url, "snippet": snippet})
        if len(out) >= max_results:
            break
    return out


def _parse_brightdata_serp_payload(raw_text: str, max_results: int) -> list[dict[str, Any]]:
    """Parse either Bright Data SERP JSON (brd_json=1) or Google HTML output."""
    text = (raw_text or "").strip()
    if not text:
        return []

    rows: list[dict[str, Any]] = []
    if text.startswith("{") or text.startswith("["):
        try:
            payload = json.loads(text)
            if isinstance(payload, dict):
                featured = payload.get("featured_snippet") or payload.get("answer_box")
                if isinstance(featured, dict):
                    f_url = str(featured.get("link") or featured.get("url") or "").strip()
                    f_title = str(featured.get("title") or "Featured Result").strip()
                    f_snip = str(featured.get("description") or featured.get("snippet") or featured.get("answer") or "").strip()
                    if f_url or f_snip:
                        rows.append({"title": f_title, "url": f_url, "snippet": f_snip})

                organic = payload.get("organic") or payload.get("results") or []
                if isinstance(organic, list):
                    for item in organic:
                        if not isinstance(item, dict):
                            continue
                        rows.append({
                            "title": str(item.get("title") or "").strip(),
                            "url": str(item.get("link") or item.get("url") or "").strip(),
                            "snippet": str(item.get("description") or item.get("snippet") or "").strip(),
                        })

                knowledge = payload.get("knowledge")
                if isinstance(knowledge, dict) and not rows:
                    k_url = str(knowledge.get("site_link") or knowledge.get("link") or "").strip()
                    k_title = str(knowledge.get("title") or knowledge.get("name") or "").strip()
                    k_desc = str(knowledge.get("description") or "").strip()
                    if k_title or k_desc:
                        rows.append({"title": k_title, "url": k_url, "snippet": k_desc})

                return _dedupe_results(rows, max_results)
        except json.JSONDecodeError:
            pass

    soup = BeautifulSoup(text, "html.parser")
    # Standard Google organic cards carry an <h3> inside an <a>.
    for h3 in soup.find_all("h3"):
        title = " ".join(h3.get_text(" ", strip=True).split())
        if not title:
            continue
        link_tag = h3.find_parent("a")
        if link_tag is None and h3.parent is not None:
            link_tag = h3.parent.find("a", href=True)
        url = _unwrap_google_href(str(link_tag.get("href") or "")) if link_tag is not None else ""
        if not url:
            continue
        snippet = ""
        card = h3.find_parent("div", class_="g") or h3.find_parent("div")
        if card is not None:
            for cls in ("VwiC3b", "aCOpRe", "s3v9rd", "IsZvec"):
                el = card.find(class_=cls)
                if el is not None:
                    snippet = " ".join(el.get_text(" ", strip=True).split())
                    if snippet:
                        break
            if not snippet:
                full = " ".join(card.get_text(" ", strip=True).split())
                if len(full) > len(title) + 12:
                    snippet = full.replace(title, "", 1).strip()[:280]
        rows.append({"title": title, "url": url, "snippet": snippet})

    return _dedupe_results(rows, max_results)


def _attr_or_key(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _extract_gemini_grounding(resp: Any, max_results: int) -> tuple[str, list[dict[str, Any]], list[str]]:
    """Extract grounded text, source results, and queries from a Gemini response."""
    summary = str(_attr_or_key(resp, "text", "") or "").strip()
    candidates = list(_attr_or_key(resp, "candidates", None) or [])
    cand0 = candidates[0] if candidates else None
    gm = _attr_or_key(cand0, "grounding_metadata", None)

    raw_queries = list(_attr_or_key(gm, "web_search_queries", None) or [])
    queries_used = [str(q).strip() for q in raw_queries if str(q).strip()]

    chunk_snippets: dict[int, list[str]] = {}
    for sup in list(_attr_or_key(gm, "grounding_supports", None) or []):
        seg = _attr_or_key(sup, "segment", None)
        seg_text = str(_attr_or_key(seg, "text", "") or "").strip()
        if not seg_text:
            continue
        for idx in list(_attr_or_key(sup, "grounding_chunk_indices", None) or []):
            try:
                ci = int(idx)
            except (TypeError, ValueError):
                continue
            bucket = chunk_snippets.setdefault(ci, [])
            if seg_text not in bucket and len(" ".join(bucket)) < 240:
                bucket.append(seg_text)

    rows: list[dict[str, Any]] = []
    for idx, ch in enumerate(list(_attr_or_key(gm, "grounding_chunks", None) or [])):
        web = _attr_or_key(ch, "web", None)
        if web is None:
            continue
        url = str(_attr_or_key(web, "uri", "") or _attr_or_key(web, "url", "") or "").strip()
        title = str(_attr_or_key(web, "title", "") or "").strip()
        snippet = " ".join(chunk_snippets.get(idx, [])).strip()[:320]
        if url or title:
            rows.append({"title": title or url, "url": url, "snippet": snippet})

    return summary, _dedupe_results(rows, max_results), queries_used


def _default_ddgs_search(
    query: str,
    max_results: int,
    timelimit: Optional[str],
    country: Optional[str] = None,
) -> list[dict[str, Any]]:
    try:
        from ddgs import DDGS  # type: ignore[import-untyped]

        ddgs_cls = DDGS
    except ImportError:
        from duckduckgo_search import DDGS  # type: ignore[import-untyped]

        ddgs_cls = DDGS

    kwargs: dict[str, Any] = {"max_results": max_results}
    if timelimit:
        kwargs["timelimit"] = timelimit
    if country:
        region = _COUNTRY_TO_DDGS_REGION.get(country.strip().lower())
        if region:
            kwargs["region"] = region
    with ddgs_cls() as client:
        rows = list(client.text(query, **kwargs) or [])
    out: list[dict[str, Any]] = []
    for r in rows[:max_results]:
        out.append({
            "title": str(r.get("title") or "").strip(),
            "url": str(r.get("href") or r.get("link") or "").strip(),
            "snippet": str(r.get("body") or r.get("snippet") or "").strip(),
        })
    return _dedupe_results(out, max_results)


def _classify_http_cooldown(status_code: int) -> tuple[str, float]:
    if status_code == 429:
        return "rate_limited", 180.0
    if status_code in (401, 403):
        return "auth_or_blocked", 600.0
    if status_code in (400, 404):
        return "not_found", 120.0
    if status_code >= 500:
        return "server_error", 60.0
    return "http_error", 60.0


def _classify_exception_cooldown(exc: Exception) -> tuple[str, float]:
    code = getattr(exc, "code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    msg = str(exc).lower()
    if code == 404 or "404" in msg or "not_found" in msg:
        return "not_found", 3600.0
    if code == 429 or "429" in msg or "resource_exhausted" in msg or "quota" in msg or "rate limit" in msg:
        return "rate_limited", 300.0
    if code in (401, 403) or "401" in msg or "403" in msg or "permission" in msg or "api key" in msg:
        return "auth_error", 600.0
    if (isinstance(code, int) and code >= 500) or "503" in msg or "504" in msg or "timeout" in msg:
        return "transient", 90.0
    return "error", 60.0


class WebSearchRouter:
    """Routes search queries across Bright Data SERP, Gemini Grounding, and DuckDuckGo with cooldown failover."""

    def __init__(
        self,
        *,
        gemini_api_key: str = "",
        gemini_models: tuple[str, ...] = DEFAULT_SEARCH_GEMINI_MODELS,
        brightdata_api_key: str = "",
        brightdata_serp_zone: str = "",
        brightdata_unlocker_zone: str = "",
        preferred_provider: str = "auto",
        timeout_s: float = 15.0,
        gemini_client_factory: Optional[Callable[[str], Any]] = None,
        http_session: Any = None,
        ddgs_fn: Optional[Callable[[str, int, Optional[str], Optional[str]], list[dict[str, Any]]]] = None,
    ):
        self.gemini_api_key = (gemini_api_key or "").strip()
        self.gemini_models = tuple(gemini_models) or DEFAULT_SEARCH_GEMINI_MODELS
        self.brightdata_api_key = (brightdata_api_key or "").strip()
        self.brightdata_serp_zone = (brightdata_serp_zone or "").strip()
        self.brightdata_unlocker_zone = (brightdata_unlocker_zone or "").strip()
        pref = (preferred_provider or "auto").strip().lower()
        self.preferred_provider = pref if pref in {"auto", "gemini", "brightdata", "ddgs"} else "auto"
        self.timeout_s = max(4.0, float(timeout_s))

        self._gemini_client_factory = gemini_client_factory
        self._http = http_session or requests
        self._ddgs_fn = ddgs_fn or _default_ddgs_search

        self._lock = threading.Lock()
        self._backend_cooldown_until: dict[str, float] = {}
        self._gemini_model_cooldown_until: dict[str, float] = {}
        self._bd_zone_cache: Optional[tuple[float, str, str]] = None
        self._gemini_client: Any = None

    @classmethod
    def from_config(cls, config: Any = None) -> "WebSearchRouter":
        if config is not None:
            gemini_key = config.key_for_provider("gemini") if hasattr(config, "key_for_provider") else ""
            return cls(
                gemini_api_key=gemini_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "",
                brightdata_api_key=getattr(config, "brightdata_api_key", "") or os.environ.get("BRIGHTDATA_API_KEY") or "",
                brightdata_serp_zone=getattr(config, "brightdata_serp_zone", "") or os.environ.get("BRIGHTDATA_SERP_ZONE") or "",
                brightdata_unlocker_zone=(
                    getattr(config, "brightdata_unlocker_zone", "") or os.environ.get("BRIGHTDATA_UNLOCKER_ZONE") or ""
                ),
                preferred_provider=getattr(config, "search_provider", "") or os.environ.get("UNIMATE_SEARCH_PROVIDER") or "auto",
            )
        return cls(
            gemini_api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "",
            brightdata_api_key=os.environ.get("BRIGHTDATA_API_KEY") or "",
            brightdata_serp_zone=os.environ.get("BRIGHTDATA_SERP_ZONE") or "",
            brightdata_unlocker_zone=os.environ.get("BRIGHTDATA_UNLOCKER_ZONE") or "",
            preferred_provider=os.environ.get("UNIMATE_SEARCH_PROVIDER") or "auto",
        )

    def _is_backend_cooling_down(self, name: str) -> bool:
        with self._lock:
            return time.monotonic() < self._backend_cooldown_until.get(name, 0.0)

    def _set_backend_cooldown(self, name: str, seconds: float) -> None:
        if seconds <= 0:
            return
        with self._lock:
            self._backend_cooldown_until[name] = max(
                self._backend_cooldown_until.get(name, 0.0),
                time.monotonic() + float(seconds),
            )

    def _is_model_cooling_down(self, model: str) -> bool:
        with self._lock:
            return time.monotonic() < self._gemini_model_cooldown_until.get(model, 0.0)

    def _set_model_cooldown(self, model: str, seconds: float) -> None:
        if seconds <= 0:
            return
        with self._lock:
            self._gemini_model_cooldown_until[model] = max(
                self._gemini_model_cooldown_until.get(model, 0.0),
                time.monotonic() + float(seconds),
            )

    def discover_brightdata_zones(self) -> tuple[str, str]:
        """Resolve active (serp_zone, unlocker_zone) from config or Bright Data zone list."""
        if self.brightdata_serp_zone and self.brightdata_unlocker_zone:
            return self.brightdata_serp_zone, self.brightdata_unlocker_zone
        if not self.brightdata_api_key:
            return self.brightdata_serp_zone, self.brightdata_unlocker_zone

        now = time.monotonic()
        with self._lock:
            if self._bd_zone_cache is not None and (now - self._bd_zone_cache[0]) < 300.0:
                return self._bd_zone_cache[1], self._bd_zone_cache[2]

        serp = self.brightdata_serp_zone
        unlocker = self.brightdata_unlocker_zone
        try:
            resp = self._http.get(
                "https://api.brightdata.com/zone/get_active_zones",
                headers={"Authorization": f"Bearer {self.brightdata_api_key}"},
                timeout=min(self.timeout_s, 8.0),
            )
            if resp.status_code == 200:
                zones = resp.json()
                if isinstance(zones, list):
                    for z in zones:
                        if not isinstance(z, dict):
                            continue
                        z_name = str(z.get("name") or "").strip()
                        if not z_name:
                            continue
                        plan = z.get("plan") if isinstance(z.get("plan"), dict) else {}
                        z_type = str(z.get("type") or plan.get("type") or "").strip().lower()
                        lower_name = z_name.lower()
                        if not serp and (z_type == "serp" or "serp" in lower_name):
                            serp = z_name
                        elif not unlocker and (
                            z_type in {"unblocker", "unlocker", "web_unlocker"}
                            or "unlocker" in lower_name
                            or "unblocker" in lower_name
                        ):
                            unlocker = z_name
            elif resp.status_code in (401, 403, 429):
                _reason, cd = _classify_http_cooldown(resp.status_code)
                self._set_backend_cooldown("brightdata_serp", cd)
                self._set_backend_cooldown("brightdata_unlocker", cd)
        except Exception as exc:
            log.debug("Bright Data zone discovery error: %s", exc)

        with self._lock:
            self._bd_zone_cache = (time.monotonic(), serp, unlocker)
        if not serp and not unlocker:
            self._set_backend_cooldown("brightdata_serp", 120.0)
            self._set_backend_cooldown("brightdata_unlocker", 120.0)
        return serp, unlocker

    def _get_gemini_client(self) -> Any:
        with self._lock:
            if self._gemini_client is not None:
                return self._gemini_client
        if self._gemini_client_factory is not None:
            client = self._gemini_client_factory(self.gemini_api_key)
        else:
            from google import genai

            client = genai.Client(api_key=self.gemini_api_key)
        with self._lock:
            self._gemini_client = client
        return client

    def _search_brightdata(
        self,
        query: str,
        max_results: int,
        timelimit: Optional[str],
        country: Optional[str],
    ) -> WebSearchResponse:
        serp_zone, unlocker_zone = self.discover_brightdata_zones()
        zone = serp_zone or unlocker_zone
        if not zone:
            self._set_backend_cooldown("brightdata_serp", 120.0)
            raise RuntimeError("No active Bright Data SERP or Web Unlocker zone found.")

        params: list[tuple[str, str]] = [
            ("q", query),
            ("num", str(max(max_results, 8))),
            ("hl", "en"),
        ]
        if country and len(country.strip()) == 2:
            params.append(("gl", country.strip().lower()))
        if timelimit in {"d", "w", "m", "y"}:
            params.append(("tbs", f"qdr:{timelimit}"))
        if serp_zone and zone == serp_zone:
            params.append(("brd_json", "1"))

        google_url = "https://www.google.com/search?" + urllib.parse.urlencode(params)
        resp = self._http.post(
            "https://api.brightdata.com/request",
            headers={
                "Authorization": f"Bearer {self.brightdata_api_key}",
                "Content-Type": "application/json",
            },
            json={"zone": zone, "url": google_url, "format": "raw"},
            timeout=self.timeout_s,
        )
        if resp.status_code != 200:
            reason, cd = _classify_http_cooldown(resp.status_code)
            self._set_backend_cooldown("brightdata_serp", cd)
            raise RuntimeError(f"Bright Data SERP {reason} (HTTP {resp.status_code}).")

        results = _parse_brightdata_serp_payload(resp.text, max_results)
        return WebSearchResponse(
            query=query,
            results=results,
            summary="",
            backend="brightdata_serp",
            queries_used=[query],
        )

    def _search_gemini_grounding(
        self,
        query: str,
        max_results: int,
        timelimit: Optional[str],
        country: Optional[str],
    ) -> WebSearchResponse:
        from google.genai import types

        hints: list[str] = []
        if country:
            hints.append(f"Prioritize results relevant to country code '{country.upper()}'.")
        tl_map = {"d": "past 24 hours", "w": "past week", "m": "past month", "y": "past year"}
        if timelimit in tl_map:
            hints.append(f"Focus on recent information from the {tl_map[timelimit]}.")

        prompt = (
            f"Use Google Search to research this query thoroughly: {query}\n"
            + (" ".join(hints) + "\n" if hints else "")
            + f"Return up to {max_results} concrete findings with specific titles, organizations/sources, "
            "key details (locations, requirements, dates, or deadlines when relevant), and verified links."
        )

        client = self._get_gemini_client()
        last_exc: Optional[Exception] = None
        min_cd = 180.0

        for model in self.gemini_models:
            if self._is_model_cooling_down(model):
                continue
            try:
                resp = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        tools=[types.Tool(google_search=types.GoogleSearch())],
                        temperature=0.1,
                    ),
                )
                summary, results, queries_used = _extract_gemini_grounding(resp, max_results)
                if summary or results:
                    return WebSearchResponse(
                        query=query,
                        results=results,
                        summary=summary,
                        backend="gemini_grounding",
                        queries_used=queries_used or [query],
                    )
            except Exception as exc:
                last_exc = exc
                reason, cd = _classify_exception_cooldown(exc)
                self._set_model_cooldown(model, cd)
                min_cd = min(min_cd, cd)
                log.info("Gemini search grounding model %s skipped (%s, %ds)", model, reason, int(cd))
                continue

        self._set_backend_cooldown("gemini_grounding", min_cd)
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("All Gemini search grounding models are temporarily on cooldown.")

    def _ordered_backends(self) -> list[str]:
        if self.preferred_provider == "ddgs":
            return ["ddgs"]
        if self.preferred_provider == "gemini":
            order = ["gemini_grounding", "brightdata_serp", "ddgs"]
        else:
            # Both 'auto' and 'brightdata' prioritize structured Google SERP -> Gemini Grounding -> DDGS backup.
            order = ["brightdata_serp", "gemini_grounding", "ddgs"]
        out: list[str] = []
        for b in order:
            if b == "brightdata_serp" and not self.brightdata_api_key:
                continue
            if b == "gemini_grounding" and not self.gemini_api_key:
                continue
            out.append(b)
        return out or ["ddgs"]

    def search(
        self,
        query: str,
        *,
        max_results: int = 8,
        timelimit: Optional[str] = None,
        country: Optional[str] = None,
    ) -> WebSearchResponse:
        clean_query = (query or "").strip()
        if not clean_query:
            return WebSearchResponse(query="", results=[], backend="none")
        n = max(1, min(20, int(max_results)))
        tl = (timelimit or "").strip().lower() or None
        if tl not in {"d", "w", "m", "y"}:
            tl = None
        cc = (country or "").strip().lower() or None

        notes: list[str] = []
        last_err: Optional[Exception] = None
        attempted = 0

        for backend in self._ordered_backends():
            if self._is_backend_cooling_down(backend):
                notes.append(f"{backend}: cooldown")
                continue
            attempted += 1
            try:
                if backend == "brightdata_serp":
                    res = self._search_brightdata(clean_query, n, tl, cc)
                elif backend == "gemini_grounding":
                    res = self._search_gemini_grounding(clean_query, n, tl, cc)
                else:
                    rows = self._ddgs_fn(clean_query, n, tl, cc)
                    res = WebSearchResponse(
                        query=clean_query,
                        results=rows,
                        summary="",
                        backend="ddgs",
                        queries_used=[clean_query],
                    )
                if res.results or res.summary:
                    res.fallback_notes = notes
                    return res
                notes.append(f"{backend}: empty")
            except Exception as exc:
                last_err = exc
                notes.append(f"{backend}: {str(exc)[:90]}")
                log.debug("Search backend %s failed: %s", backend, exc)

        # Last-resort DDGS if skipped by cooldown only or nothing returned yet and wasn't just attempted.
        if attempted == 0 or ("ddgs" not in [b for b in self._ordered_backends() if not self._is_backend_cooling_down(b)]):
            try:
                rows = self._ddgs_fn(clean_query, n, tl, cc)
                return WebSearchResponse(
                    query=clean_query,
                    results=rows,
                    summary="",
                    backend="ddgs",
                    queries_used=[clean_query],
                    fallback_notes=notes,
                )
            except Exception as exc:
                last_err = exc
                notes.append(f"ddgs: {str(exc)[:90]}")

        if last_err is not None:
            raise last_err
        return WebSearchResponse(
            query=clean_query,
            results=[],
            summary="",
            backend="none",
            queries_used=[clean_query],
            fallback_notes=notes,
        )

    def unblock_fetch(self, url: str) -> Optional[tuple[str, str]]:
        """Fetch an already-SSRF-validated public URL through Bright Data Web Unlocker if configured."""
        if not self.brightdata_api_key or self._is_backend_cooling_down("brightdata_unlocker"):
            return None
        _serp, unlocker = self.discover_brightdata_zones()
        if not unlocker:
            return None
        try:
            resp = self._http.post(
                "https://api.brightdata.com/request",
                headers={
                    "Authorization": f"Bearer {self.brightdata_api_key}",
                    "Content-Type": "application/json",
                },
                json={"zone": unlocker, "url": url, "format": "raw"},
                timeout=max(self.timeout_s, 18.0),
            )
            if resp.status_code != 200:
                _reason, cd = _classify_http_cooldown(resp.status_code)
                self._set_backend_cooldown("brightdata_unlocker", cd)
                return None
            ctype = str(resp.headers.get("Content-Type") or "text/html").lower()
            return ctype, resp.text
        except Exception as exc:
            log.debug("Bright Data unblock_fetch failed: %s", exc)
            return None
