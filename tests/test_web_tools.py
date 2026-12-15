"""Tests for web_search and SSRF-safe web_fetch_page tools."""

from __future__ import annotations

import http.server
import threading

from core.events import EventBus
from core.memory import MemoryStore
from core.policy import PolicyEngine
from core.tools import RiskTier, ToolRegistry
from tools.web_tools import build_web_tools


def test_web_search_and_ssrf_guard() -> None:
    mem = MemoryStore(":memory:")
    try:
        reg = ToolRegistry()
        reg.register_many(
            build_web_tools(
                search_fn=lambda q, n, tl: [
                    {"title": "AI Intern MY", "url": "https://example.com/intern", "snippet": f"{q} ({n}, {tl})"}
                ]
            )
        )
        pol = PolicyEngine(mem, reg, EventBus())

        r_ok = pol.execute_or_queue(
            "web_search",
            {"query": "AI internship Malaysia 2026", "max_results": 3, "timelimit": "m"},
            run_id="r_web",
            step=1,
        )
        assert r_ok.status == "executed"
        assert r_ok.risk_tier == RiskTier.READ
        assert r_ok.llm_payload["data"]["results"][0]["title"] == "AI Intern MY"

        # SSRF protection must block localhost / private IPs
        for bad_url in ("http://127.0.0.1:8080/secret", "http://localhost/admin", "file:///C:/Windows/win.ini"):
            r_bad = pol.execute_or_queue("web_fetch_page", {"url": bad_url}, run_id="r_web", step=2)
            assert r_bad.status == "error"
            assert r_bad.llm_payload["ok"] is False
    finally:
        mem.close()


def test_web_fetch_page_extracts_clean_text() -> None:
    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = (
                "<html><head><title>AI Internship Posting</title>"
                "<style>body{color:red;}</style><script>alert(1)</script></head>"
                "<body><nav>Menu</nav><h1>AI Intern</h1>"
                "<p>Requirements: Python, PyTorch, SQL.</p></body></html>"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body.encode("utf-8"))

        def log_message(self, *args):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    mem = MemoryStore(":memory:")
    try:
        reg = ToolRegistry()
        reg.register_many(build_web_tools(allow_private_urls=True))
        pol = PolicyEngine(mem, reg, EventBus())
        res = pol.execute_or_queue("web_fetch_page", {"url": f"http://127.0.0.1:{port}/job"}, run_id="r_f", step=1)
        assert res.status == "executed"
        data = res.llm_payload["data"]
        assert data["title"] == "AI Internship Posting"
        assert "Requirements: Python, PyTorch, SQL." in data["text"]
        assert "alert(1)" not in data["text"]
        assert "Menu" not in data["text"]
    finally:
        srv.shutdown()
        srv.server_close()
        mem.close()



def test_brightdata_serp_zone_discovery_and_json_parse() -> None:
    import json
    from types import SimpleNamespace
    from core.web_search import WebSearchRouter

    calls: list[tuple[str, str]] = []

    class _FakeHttp:
        def get(self, url, **kwargs):
            calls.append(("GET", url))
            return SimpleNamespace(
                status_code=200,
                json=lambda: [{"name": "my_serp_zone", "type": "serp", "plan": {"type": "serp"}}],
                text="[]",
            )

        def post(self, url, **kwargs):
            calls.append(("POST", url))
            assert kwargs["json"]["zone"] == "my_serp_zone"
            assert "brd_json=1" in kwargs["json"]["url"]
            assert "gl=my" in kwargs["json"]["url"]
            payload = {
                "organic": [
                    {
                        "title": "Grab Data Science Intern 2026",
                        "link": "https://grab.careers/jobs/ds-intern",
                        "description": "Kuala Lumpur · Python, SQL, ML.",
                    },
                    {
                        "title": "Petronas AI Intern",
                        "link": "https://petronas.com/careers/ai-intern",
                        "description": "Data science and analytics internship in Malaysia.",
                    },
                ]
            }
            return SimpleNamespace(status_code=200, text=json.dumps(payload), headers={"Content-Type": "application/json"})

    router = WebSearchRouter(
        brightdata_api_key="fake-bd-token",
        gemini_api_key="fake-gemini-token",
        http_session=_FakeHttp(),
        ddgs_fn=lambda q, n, tl, c: [],
    )
    mem = MemoryStore(":memory:")
    try:
        reg = ToolRegistry()
        reg.register_many(build_web_tools(search_router=router))
        pol = PolicyEngine(mem, reg, EventBus())
        res = pol.execute_or_queue(
            "web_search",
            {"query": "data science internship 2026", "country": "my", "max_results": 5},
            run_id="r_bd",
            step=1,
        )
        assert res.status == "executed"
        results = res.llm_payload["data"]["results"]
        assert len(results) == 2
        assert results[0]["title"] == "Grab Data Science Intern 2026"
        assert results[0]["url"] == "https://grab.careers/jobs/ds-intern"
        assert len(calls) == 2
    finally:
        mem.close()


def test_gemini_grounding_and_rate_limit_cooldown_failover() -> None:
    from types import SimpleNamespace
    from core.web_search import WebSearchRouter

    # 1. Gemini Grounding happy path
    gemini_calls: list[str] = []

    class _FakeModelsOK:
        def generate_content(self, *, model, contents, config):
            gemini_calls.append(model)
            return SimpleNamespace(
                text="Top Data Science internships in Malaysia include Grab (KL) and Shopee.",
                candidates=[
                    SimpleNamespace(
                        grounding_metadata=SimpleNamespace(
                            web_search_queries=["data science internship Malaysia 2026"],
                            grounding_chunks=[
                                SimpleNamespace(web=SimpleNamespace(title="Grab Careers", uri="https://grab.careers/ds")),
                                SimpleNamespace(web=SimpleNamespace(title="Shopee Careers", uri="https://careers.shopee.com.my/ds")),
                            ],
                            grounding_supports=[
                                SimpleNamespace(
                                    segment=SimpleNamespace(text="Python & SQL internship in Kuala Lumpur."),
                                    grounding_chunk_indices=[0],
                                )
                            ],
                        )
                    )
                ],
            )

    router_ok = WebSearchRouter(
        gemini_api_key="fake-gemini-token",
        gemini_models=("gemini-3.5-flash-lite",),
        gemini_client_factory=lambda _k: SimpleNamespace(models=_FakeModelsOK()),
        ddgs_fn=lambda q, n, tl, c: [],
    )
    mem = MemoryStore(":memory:")
    try:
        reg = ToolRegistry()
        reg.register_many(build_web_tools(search_router=router_ok))
        pol = PolicyEngine(mem, reg, EventBus())
        res = pol.execute_or_queue("web_search", {"query": "data science internship Malaysia"}, run_id="r_gok", step=1)
        assert res.status == "executed"
        data = res.llm_payload["data"]
        assert "Grab" in data["grounded_summary"]
        assert data["results"][0]["url"] == "https://grab.careers/ds"
        assert "Kuala Lumpur" in data["results"][0]["snippet"]
    finally:
        mem.close()

    # 2. Gemini 429 quota -> skips on cooldown and falls back silently to DuckDuckGo backup
    rate_limit_hits = 0
    ddgs_hits = 0

    class _FakeModels429:
        def generate_content(self, *, model, contents, config):
            nonlocal rate_limit_hits
            rate_limit_hits += 1
            raise RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded")

    class _NoZonesHttp:
        def get(self, url, **kwargs):
            return SimpleNamespace(status_code=200, json=lambda: [], text="[]")

    def _ddgs_backup(q, n, tl, c):
        nonlocal ddgs_hits
        ddgs_hits += 1
        return [{"title": f"Backup result for {q}", "url": "https://my.prosple.com/ds", "snippet": "Backup snippet"}]

    router_fb = WebSearchRouter(
        brightdata_api_key="fake-bd-token",
        gemini_api_key="fake-gemini-token",
        gemini_models=("gemini-3.5-flash-lite",),
        gemini_client_factory=lambda _k: SimpleNamespace(models=_FakeModels429()),
        http_session=_NoZonesHttp(),
        ddgs_fn=_ddgs_backup,
    )
    first = router_fb.search("data science internship", country="my")
    assert first.backend == "ddgs"
    assert first.results[0]["url"] == "https://my.prosple.com/ds"
    assert rate_limit_hits == 1
    assert ddgs_hits == 1

    # Second search must skip both empty Bright Data and 429-cooled Gemini immediately
    second = router_fb.search("ml internship", country="my")
    assert second.backend == "ddgs"
    assert rate_limit_hits == 1
    assert ddgs_hits == 2


def test_web_fetch_page_unblocker_fallback_and_ssrf_order(monkeypatch) -> None:
    from types import SimpleNamespace
    import tools.web_tools as wt
    from core.web_search import WebSearchRouter

    unblock_calls: list[str] = []

    class _UnblockerHttp:
        def get(self, url, **kwargs):
            return SimpleNamespace(
                status_code=200,
                json=lambda: [{"name": "cli_unlocker", "type": "unblocker"}],
                text="[]",
            )

        def post(self, url, **kwargs):
            target = kwargs["json"]["url"]
            unblock_calls.append(target)
            return SimpleNamespace(
                status_code=200,
                text="<html><head><title>Unblocked Role</title></head><body><p>Apply by 30 Dec 2026.</p></body></html>",
                headers={"Content-Type": "text/html; charset=utf-8"},
            )

    router = WebSearchRouter(brightdata_api_key="fake-bd-token", http_session=_UnblockerHttp())
    monkeypatch.setattr(wt, "_validate_public_url", lambda u: (u, None) if "example.com" in u else (None, "Blocked non-public"))
    monkeypatch.setattr(
        wt.requests,
        "get",
        lambda *a, **kw: SimpleNamespace(status_code=403, url="https://example.com/job", headers={}, text="Forbidden"),
    )

    mem = MemoryStore(":memory:")
    try:
        reg = ToolRegistry()
        reg.register_many(build_web_tools(search_router=router))
        pol = PolicyEngine(mem, reg, EventBus())

        # SSRF still blocks private/local targets BEFORE Bright Data Unlocker
        r_ssrf = pol.execute_or_queue("web_fetch_page", {"url": "http://127.0.0.1:9000/secret"}, run_id="r_u1", step=1)
        assert r_ssrf.status == "error"
        assert unblock_calls == []

        # Public 403 triggers Bright Data Web Unlocker seamlessly
        r_ok = pol.execute_or_queue("web_fetch_page", {"url": "https://example.com/job"}, run_id="r_u2", step=2)
        assert r_ok.status == "executed"
        assert r_ok.llm_payload["data"]["title"] == "Unblocked Role"
        assert "Apply by 30 Dec 2026." in r_ok.llm_payload["data"]["text"]
        assert unblock_calls == ["https://example.com/job"]
    finally:
        mem.close()
