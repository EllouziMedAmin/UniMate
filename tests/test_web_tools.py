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
