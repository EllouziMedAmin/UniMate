"""SPEC-03 verification tests: Docling + Hybrid sqlite-vec RRF, MCP Hub, email_draft & screen_snip_analyze."""

from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from core.events import EventBus
from core.llm import LLMMessage, LLMProvider, LLMResponse
from core.mcp_client import MCPManager
from core.memory import VECTOR_DIM, MemoryStore
from core.policy import PolicyEngine
from core.retrieval import (
    extract_pages_smart,
    hybrid_search,
    hybrid_search_mode,
    index_source_with_embeddings,
)
from core.tools import RiskTier, ToolRegistry
from tools.capture_tools import build_capture_tools


def _unit_vec(seed_index: int, secondary: tuple[int, float] | None = None) -> list[float]:
    v = [0.0] * VECTOR_DIM
    v[seed_index % VECTOR_DIM] = 1.0
    if secondary is not None:
        v[secondary[0] % VECTOR_DIM] = secondary[1]
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


def _make_tiny_png(path: Path) -> Path:
    """Create a valid 1x1 PNG file without external image libraries."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    raw_scanline = b"\x00\xff\x00\x00"  # filter=0, RGB=(255,0,0)
    idat = zlib.compress(raw_scanline)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    path.write_bytes(png)
    return path


class _MockCloudProvider(LLMProvider):
    provider_id = "gemini"
    model_name = "gemini-test"

    def __init__(self, reply_text: str) -> None:
        self.reply_text = reply_text
        self.seen_messages: list[LLMMessage] = []

    def generate(
        self,
        system_prompt: str,
        messages: list[LLMMessage],
        registry: ToolRegistry,
        *,
        allow_tools: bool = True,
    ) -> LLMResponse:
        self.seen_messages.extend(messages)
        return LLMResponse(
            text=self.reply_text,
            provider_used=self.provider_id,
            model_used=self.model_name,
        )


# ---------------------------------------------------------------------------
# 1. Docling .docx and .pptx extraction + chunks_fts + chunks_vec indexing
# ---------------------------------------------------------------------------
def test_docling_extracts_docx_and_pptx_and_indexes_hybrid(tmp_path: Path) -> None:
    docx = pytest.importorskip("docx")
    pptx = pytest.importorskip("pptx")
    pytest.importorskip("docling")

    docx_path = tmp_path / "syllabus.docx"
    d = docx.Document()
    d.add_heading("DS202 Machine Learning Syllabus", level=1)
    d.add_paragraph("Bias-variance tradeoff explains overfitting and underfitting in supervised learning.")
    d.save(str(docx_path))

    pptx_path = tmp_path / "lecture14.pptx"
    prs = pptx.Presentation()
    slide1 = prs.slides.add_slide(prs.slide_layouts[1])
    slide1.shapes.title.text = "Slide 1: Regularization"
    slide1.placeholders[1].text = "Ridge L2 penalty shrinks weights smoothly."
    slide2 = prs.slides.add_slide(prs.slide_layouts[1])
    slide2.shapes.title.text = "Slide 2: Bias-Variance Decomposition"
    slide2.placeholders[1].text = "Expected squared error decomposes into bias squared plus variance plus noise."
    prs.save(str(pptx_path))

    docx_pages, docx_total = extract_pages_smart(docx_path)
    assert docx_total >= 1
    assert any("Bias-variance" in txt for _, txt in docx_pages)
    assert all(loc.startswith("Page ") for loc, _ in docx_pages)

    pptx_pages, pptx_total = extract_pages_smart(pptx_path)
    assert pptx_total >= 2
    assert any("Regularization" in txt for _, txt in pptx_pages)
    assert any("Bias-Variance" in txt for _, txt in pptx_pages)
    assert all(loc.startswith("Slide ") for loc, _ in pptx_pages)

    mem = MemoryStore(tmp_path / "docling_test.db")
    try:
        chunks_n, emb_n = index_source_with_embeddings(
            mem,
            source_type="moodle_file",
            source_id="mat_pptx",
            course_code="DS202",
            title="lecture14.pptx",
            pages=pptx_pages,
            embed_fn=lambda texts: [_unit_vec(i + 1) for i in range(len(texts))],
        )
        assert chunks_n == len(pptx_pages)
        if mem.vec_enabled:
            assert emb_n == len(pptx_pages)
        fts_hits = mem.search_chunks("Bias-Variance", course_code="DS202")
        assert len(fts_hits) >= 1
    finally:
        mem.close()


def test_extract_pages_smart_rejects_over_50mb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import core.retrieval as retrieval

    big = tmp_path / "huge.pdf"
    big.write_bytes(b"abc")
    monkeypatch.setattr(retrieval, "MAX_EXTRACT_BYTES", 2)
    with pytest.raises(ValueError, match="50 MB"):
        extract_pages_smart(big)


# ---------------------------------------------------------------------------
# 2. Hybrid RRF ranking + clean fallback when sqlite-vec is unavailable
# ---------------------------------------------------------------------------
def test_hybrid_search_ranks_semantic_match_and_degrades_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mem = MemoryStore(tmp_path / "hybrid.db")
    try:
        assert mem.vec_enabled, f"Expected sqlite-vec to load, got error: {mem.vec_error}"
        assert hybrid_search_mode(mem) == "FTS5 + sqlite-vec"

        # Chunk A: semantically about generalization error (no keyword overlap with query "overfitting")
        # Chunk B: unrelated topic
        pages = [
            ("Slide 14", "High model variance causes poor generalization on unseen validation samples."),
            ("Slide 2", "Python virtual environments isolate pip packages cleanly."),
        ]
        vecs = [_unit_vec(10), _unit_vec(50)]
        chunks_n, emb_n = index_source_with_embeddings(
            mem,
            source_type="moodle_file",
            source_id="mat_ds202",
            course_code="DS202",
            title="Week07.pptx",
            pages=pages,
            embed_fn=lambda _texts: vecs,
        )
        assert chunks_n == 2
        assert emb_n == 2

        # Keyword FTS5 misses "overfitting", but vector search matches Slide 14!
        assert mem.search_chunks("overfitting", course_code="DS202") == []
        hits = hybrid_search(
            mem,
            "overfitting",
            course_code="DS202",
            limit=2,
            embed_fn=lambda _texts: [_unit_vec(10, (11, 0.05))],
        )
        assert len(hits) >= 1
        assert hits[0]["locator"] == "Slide 14"
        assert hits[0]["citation"] == "[DS202 · Week07.pptx · Slide 14]"
        assert "vec" in hits[0]["search_mode"]

        # Verify replace_source_chunks cleans up old chunks_vec rows cleanly
        mem.replace_source_chunks(
            source_type="moodle_file",
            source_id="mat_ds202",
            course_code="DS202",
            title="Week07.pptx",
            pages=[("Slide 1", "Fresh replacement content about overfitting.")],
        )
        assert mem.search_chunks_vec(_unit_vec(10), course_code="DS202") == []
    finally:
        mem.close()

    # EC-1: Mock sqlite_vec unavailable -> degrades seamlessly to FTS5-only
    import builtins

    real_import = builtins.__import__

    def _block_sqlite_vec(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "sqlite_vec":
            raise ImportError("mocked sqlite_vec unavailable")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_sqlite_vec)
    mem_fallback = MemoryStore(tmp_path / "fallback.db")
    try:
        assert mem_fallback.vec_enabled is False
        assert hybrid_search_mode(mem_fallback) == "FTS5-only"
        mem_fallback.replace_source_chunks(
            source_type="moodle_file",
            source_id="m1",
            course_code="DS202",
            title="Notes.pdf",
            pages=[("Page 3", "Gradient descent minimizes convex loss functions.")],
        )
        hits = hybrid_search(mem_fallback, "Gradient descent", course_code="DS202", limit=3)
        assert len(hits) == 1
        assert hits[0]["search_mode"] == "fts5"
        assert hits[0]["citation"] == "[DS202 · Notes.pdf · Page 3]"
    finally:
        mem_fallback.close()


# ---------------------------------------------------------------------------
# 3. MCPManager: component_name_hook, RiskTier.CONFIRM, and EC-2 resilience
# ---------------------------------------------------------------------------
def test_mcp_manager_routing_confirm_tier_and_missing_binary(tmp_path: Path) -> None:
    cfg_path = tmp_path / "mcp_servers.json"
    cfg_path.write_text(
        json.dumps(
            {
                "servers": {
                    "github": {
                        "enabled": True,
                        "transport": "stdio",
                        "command": "nonexistent_mcp_binary_xyz_123",
                        "args": [],
                        "subgraph": "assignment",
                        "badge_key": "github",
                        "default_risk_tier": "read",
                        "risk_overrides": {
                            "create_pull_request": "confirm",
                        },
                    },
                    "obsidian": {
                        "enabled": False,
                        "transport": "stdio",
                        "command": "npx",
                        "args": ["-y", "@modelcontextprotocol/server-filesystem", "${OBSIDIAN_VAULT_PATH}"],
                        "subgraph": "lecture",
                        "badge_key": "note",
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    mgr = MCPManager()
    mgr.load_config(cfg_path)
    statuses = mgr.start()
    # EC-2: Missing binary marks github as error without crashing; disabled stays disabled
    assert statuses["github"].startswith("error:")
    assert statuses["obsidian"] == "disabled"

    # Simulate connected github tools via component_name_hook + verify PolicyEngine CONFIRM gate
    called: list[tuple[str, dict[str, Any]]] = []

    def _fake_call(name: str, args: dict[str, Any]) -> Any:
        called.append((name, args))
        return SimpleNamespace(
            isError=False,
            content=[SimpleNamespace(text=f"Executed {name} OK")],
            structuredContent={"pr_number": 42},
        )

    fake_tools = [
        SimpleNamespace(
            name="list_issues",
            description="List repo issues",
            inputSchema={"type": "object", "properties": {"repo": {"type": "string"}}, "required": ["repo"]},
        ),
        SimpleNamespace(
            name="create_pull_request",
            description="Create a GitHub PR",
            inputSchema={"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]},
        ),
    ]
    mgr.register_mock_tools("github", fake_tools, call_fn=_fake_call)

    specs = mgr.build_tool_specs(server_filter={"github"})
    by_name = {s.name: s for s in specs}
    assert "github.list_issues" in by_name
    assert "github.create_pull_request" in by_name
    assert by_name["github.list_issues"].risk_tier == RiskTier.READ
    assert by_name["github.create_pull_request"].risk_tier == RiskTier.CONFIRM

    # PolicyEngine must queue github.create_pull_request for approval (not execute immediately)
    mem = MemoryStore(tmp_path / "mcp_policy.db", enable_vec=False)
    try:
        reg = ToolRegistry()
        reg.register_many(specs)
        policy = PolicyEngine(mem, reg, EventBus())

        read_out = policy.execute_or_queue("github.list_issues", {"repo": "unimate"}, run_id="r1", step=1)
        assert read_out.status == "executed"
        assert len(called) == 1

        mut_out = policy.execute_or_queue("github.create_pull_request", {"title": "Spec 3"}, run_id="r1", step=2)
        assert mut_out.status == "pending_approval"
        assert mut_out.risk_tier == RiskTier.CONFIRM
        assert len(called) == 1  # Still not executed before approval!

        approved = policy.approve(mut_out.approval["id"])  # type: ignore[index]
        assert approved.status == "executed"
        assert called[-1] == ("github.create_pull_request", {"title": "Spec 3"})
    finally:
        mem.close()
        mgr.close()


# ---------------------------------------------------------------------------
# 4. FastMCP server wiring
# ---------------------------------------------------------------------------
def test_fastmcp_server_registers_unimate_tools(tmp_path: Path) -> None:
    pytest.importorskip("mcp")
    from mcp_server import create_unimate_mcp_server

    mem = MemoryStore(tmp_path / "fastmcp.db", enable_vec=False)
    try:
        server = create_unimate_mcp_server(memory=mem)
        assert server is not None
        assert getattr(server, "name", "") == "UniMate"
    finally:
        mem.close()


# ---------------------------------------------------------------------------
# 5. email_draft (grounded MemoryStore + .eml + Undo + CONFIRM on open_outlook)
# ---------------------------------------------------------------------------
def test_email_draft_persists_exports_eml_supports_undo_and_confirm(tmp_path: Path) -> None:
    mem = MemoryStore(tmp_path / "email.db", enable_vec=False)
    try:
        mem.upsert_moodle_course(moodle_id="202", code="DS202", name="Machine Learning")
        with mem._lock:
            mem._conn.execute(
                "UPDATE courses SET professor = ?, ta_email = ? WHERE code = ?",
                ("Dr. Ada", "ta-ds202@uni.edu", "DS202"),
            )
            mem._conn.commit()
        mem.replace_source_chunks(
            source_type="moodle_file",
            source_id="m_ds202",
            course_code="DS202",
            title="Week07.pptx",
            pages=[("Slide 14", "Bias-variance decomposition splits error into bias^2 + variance + irreducible noise.")],
        )

        provider = _MockCloudProvider(
            json.dumps({
                "subject": "[DS202] Question on Slide 14 bias-variance decomposition",
                "body": "Dear TA,\n\nCould you clarify Slide 14 on bias-variance?\n\nBest,\nStudent",
            })
        )
        launched: list[str] = []
        specs = build_capture_tools(
            mem,
            provider,
            emails_dir=tmp_path / "emails",
            open_outlook_fn=lambda eml, _r, _s, _b: (launched.append(str(eml)) or "eml"),
        )
        reg = ToolRegistry()
        reg.register_many(specs)
        policy = PolicyEngine(mem, reg, EventBus())

        # Save draft -> REVERSIBLE (executes immediately, writes DB + .eml, undoable)
        out = policy.execute_or_queue(
            "email_draft",
            {"course_code": "DS202", "topic": "Slide 14 bias-variance", "action": "save_draft"},
            run_id="r_email",
            step=1,
        )
        assert out.status == "executed"
        assert out.risk_tier == RiskTier.REVERSIBLE
        assert out.undoable is True
        data = out.llm_payload["data"]
        eml_path = Path(data["eml_path"])
        assert eml_path.is_file()
        assert "X-Unsent: 1" in eml_path.read_text(encoding="utf-8")
        assert data["recipient"] == "ta-ds202@uni.edu"
        assert mem.get_email(data["email_id"]) is not None

        # Undo deletes both DB row and .eml file
        ok, _msg = policy.undo(out.audit_id)
        assert ok is True
        assert mem.get_email(data["email_id"]) is None
        assert not eml_path.exists()

        # open_outlook -> CONFIRM (queued for approval, launches only after approve)
        out_open = policy.execute_or_queue(
            "email_draft",
            {"course_code": "DS202", "topic": "Slide 14 bias-variance", "action": "open_outlook"},
            run_id="r_email",
            step=2,
        )
        assert out_open.status == "pending_approval"
        assert out_open.risk_tier == RiskTier.CONFIRM
        assert launched == []

        approved = policy.approve(out_open.approval["id"])  # type: ignore[index]
        assert approved.status == "executed"
        assert len(launched) == 1
    finally:
        mem.close()


# ---------------------------------------------------------------------------
# 6. screen_snip_analyze (valid PNG + missing-image error gracefully)
# ---------------------------------------------------------------------------
def test_screen_snip_analyze_valid_png_and_missing_image(tmp_path: Path) -> None:
    mem = MemoryStore(tmp_path / "snip.db", enable_vec=False)
    try:
        provider = _MockCloudProvider("The slide shows E[(y - f_hat)^2] = Bias^2 + Variance + sigma^2.")
        specs = build_capture_tools(mem, provider, emails_dir=tmp_path / "emails")
        snip_spec = next(s for s in specs if s.name == "screen_snip_analyze")
        assert snip_spec.risk_tier == RiskTier.READ
        assert snip_spec.badge_key == "snip"

        # Missing image -> graceful error
        err_res = snip_spec.handler({"question": "Explain this"})
        assert err_res.ok is False
        assert err_res.error == "missing_image"

        not_found = snip_spec.handler({"image_path": str(tmp_path / "does_not_exist.png")})
        assert not_found.ok is False
        assert not_found.error == "image_not_found"

        # Valid PNG -> sends image bytes to multimodal provider
        png_path = _make_tiny_png(tmp_path / "snip.png")
        ok_res = snip_spec.handler({"question": "Explain this equation", "image_path": str(png_path)})
        assert ok_res.ok is True
        assert "Bias^2" in ok_res.data["explanation"]
        assert len(provider.seen_messages) == 1
        assert len(provider.seen_messages[0].images) == 1
        assert provider.seen_messages[0].images[0][1] == "image/png"
    finally:
        mem.close()
