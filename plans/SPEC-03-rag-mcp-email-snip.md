# SPEC-03: Docling + Hybrid `sqlite-vec` RAG, MCP Hub, API-Key Email & Screen Snip

**Track:** C (Engineer 3)  
**Context:** Students upload `.pptx`, `.docx`, and complex PDFs on Moodle, ask conceptual questions beyond keyword FTS5, need GitHub/Zotero-arXiv/Obsidian workflows via MCP, and need grounded Outlook email drafting + screen-snip Q&A without org Work IQ MCP consent.  
**References:** `PRD.md` §2.4–2.5 & §4–5, `MVP.md` §3 & §6–7, `core/moodle.py`, `core/memory.py`, `ui/states.py`.

---

## 1. Behavior (Given / When / Then)

### Happy Paths
- **HP-1 (Docling Extraction + Fast PyMuPDF Fallback):** Given a `.pdf`, `.pptx`, or `.docx` downloaded in `core/moodle.py`, when `core/retrieval.py` extracts pages/slides, then `.pptx`/`.docx`/complex-layout PDFs parse via `docling.document_converter.DocumentConverter` preserving slide/page locators (`Slide N`, `Page N`) while simple text PDFs can fast-path through `extract_document_pages`.
- **HP-2 (Hybrid FTS5 + `sqlite-vec` RRF Search):** Given indexed `chunks`, when `course_search` queries a concept, then `core/retrieval.py` combines `chunks_fts` BM25 rank and `chunks_vec` (`vec0` cosine distance) via Reciprocal Rank Fusion (`score = 1/(60+r_fts) + 1/(60+r_vec)`), returning `[Course · Title · Locator]` citations.
- **HP-3 (MCP Hub via `ClientSessionGroup`):** Given `data/mcp_servers.json` enabling **GitHub** (`stdio`), **Zotero/arXiv** (`stdio`), and **Obsidian/Filesystem** (`stdio`), when `MCPManager` starts, then `mcp.ClientSessionGroup(component_name_hook=...)` registers tools into `ToolRegistry` scoped per subgraph (`github.*` -> Assignment, `arxiv.*`/`zotero.*` -> Assignment, `obsidian.*` -> Lecture), with mutating tools wrapped as `RiskTier.CONFIRM` or `REVERSIBLE`.
- **HP-4 (Memory-Backed Outlook `email_draft` via Cloud LLM API Key):** Given a request like *"email my DS202 TA about Slide 14 bias-variance"*, when `email_draft` runs, then it gathers `courses.ta_email`/`professor`, `deadlines`, `moodle_get_announcements`, and `course_search` citations from `MemoryStore`, drafts subject/body via the configured **cloud LLM API key** (`DynamicFallbackProvider` — zero local SLM/LLM weights loaded), saves to SQLite `emails` (`REVERSIBLE` with Undo), and on `CONFIRM` (or user click) writes a `.eml` draft / launches local Outlook via `mailto:`.
- **HP-5 (Screen Snip `screen_snip_analyze`):** Given a user-selected screen region (Qt screenshot PNG bytes), when `screen_snip_analyze` runs, then it sends the image + prompt to the multimodal LLM (`GeminiProvider`/`OpenAICompatProvider`) and returns a grounded explanation/transcript.

### Edge Cases & Failure States
- **EC-1 (`sqlite-vec` or Embedding Key Unavailable):** If `sqlite_vec` fails to load or embeddings are offline, `core/retrieval.py` logs a warning and falls back seamlessly to FTS5 BM25 search without failing `course_search`.
- **EC-2 (MCP Server Disconnected / Missing Binary):** If `npx`/`uvx` or a PAT is missing for one MCP server in `data/mcp_servers.json`, `MCPManager` marks that server `unavailable` in status and continues booting remaining servers and local tools cleanly.
- **EC-3 (Work IQ Outlook Mail Org Block & Zero Local SLM):** No attempt is made to force org Work IQ Agent 365 auth, and no on-device SLM/LLM is loaded; `email_draft` runs strictly through the configured cloud API key (`DynamicFallbackProvider`) + `MemoryStore` + `.eml`/`mailto:`.
- **FS-1 (Docling Timeout / Corrupt File):** Corrupt or >50 MB files fail gracefully on that file (`failed += 1`) without aborting the rest of `moodle_sync`.

---

## 2. API / Tool Contracts

- **`core/retrieval.py`:**
  - `extract_pages_smart(file_path, *, filename="") -> tuple[list[tuple[str, str]], int]`
  - `hybrid_search(memory, query: str, *, course_code: str = "", limit: int = 5) -> list[dict]`
- **`core/mcp_client.py`:**
  - `MCPManager.load_config(path: Path) -> None`
  - `MCPManager.start() -> dict[str, str]` (server -> `"connected" | "disabled" | "error: ..."`)
  - `MCPManager.build_tool_specs(server_filter: set[str] | None = None) -> list[ToolSpec]`
- **`mcp_server.py` (`FastMCP`):** Exposes `unimate_course_search`, `unimate_list_deadlines`, `unimate_get_lecture_transcript` over `stdio` or `streamable-http` (`127.0.0.1:8766`).
- **`tools/capture_tools.py`:**
  - `email_draft(course_code, topic, recipient?, action="save_draft"|"open_outlook")` — `REVERSIBLE` for saving draft (`undo_handler` deletes `emails` row + `.eml`); `CONFIRM` when opening/sending externally.
  - `screen_snip_analyze(question="", image_path?)` — `READ` (`badge_key="snip"`).

---

## 3. Data Changes (`core/memory.py` + `data/mcp_servers.json`)

```sql
-- Loaded only when sqlite_vec is available:
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(
    chunk_id INTEGER PRIMARY KEY,
    embedding float[768] distance_metric=cosine
);
```
- Extend `MemoryStore.delete_note` / `replace_source_chunks` / `delete_lecture` to delete matching `chunks_vec` rows cleanly.
- Add `MemoryStore.delete_email(email_id)` for `email_draft` 1-click Undo.
- **`data/mcp_servers.json` (git-tracked template or `mcp_servers.example.json`):** Declares `github`, `zotero_arxiv`, and `obsidian` entries with `enabled: false` by default unless env/paths exist + explicit `risk_overrides`.

---

## 4. UI States (Consumed by Track D)

- **Settings -> Integrations Card:** Displays connected vs. disabled MCP servers (`GitHub`, `Zotero/arXiv`, `Obsidian`) and Hybrid Search mode (`FTS5 + sqlite-vec` vs `FTS5-only`).
- **Snip Flow:** Selecting **Snip** from hover dock/tray dims screen for region selection -> shows `Working (Snip)` mascot state -> streams answer in Chat.
- **Email Draft Card:** Renders drafted email preview with **Undo** (`emails` delete) and **"Open in Outlook (.eml)"** button.

---

## 5. Non-Goals

- Organization Work IQ Outlook Mail MCP (`agent365.svc.cloud.microsoft`).
- Automated SMTP background email sending without Outlook client or user review.
- OCR/indexing of video/audio binary files >50 MB.

---

## 6. Acceptance Checklist

- [ ] `Docling` extracts `.docx` and `.pptx` into page/slide chunks indexed in `chunks_fts` + `chunks_vec`.
- [ ] `hybrid_search` ranks semantic matches above keyword-only misses in `tests/test_retrieval_mcp.py`, and degrades cleanly to FTS5 when `sqlite_vec` is mocked unavailable.
- [ ] `MCPManager` routes `ClientSessionGroup` calls with `component_name_hook` and enforces `RiskTier.CONFIRM` on mutating MCP tools (e.g., `github.create_pull_request`).
- [ ] `email_draft` builds a professor email using `MemoryStore` course/slide data, persists to `emails`, exports `.eml`, and supports Undo.
- [ ] `screen_snip_analyze` handles valid PNG input (and missing-image error gracefully).
