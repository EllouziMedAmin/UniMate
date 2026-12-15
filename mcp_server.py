"""UniMate FastMCP server exposing course search, deadlines, and lecture transcripts.

Supports ``stdio`` (default) and ``streamable-http`` on ``127.0.0.1:8766``.
"""

from __future__ import annotations

import argparse
from typing import Any

from core.config import load_config
from core.memory import MemoryStore
from core.retrieval import hybrid_search


def create_unimate_mcp_server(memory: MemoryStore | None = None, *, host: str = "127.0.0.1", port: int = 8766) -> Any:
    """Build and return the configured MCP server instance (supports both mcp 2.x MCPServer and mcp 1.x FastMCP)."""
    try:
        from mcp.server.mcpserver import MCPServer  # type: ignore[import-untyped]

        mcp = MCPServer("UniMate")
        mcp._unimate_host = host  # type: ignore[attr-defined]
        mcp._unimate_port = port  # type: ignore[attr-defined]
    except ModuleNotFoundError:
        from mcp.server.fastmcp import FastMCP  # type: ignore[import-untyped]

        mcp = FastMCP("UniMate", host=host, port=port)

    cfg = load_config()
    store = memory if memory is not None else MemoryStore(cfg.db_path)

    @mcp.tool()
    def unimate_course_search(query: str, course_code: str = "", limit: int = 5) -> dict[str, Any]:
        """Search indexed Moodle slides, documents, notes, and lectures via Hybrid FTS5 + sqlite-vec RRF."""
        hits = hybrid_search(store, query, course_code=course_code, limit=limit, config=cfg)
        return {
            "count": len(hits),
            "hits": [
                {
                    "citation": h["citation"],
                    "course_code": h["course_code"],
                    "title": h["title"],
                    "locator": h["locator"],
                    "score": h.get("rrf_score", 0.0),
                    "search_mode": h.get("search_mode", "fts5"),
                    "content": h["content"][:1200],
                }
                for h in hits
            ],
        }

    @mcp.tool()
    def unimate_list_deadlines(course_code: str = "", include_done: bool = False) -> dict[str, Any]:
        """List upcoming course assignments and deadlines stored in UniMate."""
        rows = store.list_deadlines(course_code=course_code, include_done=include_done)
        return {"count": len(rows), "deadlines": rows}

    @mcp.tool()
    def unimate_get_lecture_transcript(lecture_id: str = "", course_code: str = "") -> dict[str, Any]:
        """Fetch a recorded lecture's transcript and summary by lecture_id or latest for a course."""
        lec = store.get_lecture(lecture_id) if lecture_id.strip() else None
        if lec is None:
            lecs = store.list_lectures(course_code=course_code, limit=1)
            lec = lecs[0] if lecs else None
        if lec is None:
            return {"found": False, "error": "No matching lecture transcript found."}
        return {
            "found": True,
            "id": lec["id"],
            "course_code": lec["course_code"],
            "title": lec["title"],
            "started_at": lec["started_at"],
            "duration_s": lec.get("duration_s", 0),
            "summary_md": lec.get("summary_md", ""),
            "transcript_md": lec.get("transcript_md", ""),
        }

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Run UniMate FastMCP server.")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP transport mode (default: stdio).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for streamable-http.")
    parser.add_argument("--port", type=int, default=8766, help="Bind port for streamable-http.")
    args = parser.parse_args()

    server = create_unimate_mcp_server(host=args.host, port=args.port)
    if args.transport == "streamable-http" and hasattr(server, "_unimate_host"):
        server.run(transport=args.transport, host=args.host, port=args.port)
    else:
        server.run(transport=args.transport)


if __name__ == "__main__":
    main()
