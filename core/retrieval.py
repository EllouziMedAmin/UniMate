"""Docling smart document extraction + Hybrid FTS5 / sqlite-vec RRF retrieval."""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Any, Callable, Optional

from .config import UniMateConfig
from .llm import embed_texts
from .memory import MemoryStore

log = logging.getLogger(__name__)

MAX_EXTRACT_BYTES = 50 * 1024 * 1024  # 50 MB safety cap (FS-1)
MAX_INDEX_CHARS_PER_FILE = 48_000
DEFAULT_DOCLING_TIMEOUT_S = 60.0
RRF_K = 60

_DOCLING_EXTS = {".pptx", ".docx"}
_CONVERTER_LOCK = threading.Lock()
_CONVERTER_SINGLETON: Any = None

EmbedFn = Callable[[list[str]], Optional[list[list[float]]]]


def _get_docling_converter() -> Any:
    """Lazily initialize a singleton Docling DocumentConverter."""
    global _CONVERTER_SINGLETON
    with _CONVERTER_LOCK:
        if _CONVERTER_SINGLETON is None:
            from docling.document_converter import DocumentConverter  # type: ignore[import-untyped]

            _CONVERTER_SINGLETON = DocumentConverter()
        return _CONVERTER_SINGLETON


def _extract_with_docling(
    path: Path,
    *,
    ext: str,
    max_chars: int = MAX_INDEX_CHARS_PER_FILE,
    timeout_s: float = DEFAULT_DOCLING_TIMEOUT_S,
) -> tuple[list[tuple[str, str]], int]:
    """Run Docling DocumentConverter with a timeout and preserve Slide N / Page N locators."""
    converter = _get_docling_converter()

    def _run() -> Any:
        return converter.convert(str(path))

    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="unimate-docling")
    fut = pool.submit(_run)
    try:
        result = fut.result(timeout=max(5.0, float(timeout_s)))
    except FuturesTimeoutError as exc:
        fut.cancel()
        raise TimeoutError(f"Docling timed out after {timeout_s:.0f}s on '{path.name}'.") from exc
    finally:
        pool.shutdown(wait=False)

    doc = getattr(result, "document", None)
    if doc is None:
        return [], 0

    label_prefix = "Slide" if ext == ".pptx" else "Page"
    grouped: dict[int, list[str]] = {}

    if hasattr(doc, "iterate_items"):
        for item, _level in doc.iterate_items():
            text = ""
            if hasattr(item, "export_to_markdown") and getattr(item, "label", "") == "table":
                try:
                    text = (item.export_to_markdown(doc) or "").strip()
                except Exception:
                    text = (getattr(item, "text", "") or "").strip()
            else:
                text = (getattr(item, "text", "") or "").strip()
            if not text:
                continue
            prov = getattr(item, "prov", None) or []
            page_no = int(getattr(prov[0], "page_no", 1) or 1) if prov else 1
            grouped.setdefault(page_no, []).append(text)

    pages: list[tuple[str, str]] = []
    total_chars = 0

    if grouped:
        ordered_nums = sorted(grouped.keys())
        total_pages = max(ordered_nums[-1], len(ordered_nums))
        for num in ordered_nums:
            joined = "\n".join(grouped[num]).strip()
            if not joined:
                continue
            remaining = max_chars - total_chars
            if remaining <= 0:
                break
            piece = joined[:remaining]
            pages.append((f"{label_prefix} {num}", piece))
            total_chars += len(piece)
        return pages, total_pages

    # Fallback if Docling produced markdown without per-item provenance
    md_text = ""
    if hasattr(doc, "export_to_markdown"):
        md_text = (doc.export_to_markdown() or "").strip()
    if not md_text:
        return [], 0

    chunk_size = 3000
    idx = 1
    for offset in range(0, min(len(md_text), max_chars), chunk_size):
        piece = md_text[offset : offset + chunk_size].strip()
        if piece:
            pages.append((f"{label_prefix} {idx}", piece))
            idx += 1
    return pages, max(1, len(pages))


def extract_pages_smart(
    file_path: Path | str,
    *,
    filename: str = "",
    max_chars: int = MAX_INDEX_CHARS_PER_FILE,
    force_docling: bool = False,
    docling_timeout_s: float = DEFAULT_DOCLING_TIMEOUT_S,
) -> tuple[list[tuple[str, str]], int]:
    """Extract ``[(locator, text), ...]`` and ``total_pages`` using Docling + fast PyMuPDF fallback.

    - Enforces a 50 MB size cap (FS-1).
    - Routes ``.pptx`` and ``.docx`` through Docling preserving ``Slide N`` / ``Page N`` locators.
    - Fast-paths simple text PDFs (and code/text/ipynb) through ``core.moodle.extract_document_pages``.
    - Falls back to Docling for complex/low-text PDFs (or when ``force_docling=True``).
    """
    from .moodle import extract_document_pages

    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    size_bytes = path.stat().st_size
    if size_bytes > MAX_EXTRACT_BYTES:
        raise ValueError(f"File '{path.name}' exceeds 50 MB extraction cap ({size_bytes / (1024 * 1024):.1f} MB).")

    ext = Path(filename or path.name).suffix.lower()

    # PPTX / DOCX -> Docling
    if ext in _DOCLING_EXTS or (force_docling and ext == ".pdf"):
        return _extract_with_docling(path, ext=ext, max_chars=max_chars, timeout_s=docling_timeout_s)

    # PDF -> Fast PyMuPDF first; escalate to Docling if text density looks sparse/complex
    if ext == ".pdf":
        pages, total_pages = extract_document_pages(path, filename=filename or path.name, max_chars=max_chars)
        total_chars = sum(len(text) for _, text in pages)
        avg_chars = total_chars / max(1, total_pages)
        if pages and avg_chars >= 60:
            return pages, total_pages
        try:
            docling_pages, docling_total = _extract_with_docling(
                path, ext=".pdf", max_chars=max_chars, timeout_s=docling_timeout_s
            )
            if docling_pages:
                return docling_pages, max(total_pages, docling_total)
        except Exception as exc:
            log.warning("Docling PDF fallback failed for '%s', keeping PyMuPDF result: %s", path.name, exc)
        return pages, total_pages

    # All other text/code/ipynb files -> existing fast extractor
    return extract_document_pages(path, filename=filename or path.name, max_chars=max_chars)


def index_source_with_embeddings(
    memory: MemoryStore,
    *,
    source_type: str,
    source_id: str,
    course_code: str,
    title: str,
    pages: list[tuple[str, str]],
    embed_fn: Optional[EmbedFn] = None,
    config: Optional[UniMateConfig] = None,
) -> tuple[int, int]:
    """Index pages into ``chunks`` (+ FTS5) and optionally embed into ``chunks_vec``.

    Returns ``(indexed_chunk_count, embedded_chunk_count)``.
    """
    count = memory.replace_source_chunks(
        source_type=source_type,
        source_id=source_id,
        course_code=course_code,
        title=title,
        pages=pages,
    )
    if count <= 0 or not memory.vec_enabled:
        return count, 0

    rows = memory.get_chunks_for_source(source_type, source_id)
    if not rows:
        return count, 0

    texts = [f"{r['course_code']} {r['title']} {r['locator']}\n{r['content']}" for r in rows]
    try:
        vectors = embed_fn(texts) if embed_fn is not None else embed_texts(texts, config=config)
    except Exception as exc:
        log.warning("Embedding chunks failed for %s:%s (FTS5 remains active): %s", source_type, source_id, exc)
        return count, 0

    if not vectors or len(vectors) != len(rows):
        return count, 0

    pairs = [(int(r["id"]), vec) for r, vec in zip(rows, vectors)]
    embedded = memory.upsert_chunk_embeddings(pairs)
    return count, embedded


def hybrid_search_mode(memory: MemoryStore) -> str:
    """Return UI status label for Settings -> Integrations Card."""
    return "FTS5 + sqlite-vec" if getattr(memory, "vec_enabled", False) else "FTS5-only"


def hybrid_search(
    memory: MemoryStore,
    query: str,
    *,
    course_code: str = "",
    limit: int = 5,
    embed_fn: Optional[EmbedFn] = None,
    config: Optional[UniMateConfig] = None,
) -> list[dict[str, Any]]:
    """Combine FTS5 BM25 and sqlite-vec cosine search via Reciprocal Rank Fusion (RRF).

    Score formula: ``score = 1/(60 + r_fts) + 1/(60 + r_vec)`` (1-indexed ranks).
    Degrades seamlessly to FTS5-only when ``sqlite_vec`` or embeddings are unavailable.
    """
    lim = max(1, min(20, int(limit)))
    pool_size = max(10, lim * 3)

    fts_hits = memory.search_chunks(query, course_code=course_code, limit=pool_size)

    vec_hits: list[dict[str, Any]] = []
    if getattr(memory, "vec_enabled", False) and (query or "").strip():
        try:
            q_vecs = embed_fn([query]) if embed_fn is not None else embed_texts([query], config=config)
            if q_vecs and len(q_vecs) == 1:
                vec_hits = memory.search_chunks_vec(q_vecs[0], course_code=course_code, limit=pool_size)
        except Exception as exc:
            log.warning("Hybrid vector search unavailable; falling back to FTS5: %s", exc)
            vec_hits = []

    if not vec_hits:
        out: list[dict[str, Any]] = []
        for rank, row in enumerate(fts_hits[:lim], start=1):
            item = dict(row)
            item["rrf_score"] = round(1.0 / (RRF_K + rank), 6)
            item["search_mode"] = "fts5"
            item["citation"] = f"[{item['course_code']} · {item['title']} · {item['locator']}]"
            out.append(item)
        return out

    by_id: dict[int, dict[str, Any]] = {}
    scores: dict[int, float] = {}
    sources: dict[int, set[str]] = {}

    for rank, row in enumerate(fts_hits, start=1):
        cid = int(row["id"])
        by_id.setdefault(cid, dict(row))
        scores[cid] = scores.get(cid, 0.0) + (1.0 / (RRF_K + rank))
        sources.setdefault(cid, set()).add("fts5")

    for rank, row in enumerate(vec_hits, start=1):
        cid = int(row["id"])
        by_id.setdefault(cid, dict(row))
        scores[cid] = scores.get(cid, 0.0) + (1.0 / (RRF_K + rank))
        sources.setdefault(cid, set()).add("vec")

    ranked_ids = sorted(scores.keys(), key=lambda cid: (-scores[cid], cid))
    results: list[dict[str, Any]] = []
    for cid in ranked_ids[:lim]:
        item = by_id[cid]
        item["rrf_score"] = round(scores[cid], 6)
        item["search_mode"] = "+".join(sorted(sources.get(cid, set())))
        item["citation"] = f"[{item['course_code']} · {item['title']} · {item['locator']}]"
        results.append(item)
    return results
