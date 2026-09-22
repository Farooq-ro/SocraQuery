"""Reusable semantic document-context service for SocraQuery.

Sits between the Python document/layout representation and AI subsystems that
need relevant document content.  This module does not modify preprocessing
pipelines or downstream engines.

Typical usage::

    context = build_semantic_context("document.pdf")
    results = context.search("Types of Digital Data", top_k=5)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from math import sqrt
from pathlib import Path
import re
from typing import Any, Callable, Iterable, Mapping, Sequence

from headingdirectory import detect_headings
from llm import DEFAULT_EMBEDDING_MODEL, embed
from pdfprocess import extract_document_layout

# qwen3-embedding:0.6b supports long contexts (32K tokens).  Keep chunks
# conservative for local batching and predictable latency.
DEFAULT_MAX_CHUNK_CHARS = 6000
DEFAULT_SPLIT_OVERLAP_CHARS = 200
DEFAULT_EMBED_BATCH_SIZE = 16
EMBEDDINGS_ARTIFACT_VERSION = 1


@dataclass(frozen=True)
class SemanticChunk:
    """One document-aware text chunk with traceable source metadata."""

    chunk_id: str
    text: str
    page_start: int
    page_end: int
    document_start_order: int
    document_end_order: int
    block_ids: tuple[str, ...]
    line_ids: tuple[str, ...] = ()
    heading_id: str | None = None
    heading_text: str | None = None
    enriched_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "document_start_order": self.document_start_order,
            "document_end_order": self.document_end_order,
            "block_ids": list(self.block_ids),
            "line_ids": list(self.line_ids),
            "heading_id": self.heading_id,
            "heading_text": self.heading_text,
            "enriched_text": self.enriched_text or self.text,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SemanticChunk:
        return cls(
            chunk_id=str(data["chunk_id"]),
            text=str(data["text"]),
            page_start=int(data["page_start"]),
            page_end=int(data["page_end"]),
            document_start_order=int(data["document_start_order"]),
            document_end_order=int(data["document_end_order"]),
            block_ids=tuple(data.get("block_ids") or ()),
            line_ids=tuple(data.get("line_ids") or ()),
            heading_id=data.get("heading_id"),
            heading_text=data.get("heading_text"),
            enriched_text=str(data.get("enriched_text") or data.get("text") or ""),
        )


@dataclass(frozen=True)
class SearchResult:
    """One retrieval hit with similarity and preserved source metadata."""

    chunk_id: str
    text: str
    similarity_score: float
    page_start: int
    page_end: int
    document_start_order: int
    document_end_order: int
    block_ids: tuple[str, ...]
    line_ids: tuple[str, ...] = ()
    heading_id: str | None = None
    heading_text: str | None = None

    @classmethod
    def from_chunk(cls, chunk: SemanticChunk, similarity_score: float) -> SearchResult:
        return cls(
            chunk_id=chunk.chunk_id,
            text=chunk.text,
            similarity_score=similarity_score,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            document_start_order=chunk.document_start_order,
            document_end_order=chunk.document_end_order,
            block_ids=chunk.block_ids,
            line_ids=chunk.line_ids,
            heading_id=chunk.heading_id,
            heading_text=chunk.heading_text,
        )

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "similarity_score": self.similarity_score,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "document_start_order": self.document_start_order,
            "document_end_order": self.document_end_order,
            "block_ids": list(self.block_ids),
            "line_ids": list(self.line_ids),
            "heading_id": self.heading_id,
            "heading_text": self.heading_text,
        }
        return payload


@dataclass
class IndexedChunk:
    """Chunk plus optional embedding.  Chunks without embeddings are retained."""

    chunk: SemanticChunk
    embedding: list[float] | None = None
    embedding_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk": self.chunk.to_dict(),
            "embedding": self.embedding,
            "embedding_error": self.embedding_error,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> IndexedChunk:
        return cls(
            chunk=SemanticChunk.from_dict(data["chunk"]),
            embedding=data.get("embedding"),
            embedding_error=data.get("embedding_error"),
        )


class SemanticIndex:
    """In-memory chunk + embedding store.  All chunks remain available."""

    def __init__(self, entries: Iterable[IndexedChunk] | None = None):
        self._entries: list[IndexedChunk] = list(entries or [])
        self._by_id: dict[str, IndexedChunk] = {
            entry.chunk.chunk_id: entry for entry in self._entries
        }

    def add(self, entry: IndexedChunk) -> None:
        if entry.chunk.chunk_id in self._by_id:
            raise ValueError(f"Duplicate chunk_id: {entry.chunk.chunk_id}")
        self._entries.append(entry)
        self._by_id[entry.chunk.chunk_id] = entry

    def all_chunks(self) -> list[SemanticChunk]:
        return [entry.chunk for entry in self._entries]

    def all_entries(self) -> list[IndexedChunk]:
        return list(self._entries)

    def get(self, chunk_id: str) -> IndexedChunk | None:
        return self._by_id.get(chunk_id)

    def embedded_entries(self) -> list[IndexedChunk]:
        return [entry for entry in self._entries if entry.embedding is not None]

    def failed_embeddings(self) -> list[IndexedChunk]:
        return [entry for entry in self._entries if entry.embedding_error]

    def to_dict(
        self,
        *,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        version: int = EMBEDDINGS_ARTIFACT_VERSION,
    ) -> dict[str, Any]:
        return {
            "version": version,
            "embedding_model": embedding_model,
            "entries": [entry.to_dict() for entry in self._entries],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SemanticIndex:
        entries = [
            IndexedChunk.from_dict(item)
            for item in (data.get("entries") or [])
        ]
        return cls(entries)

    def save_to_file(self, path: str | Path, *, embedding_model: str = DEFAULT_EMBEDDING_MODEL) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            json.dump(
                self.to_dict(embedding_model=embedding_model),
                handle,
                ensure_ascii=False,
            )

    @classmethod
    def load_from_file(cls, path: str | Path) -> SemanticIndex:
        with Path(path).open(encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))


class SemanticContext:
    """Semantic retrieval service over one document."""

    def __init__(
        self,
        index: SemanticIndex,
        *,
        embed_fn: Callable[[str | list[str]], list[list[float]]] = embed,
        query_cache: dict[str, list[float]] | None = None,
    ):
        self.index = index
        self._embed = embed_fn
        self._query_cache = query_cache if query_cache is not None else {}

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        """Return the top-k chunks ranked by cosine similarity."""

        if top_k <= 0:
            return []

        query_vector = self._embed_query(query)
        ranked: list[tuple[float, SemanticChunk]] = []

        for entry in self.index.embedded_entries():
            score = cosine_similarity(query_vector, entry.embedding)
            ranked.append((score, entry.chunk))

        ranked.sort(key=lambda item: (-item[0], item[1].document_start_order, item[1].chunk_id))
        return [
            SearchResult.from_chunk(chunk, score)
            for score, chunk in ranked[:top_k]
        ]

    def search_lexical(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        """Rank persisted chunk text by token overlap. No embedding call."""

        if top_k <= 0:
            return []

        query_tokens = {
            token
            for token in re.findall(r"[a-z0-9]+", str(query or "").lower())
            if len(token) > 1
        }
        if not query_tokens:
            return []

        ranked: list[tuple[float, SemanticChunk]] = []
        for chunk in self.index.all_chunks():
            chunk_tokens = {
                token
                for token in re.findall(r"[a-z0-9]+", str(chunk.text or "").lower())
                if len(token) > 1
            }
            if not chunk_tokens:
                continue
            overlap = query_tokens & chunk_tokens
            if not overlap:
                continue
            score = len(overlap) / len(query_tokens)
            ranked.append((score, chunk))

        ranked.sort(key=lambda item: (-item[0], item[1].document_start_order, item[1].chunk_id))
        return [
            SearchResult.from_chunk(chunk, score)
            for score, chunk in ranked[:top_k]
        ]

    def search_in_document_order(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        """Return top-k relevant chunks sorted by original document order."""

        results = self.search(query, top_k=top_k)
        return sorted(
            results,
            key=lambda item: (item.document_start_order, item.chunk_id),
        )

    def search_by_heading(self, heading_text: str, *, top_k: int = 5) -> list[SearchResult]:
        """Retrieve content semantically related to a canonical heading label."""

        return self.search(heading_text, top_k=top_k)

    def all_chunks(self) -> list[SemanticChunk]:
        return self.index.all_chunks()

    def chunks_for_block_range(
        self,
        blocks: Sequence[Mapping[str, Any]],
        *,
        start_block_id: str,
        end_block_id: str,
    ) -> list[SemanticChunk]:
        """Return indexed chunks whose block spans overlap a block range."""

        block_ids = block_ids_for_range(blocks, start_block_id, end_block_id)
        if not block_ids:
            return []

        selected = set(block_ids)
        matched = [
            chunk
            for chunk in self.all_chunks()
            if selected.intersection(chunk.block_ids)
        ]
        return sorted(
            matched,
            key=lambda item: (item.document_start_order, item.chunk_id),
        )

    def _embed_query(self, query: str) -> list[float]:
        normalized = query.strip()
        if not normalized:
            raise ValueError("query must be a non-empty string")

        cached = self._query_cache.get(normalized)
        if cached is not None:
            return cached

        vector = self._embed(normalized)[0]
        self._query_cache[normalized] = vector
        return vector

    def to_dict(
        self,
        *,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        version: int = EMBEDDINGS_ARTIFACT_VERSION,
    ) -> dict[str, Any]:
        return self.index.to_dict(embedding_model=embedding_model, version=version)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        embed_fn: Callable[[str | list[str]], list[list[float]]] = embed,
        query_cache: dict[str, list[float]] | None = None,
    ) -> SemanticContext:
        return cls(
            SemanticIndex.from_dict(data),
            embed_fn=embed_fn,
            query_cache=query_cache,
        )

    def save_to_file(self, path: str | Path, *, embedding_model: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.index.save_to_file(path, embedding_model=embedding_model)

    @classmethod
    def load_from_file(
        cls,
        path: str | Path,
        *,
        embed_fn: Callable[[str | list[str]], list[list[float]]] = embed,
        query_cache: dict[str, list[float]] | None = None,
    ) -> SemanticContext:
        index = SemanticIndex.load_from_file(path)
        return cls(index, embed_fn=embed_fn, query_cache=query_cache)


def block_ids_for_range(
    blocks: Sequence[Mapping[str, Any]],
    start_block_id: str,
    end_block_id: str,
) -> list[str]:
    """Return ordered block ids from ``start_block_id`` through ``end_block_id``."""

    indexes = {str(block["id"]): index for index, block in enumerate(blocks)}
    if start_block_id not in indexes or end_block_id not in indexes:
        return []

    start = indexes[start_block_id]
    end = indexes[end_block_id]
    if start > end:
        start, end = end, start
    return [str(blocks[index]["id"]) for index in range(start, end + 1)]


def join_blocks_by_range(
    blocks: Sequence[Mapping[str, Any]],
    *,
    start_block_id: str,
    end_block_id: str,
) -> str:
    """Join raw block text for an exact source range."""

    block_ids = block_ids_for_range(blocks, start_block_id, end_block_id)
    if not block_ids:
        return ""

    by_id = {str(block["id"]): block for block in blocks}
    parts: list[str] = []
    for block_id in block_ids:
        text = str(by_id[block_id].get("text", "")).strip()
        if text:
            parts.append(text)
    return "\n\n".join(parts)


def join_semantic_chunks(chunks: Sequence[SemanticChunk]) -> str:
    """Join pre-indexed semantic chunk text in document order."""

    return "\n\n".join(
        chunk.text.strip()
        for chunk in chunks
        if chunk.text.strip()
    )


def build_document_chunks(
    layout: Mapping[str, Any],
    headings: Sequence[Mapping[str, Any]] | None = None,
    *,
    max_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    overlap_chars: int = DEFAULT_SPLIT_OVERLAP_CHARS,
    min_heading_score: int = 5,
) -> list[SemanticChunk]:
    """Create document-aware chunks from layout blocks and optional headings."""

    from global_chunker import GlobalContextChunker

    blocks = sorted(layout.get("blocks") or [], key=lambda item: item["order"])
    if not blocks:
        return []

    lines_by_block = _lines_by_block(layout.get("lines") or [])
    boundary_headings = [
        heading for heading in (headings or [])
        if heading.get("score", 0) >= min_heading_score
    ]
    max_tokens = max(64, max_chars // 4)
    overlap_tokens = max(0, overlap_chars // 4)
    chunker = GlobalContextChunker(max_tokens=max_tokens, overlap_tokens=overlap_tokens)
    context_chunks = chunker.chunk_blocks(blocks, boundary_headings)

    chunks: list[SemanticChunk] = []
    for context_chunk in context_chunks:
        payload = context_chunk.to_semantic_payload()
        block_slice = [
            block
            for block in blocks
            if str(block.get("id")) in set(payload["block_ids"])
        ]
        line_ids = _line_ids_for_blocks(block_slice, lines_by_block) if block_slice else ()
        chunks.append(SemanticChunk(
            chunk_id=payload["chunk_id"],
            text=payload["text"],
            page_start=payload["page_start"],
            page_end=payload["page_end"],
            document_start_order=payload["document_start_order"],
            document_end_order=payload["document_end_order"],
            block_ids=tuple(payload["block_ids"]),
            line_ids=line_ids,
            heading_id=payload.get("heading_id"),
            heading_text=payload.get("heading_text"),
            enriched_text=payload.get("enriched_text") or payload["text"],
        ))
    return chunks


def index_chunks(
    chunks: Sequence[SemanticChunk],
    *,
    embed_fn: Callable[[str | list[str]], list[list[float]]] = embed,
    batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
    embedding_cache: dict[str, list[float]] | None = None,
) -> SemanticIndex:
    """Embed chunks and build an in-memory semantic index.

    Chunks that fail embedding are preserved in the index with ``embedding_error``
  set.  They are excluded from similarity search but never deleted.
    """

    cache = embedding_cache if embedding_cache is not None else {}
    index = SemanticIndex()
    pending: list[SemanticChunk] = []

    def flush_pending() -> None:
        nonlocal pending
        if not pending:
            return

        texts = [chunk.enriched_text or chunk.text for chunk in pending]
        try:
            vectors = embed_fn(texts)
        except Exception as exc:
            message = str(exc)
            for chunk in pending:
                cached = cache.get(chunk.chunk_id)
                if cached is not None:
                    index.add(IndexedChunk(chunk=chunk, embedding=cached))
                else:
                    index.add(IndexedChunk(chunk=chunk, embedding_error=message))
        else:
            for chunk, vector in zip(pending, vectors):
                cache[chunk.chunk_id] = vector
                index.add(IndexedChunk(chunk=chunk, embedding=vector))
        pending = []

    for chunk in chunks:
        cached = cache.get(chunk.chunk_id)
        if cached is not None:
            index.add(IndexedChunk(chunk=chunk, embedding=cached))
            continue
        pending.append(chunk)
        if len(pending) >= batch_size:
            flush_pending()

    flush_pending()
    return index


def build_embeddings_artifact(
    layout: Mapping[str, Any],
    headings: Sequence[Mapping[str, Any]],
    *,
    max_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    overlap_chars: int = DEFAULT_SPLIT_OVERLAP_CHARS,
    min_heading_score: int = 5,
    embed_fn: Callable[[str | list[str]], list[list[float]]] = embed,
    batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> dict[str, Any]:
    """Chunk, batch-embed, and return a serializable embeddings artifact."""

    chunks = build_document_chunks(
        layout,
        headings,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
        min_heading_score=min_heading_score,
    )
    index = index_chunks(
        chunks,
        embed_fn=embed_fn,
        batch_size=batch_size,
    )
    return index.to_dict(embedding_model=embedding_model)


def build_semantic_context(
    document: str | Path | Mapping[str, Any],
    *,
    headings: Sequence[Mapping[str, Any]] | None = None,
    embed_chunks: bool = True,
    max_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    overlap_chars: int = DEFAULT_SPLIT_OVERLAP_CHARS,
    min_heading_score: int = 5,
    embed_fn: Callable[[str | list[str]], list[list[float]]] = embed,
    batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
) -> SemanticContext:
    """Build a semantic-context service for one document."""

    layout, resolved_headings = _resolve_document_input(document, headings=headings)
    chunks = build_document_chunks(
        layout,
        resolved_headings,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
        min_heading_score=min_heading_score,
    )

    if embed_chunks:
        index = index_chunks(
            chunks,
            embed_fn=embed_fn,
            batch_size=batch_size,
        )
    else:
        index = SemanticIndex(IndexedChunk(chunk=chunk) for chunk in chunks)

    return SemanticContext(index, embed_fn=embed_fn)


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Cosine similarity for equal-length vectors."""

    if len(left) != len(right) or not left:
        return 0.0

    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for l_value, r_value in zip(left, right):
        dot += l_value * r_value
        left_norm += l_value * l_value
        right_norm += r_value * r_value

    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (sqrt(left_norm) * sqrt(right_norm))


def _resolve_document_input(
    document: str | Path | Mapping[str, Any],
    *,
    headings: Sequence[Mapping[str, Any]] | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if isinstance(document, Mapping):
        layout = dict(document)
        if headings is None:
            return layout, []
        return layout, list(headings)

    pdf_path = Path(document)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    layout = extract_document_layout(pdf_path)
    resolved_headings = list(headings) if headings is not None else detect_headings(pdf_path, layout)
    return layout, resolved_headings


def _lines_by_block(lines: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for line in lines:
        grouped.setdefault(line["block_id"], []).append(dict(line))
    for block_lines in grouped.values():
        block_lines.sort(key=lambda item: item["order"])
    return grouped


def _line_ids_for_blocks(
    blocks: Sequence[Mapping[str, Any]],
    lines_by_block: Mapping[str, Sequence[Mapping[str, Any]]],
) -> tuple[str, ...]:
    line_ids: list[str] = []
    for block in blocks:
        for line in lines_by_block.get(block["id"], ()):
            line_ids.append(line["id"])
    return tuple(line_ids)


def _heading_regions(
    blocks: Sequence[Mapping[str, Any]],
    headings: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Map heading starts to block order for section boundaries."""

    block_order = {block["id"]: block["order"] for block in blocks}
    regions: list[dict[str, Any]] = []

    for heading in sorted(headings, key=lambda item: item["index"]):
        block_id = heading.get("block_id")
        if block_id not in block_order:
            continue
        regions.append({
            "order": block_order[block_id],
            "heading_id": heading.get("id"),
            "heading_text": heading.get("text"),
        })

    return regions


def _blocks_to_sections(
    blocks: Sequence[Mapping[str, Any]],
    heading_regions: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Split blocks into heading-bounded sections."""

    if not heading_regions:
        return [{
            "heading_id": None,
            "heading_text": None,
            "blocks": list(blocks),
        }]

    sections: list[dict[str, Any]] = []
    order_to_region = {region["order"]: region for region in heading_regions}
    heading_orders = sorted(order_to_region)

    first_heading_order = heading_orders[0]
    preamble = [block for block in blocks if block["order"] < first_heading_order]
    if preamble:
        sections.append({
            "heading_id": None,
            "heading_text": None,
            "blocks": preamble,
        })

    for index, start_order in enumerate(heading_orders):
        end_order = (
            heading_orders[index + 1]
            if index + 1 < len(heading_orders)
            else None
        )
        region = order_to_region[start_order]
        section_blocks = [
            block for block in blocks
            if block["order"] >= start_order
            and (end_order is None or block["order"] < end_order)
        ]
        if section_blocks:
            sections.append({
                "heading_id": region.get("heading_id"),
                "heading_text": region.get("heading_text"),
                "blocks": section_blocks,
            })

    if not sections:
        return [{
            "heading_id": None,
            "heading_text": None,
            "blocks": list(blocks),
        }]

    return sections


def _chunk_section_text(
    section: Mapping[str, Any],
    lines_by_block: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    max_chars: int,
    overlap_chars: int,
) -> list[tuple[str, list[dict[str, Any]]]]:
    blocks = list(section["blocks"])
    if not blocks:
        return []

    parts: list[str] = []
    heading_text = section.get("heading_text")
    if heading_text:
        parts.append(str(heading_text).strip())

    for block in blocks:
        text = str(block.get("text", "")).strip()
        if text:
            parts.append(text)

    full_text = "\n\n".join(parts).strip()
    if not full_text:
        return []

    if len(full_text) <= max_chars:
        return [(full_text, blocks)]

    return _split_blocks_by_size(
        blocks,
        lines_by_block,
        heading_text=heading_text,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )


def _split_blocks_by_size(
    blocks: Sequence[Mapping[str, Any]],
    lines_by_block: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    heading_text: str | None,
    max_chars: int,
    overlap_chars: int,
) -> list[tuple[str, list[dict[str, Any]]]]:
    """Split an oversized section across block boundaries with optional overlap."""

    pieces: list[tuple[str, list[dict[str, Any]]]] = []
    current_blocks: list[dict[str, Any]] = []
    current_parts: list[str] = []

    if heading_text:
        current_parts.append(str(heading_text).strip())

    def flush() -> None:
        nonlocal current_blocks, current_parts
        if not current_blocks:
            return
        text = "\n\n".join(part for part in current_parts if part).strip()
        if text:
            pieces.append((text, list(current_blocks)))
        current_blocks = []
        current_parts = [str(heading_text).strip()] if heading_text else []

    for block in blocks:
        block_text = str(block.get("text", "")).strip()
        candidate_parts = current_parts + ([block_text] if block_text else [])
        candidate_text = "\n\n".join(part for part in candidate_parts if part).strip()

        if current_blocks and len(candidate_text) > max_chars:
            flush()
            if heading_text:
                current_parts = [str(heading_text).strip()]
            else:
                current_parts = []
            if block_text:
                current_parts.append(block_text)
            current_blocks = [dict(block)]
            continue

        current_blocks.append(dict(block))
        if block_text:
            current_parts.append(block_text)

    flush()

    if len(pieces) <= 1 or overlap_chars <= 0:
        return pieces

    overlapped: list[tuple[str, list[dict[str, Any]]]] = [pieces[0]]
    for index in range(1, len(pieces)):
        prev_text, prev_blocks = pieces[index - 1]
        text, block_slice = pieces[index]
        prefix = prev_text[-overlap_chars:].strip()
        if prefix and not text.startswith(prefix):
            text = f"{prefix}\n\n{text}".strip()
            merged_blocks = list(prev_blocks[-1:]) + block_slice
            block_slice = merged_blocks
        overlapped.append((text, block_slice))
    return overlapped


DEFAULT_DOCUMENT_CONTEXT_LABEL = "DOCUMENT CONTEXT"


def format_llm_document_context(
    results: Sequence[SearchResult],
    *,
    label: str = DEFAULT_DOCUMENT_CONTEXT_LABEL,
    separator: str = "\n\n---\n\n",
) -> str:
    """Convert retrieved chunks into a labeled prompt section for generation."""

    if not results:
        return f"{label}\n--------------\n(no document context retrieved)"

    sections: list[str] = []
    for result in results:
        metadata_parts = [f"chunk: {result.chunk_id}"]
        if result.heading_text:
            metadata_parts.append(f"heading: {result.heading_text}")
        metadata_parts.append(f"pages: {result.page_start}-{result.page_end}")
        if result.block_ids:
            metadata_parts.append(f"blocks: {', '.join(result.block_ids)}")
        if result.line_ids:
            metadata_parts.append(f"lines: {', '.join(result.line_ids)}")
        metadata_parts.append(
            f"order: {result.document_start_order}-{result.document_end_order}"
        )
        sections.append(
            f"[{'; '.join(metadata_parts)}]\n{result.text.strip()}"
        )

    body = separator.join(sections)
    return f"{label}\n--------------\n{body}"


class DocumentSemanticSession:
    """Build and reuse one SemanticContext per source document."""

    def __init__(self) -> None:
        self._context: SemanticContext | None = None
        self._source_key: str | None = None
        self._embedding_cache: dict[str, list[float]] = {}
        self._query_cache: dict[str, list[float]] = {}

    @property
    def available(self) -> bool:
        return self._context is not None

    def get_context(self) -> SemanticContext | None:
        return self._context

    def attach(self, context: SemanticContext, *, source_key: str) -> None:
        self._context = context
        self._source_key = source_key

    def clear(self) -> None:
        self._context = None
        self._source_key = None

    def load_from_file(
        self,
        path: str | Path,
        *,
        embed_fn: Callable[[str | list[str]], list[list[float]]] = embed,
    ) -> SemanticContext:
        context = SemanticContext.load_from_file(path, embed_fn=embed_fn)
        self.attach(context, source_key=str(Path(path).resolve()))
        return context

    def get_or_build(
        self,
        document: str | Path | Mapping[str, Any],
        *,
        headings: Sequence[Mapping[str, Any]] | None = None,
        embed_fn: Callable[[str | list[str]], list[list[float]]] = embed,
        max_chars: int = DEFAULT_MAX_CHUNK_CHARS,
        overlap_chars: int = DEFAULT_SPLIT_OVERLAP_CHARS,
        min_heading_score: int = 5,
        batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
    ) -> SemanticContext:
        source_key = self._resolve_source_key(document)
        if self._context is not None and self._source_key == source_key:
            return self._context

        layout, resolved_headings = _resolve_document_input(document, headings=headings)
        chunks = build_document_chunks(
            layout,
            resolved_headings,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
            min_heading_score=min_heading_score,
        )
        index = index_chunks(
            chunks,
            embed_fn=embed_fn,
            batch_size=batch_size,
            embedding_cache=self._embedding_cache,
        )
        self._context = SemanticContext(
            index,
            embed_fn=embed_fn,
            query_cache=self._query_cache,
        )
        self._source_key = source_key
        return self._context

    @staticmethod
    def _resolve_source_key(document: str | Path | Mapping[str, Any]) -> str:
        if isinstance(document, Mapping):
            blocks = document.get("blocks") or []
            if blocks:
                first = blocks[0].get("id", "layout")
                last = blocks[-1].get("id", "layout")
                return f"layout:{first}:{last}:{len(blocks)}"
            return "layout:empty"

        pdf_path = Path(document)
        return str(pdf_path.resolve())
