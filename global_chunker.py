"""Central document/text chunker with token budgets and rolling context.

All preprocessing and backend ingest paths should go through
``GlobalContextChunker`` instead of ad-hoc paragraph or character splitters.
JSON payload packing for LLM prompts stays in ``llm_payload_chunking``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

DEFAULT_MAX_TOKENS = 512
DEFAULT_OVERLAP_TOKENS = 64
DEFAULT_ENCODING = "cl100k_base"
TELEGRAPH_STATE_TOKENS = 80
SNIPPET_WORDS = 12

_encoder = None


def _get_encoder(encoding_name: str = DEFAULT_ENCODING):
    global _encoder
    if _encoder is not None:
        return _encoder
    try:
        import tiktoken

        try:
            _encoder = tiktoken.get_encoding(encoding_name)
        except Exception:
            _encoder = tiktoken.get_encoding(DEFAULT_ENCODING)
        return _encoder
    except Exception:
        _encoder = False
        return None


def count_tokens(text: str, *, encoding_name: str = DEFAULT_ENCODING) -> int:
    encoder = _get_encoder(encoding_name)
    cleaned = str(text or "")
    if encoder is None:
        return max(1, (len(cleaned) + 3) // 4) if cleaned else 0
    return len(encoder.encode(cleaned))


def truncate_tokens(
    text: str,
    max_tokens: int,
    *,
    from_end: bool = False,
    encoding_name: str = DEFAULT_ENCODING,
) -> str:
    encoder = _get_encoder(encoding_name)
    cleaned = str(text or "").strip()
    if not cleaned or max_tokens <= 0:
        return ""
    if encoder is None:
        approx_chars = max_tokens * 4
        return cleaned[-approx_chars:] if from_end else cleaned[:approx_chars]
    tokens = encoder.encode(cleaned)
    if len(tokens) <= max_tokens:
        return cleaned
    sliced = tokens[-max_tokens:] if from_end else tokens[:max_tokens]
    return encoder.decode(sliced).strip()


def chunk_text(
    text: str,
    chunk_size: int = 10000,
    *,
    max_tokens: int | None = None,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> list[str]:
    """Split plain text. ``chunk_size`` is characters when tokens are unused."""

    cleaned = str(text or "")
    if not cleaned:
        return []
    if max_tokens is None:
        return [
            cleaned[index : index + chunk_size]
            for index in range(0, len(cleaned), chunk_size)
        ]

    chunker = GlobalContextChunker(
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
    )
    return [item.raw_text for item in chunker.chunk_plain_text(cleaned)]


def _clean_text(value: Any) -> str:
    return " ".join(str(value or "").split()).strip()


def _telegraph_snippet(text: str, word_limit: int = SNIPPET_WORDS) -> str:
    words = [token for token in _clean_text(text).split() if token]
    return " ".join(words[:word_limit])


@dataclass
class ContextChunk:
    """Standardized chunk for display, embeddings, and hierarchy extract."""

    chunk_id: str
    raw_text: str
    context_state: str
    enriched_text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "raw_text": self.raw_text,
            "context_state": self.context_state,
            "enriched_text": self.enriched_text,
            "metadata": dict(self.metadata),
        }

    def to_extract_rows(self) -> list[dict[str, Any]]:
        rows = list(self.metadata.get("source_rows") or [])
        if rows:
            return rows
        block_ids = list(self.metadata.get("block_ids") or [])
        pages = list(self.metadata.get("pages") or [])
        if not block_ids:
            return [
                {
                    "id": self.chunk_id,
                    "text": self.raw_text,
                    "page": pages[0] if pages else None,
                }
            ]
        rows = []
        for index, block_id in enumerate(block_ids):
            rows.append(
                {
                    "id": str(block_id),
                    "text": self.raw_text if len(block_ids) == 1 else self.raw_text[:400],
                    "page": pages[index] if index < len(pages) else (pages[-1] if pages else None),
                }
            )
        return rows

    def to_semantic_payload(self) -> dict[str, Any]:
        meta = self.metadata
        pages = [int(page) for page in (meta.get("pages") or []) if page is not None]
        orders = [
            int(order)
            for order in (meta.get("document_orders") or [])
            if order is not None
        ]
        return {
            "chunk_id": self.chunk_id,
            "text": self.raw_text,
            "enriched_text": self.enriched_text,
            "page_start": min(pages) if pages else 1,
            "page_end": max(pages) if pages else 1,
            "document_start_order": min(orders) if orders else 0,
            "document_end_order": max(orders) if orders else 0,
            "block_ids": list(meta.get("block_ids") or ()),
            "line_ids": list(meta.get("line_ids") or ()),
            "heading_id": meta.get("heading_id"),
            "heading_text": meta.get("heading_text"),
        }


class GlobalContextChunker:
    """Token-budgeted sequential chunker with rolling telegraphic context."""

    def __init__(
        self,
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
        encoding_name: str = DEFAULT_ENCODING,
    ):
        self.max_tokens = max(32, int(max_tokens))
        self.overlap_tokens = max(0, min(int(overlap_tokens), self.max_tokens // 2))
        self.encoding_name = encoding_name
        self.context_state = ""
        self.category_id: str | None = None
        self.category_name: str = ""
        self.doc_id: str | None = None
        self.doc_name: str = ""
        self._counter = 0

    def seed_context_state(self, state: str | None) -> None:
        self.context_state = str(state or "").strip()

    def reset(self, *, keep_seed: bool = False) -> None:
        if not keep_seed:
            self.context_state = ""
        self._counter = 0

    def chunk_plain_text(self, text: str) -> list[ContextChunk]:
        cleaned = str(text or "").strip()
        if not cleaned:
            return []
        words = cleaned.split()
        records = []
        for index, word in enumerate(words):
            records.append({"id": f"w{index:06d}", "text": word, "page": 1, "order": index})
        # Re-join as coarse sentences by packing words into token windows.
        return self.chunk_records(
            [{"id": "t000000", "text": cleaned, "page": 1, "order": 0}],
            text_key="text",
        )

    def chunk_blocks(
        self,
        blocks: Sequence[Mapping[str, Any]] | None,
        headings: Sequence[Mapping[str, Any]] | None = None,
        *,
        category_id: str | None = None,
        category_name: str | None = None,
        doc_id: str | None = None,
        doc_name: str | None = None,
        seed_context_state: str | None = None,
    ) -> list[ContextChunk]:
        records = []
        for index, block in enumerate(blocks or []):
            text = str(block.get("text") or "").strip()
            if not text:
                continue
            block_id = str(block.get("id") or f"b{index:06d}")
            records.append(
                {
                    "id": block_id,
                    "block_id": block_id,
                    "text": text,
                    "page": block.get("page") if block.get("page") is not None else 1,
                    "order": block.get("order", index),
                    "heading_id": None,
                    "heading_text": None,
                    "source": dict(block),
                }
            )
        heading_by_block = {}
        for heading in headings or []:
            block_id = str(heading.get("block_id") or heading.get("id") or "")
            if block_id:
                heading_by_block[block_id] = heading
        current_heading = None
        for record in records:
            heading = heading_by_block.get(str(record["id"]))
            if heading is not None:
                current_heading = heading
            if current_heading is not None:
                record["heading_id"] = current_heading.get("id")
                record["heading_text"] = current_heading.get("text")
        return self.chunk_records(
            records,
            text_key="text",
            category_id=category_id,
            category_name=category_name,
            doc_id=doc_id,
            doc_name=doc_name,
            seed_context_state=seed_context_state,
        )

    def chunk_records(
        self,
        records: Sequence[Mapping[str, Any]] | None,
        *,
        text_key: str = "text",
        category_id: str | None = None,
        category_name: str | None = None,
        doc_id: str | None = None,
        doc_name: str | None = None,
        seed_context_state: str | None = None,
    ) -> list[ContextChunk]:
        if category_id is not None:
            self.category_id = category_id
        if category_name is not None:
            self.category_name = str(category_name)
        if doc_id is not None:
            self.doc_id = doc_id
        if doc_name is not None:
            self.doc_name = str(doc_name)
        if seed_context_state is not None:
            self.seed_context_state(seed_context_state)

        packed: list[list[dict[str, Any]]] = []
        current: list[dict[str, Any]] = []
        current_tokens = 0

        for raw in records or []:
            record = dict(raw)
            text = str(record.get(text_key) or record.get("snippet") or "").strip()
            if not text:
                continue
            record["_chunk_text"] = text
            item_tokens = count_tokens(text, encoding_name=self.encoding_name)
            if current and current_tokens + item_tokens > self.max_tokens:
                packed.append(current)
                overlap = self._overlap_records(current)
                current = overlap
                current_tokens = sum(
                    count_tokens(item["_chunk_text"], encoding_name=self.encoding_name)
                    for item in current
                )
            current.append(record)
            current_tokens += item_tokens
            if current_tokens >= self.max_tokens and len(current) == 1:
                packed.append(current)
                current = []
                current_tokens = 0

        if current:
            packed.append(current)

        chunks: list[ContextChunk] = []
        for group in packed:
            chunks.append(self._emit_group(group))
        return chunks

    def _overlap_records(self, group: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        if self.overlap_tokens <= 0 or not group:
            return []
        last = dict(group[-1])
        last["_chunk_text"] = truncate_tokens(
            str(last.get("_chunk_text") or ""),
            self.overlap_tokens,
            from_end=True,
            encoding_name=self.encoding_name,
        )
        if not last["_chunk_text"]:
            return []
        last["_overlap"] = True
        return [last]

    def _emit_group(self, group: Sequence[Mapping[str, Any]]) -> ContextChunk:
        self._counter += 1
        chunk_id = f"g{self._counter:06d}"
        raw_parts = [
            str(item.get("_chunk_text") or "").strip()
            for item in group
            if not item.get("_overlap")
        ]
        if not raw_parts:
            raw_parts = [str(item.get("_chunk_text") or "").strip() for item in group]
        raw_text = "\n\n".join(part for part in raw_parts if part).strip()

        heading_texts = []
        for item in group:
            title = str(item.get("heading_text") or "").strip()
            if title and title not in heading_texts:
                heading_texts.append(title)
        section_path = " > ".join(heading_texts)

        prior_state = self.context_state
        self.context_state = self._roll_context(section_path, raw_text)
        enriched_text = self._enrich(section_path, raw_text, context_state=prior_state)

        block_ids = []
        pages = []
        orders = []
        source_rows = []
        seen_ids: set[str] = set()
        for item in group:
            if item.get("_overlap"):
                continue
            block_id = str(item.get("block_id") or item.get("id") or "").strip()
            if block_id and block_id not in seen_ids:
                block_ids.append(block_id)
                seen_ids.add(block_id)
            if item.get("page") is not None:
                pages.append(item.get("page"))
            if item.get("order") is not None:
                orders.append(item.get("order"))
            row = {
                "id": block_id or chunk_id,
                "hid": item.get("hid") or item.get("id"),
                "text": item.get("text") or item.get("_chunk_text"),
                "snippet": str(item.get("snippet") or item.get("_chunk_text") or "")[:250],
                "page": item.get("page"),
            }
            source_rows.append(row)

        heading_id = None
        heading_text = heading_texts[-1] if heading_texts else None
        for item in reversed(list(group)):
            if item.get("heading_id"):
                heading_id = item.get("heading_id")
                heading_text = item.get("heading_text") or heading_text
                break

        metadata = {
            "block_ids": block_ids,
            "pages": pages,
            "document_orders": orders,
            "section_path": section_path,
            "heading_id": heading_id,
            "heading_text": heading_text,
            "category_id": self.category_id,
            "category_name": self.category_name,
            "doc_id": self.doc_id,
            "doc_name": self.doc_name,
            "source_rows": source_rows,
        }
        return ContextChunk(
            chunk_id=chunk_id,
            raw_text=raw_text,
            context_state=self.context_state,
            enriched_text=enriched_text,
            metadata=metadata,
        )

    def _roll_context(self, section_path: str, raw_text: str) -> str:
        parts: list[str] = []
        prior = truncate_tokens(
            self.context_state,
            TELEGRAPH_STATE_TOKENS,
            from_end=True,
            encoding_name=self.encoding_name,
        )
        if prior:
            parts.append(prior)
        if section_path:
            parts.append(section_path)
        snippet = _telegraph_snippet(raw_text)
        if snippet:
            parts.append(snippet)
        combined = " | ".join(part for part in parts if part)
        return truncate_tokens(
            combined,
            TELEGRAPH_STATE_TOKENS,
            from_end=True,
            encoding_name=self.encoding_name,
        )

    def _enrich(self, section_path: str, raw_text: str, *, context_state: str | None = None) -> str:
        prefix = (
            f"[Category: {self.category_name or self.category_id or '-'} | "
            f"Doc: {self.doc_name or self.doc_id or '-'} | "
            f"Path: {section_path or '-'} | "
            f"Context: {context_state or '-'}]"
        )
        return f"{prefix}\n{raw_text}".strip()
