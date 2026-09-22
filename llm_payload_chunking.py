"""Conservative source-level chunking for LLM preprocessing payloads.

Chunks are sized at input creation time (~1300 tokens / 5000 characters) so
prompts stay well below model limits and retain headroom for instructions.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Iterable, Sequence

# ~1300 tokens at ~4 chars/token — intentionally below model limits.
MAX_CHUNK_CHARACTERS = 5000
BASE_INSTRUCTION_RESERVE = 700
MAX_BLOCK_TEXT_CHARS = 400


def json_char_length(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False))


def chunk_sequence_by_json_budget(
    items: Sequence[Any],
    *,
    serialize: Callable[[Any], Any] | None = None,
    max_payload_chars: int = MAX_CHUNK_CHARACTERS,
    reserved_chars: int = 0,
) -> list[list[Any]]:
    """Split ordered items into sequential JSON payload chunks."""

    budget = max(256, max_payload_chars - max(0, reserved_chars))
    chunks: list[list[Any]] = []
    current: list[Any] = []
    current_size = 2  # "[]"

    for item in items:
        payload = serialize(item) if serialize else item
        item_size = json_char_length(payload)
        if item_size > budget:
            if current:
                chunks.append(current)
                current = []
                current_size = 2
            chunks.append([item])
            continue

        separator = 1 if current else 0
        projected = current_size + separator + item_size
        if current and projected > budget:
            chunks.append(current)
            current = [item]
            current_size = 2 + item_size
        else:
            current.append(item)
            current_size = projected

    if current:
        chunks.append(current)
    return chunks if chunks else [[]]


def merge_id_hierarchy_records(
    records: Iterable[dict[str, Any]],
    used_ids: set[str],
) -> list[dict[str, Any]]:
    """Merge topic_id records from sequential chunks without reusing ids."""

    merged: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        topic_id = str(record.get("topic_id") or record.get("id") or "").strip()
        if not topic_id or topic_id in used_ids:
            continue

        subtopic_ids: list[str] = []
        for sub_id in record.get("subtopic_ids") or []:
            sub_id = str(sub_id).strip()
            if sub_id and sub_id not in used_ids:
                subtopic_ids.append(sub_id)
                used_ids.add(sub_id)

        entry = {"topic_id": topic_id, "subtopic_ids": subtopic_ids}
        for key in ("importance", "difficulty", "prerequisites"):
            if key in record:
                entry[key] = record[key]
        merged.append(entry)
        used_ids.add(topic_id)
    return merged


def block_context_row(block: dict[str, Any]) -> dict[str, Any]:
    """Normalize one source block into a compact LLM context row."""

    text = " ".join(str(block.get("text") or "").split())
    if len(text) > MAX_BLOCK_TEXT_CHARS:
        text = text[:MAX_BLOCK_TEXT_CHARS] + "..."
    return {
        "id": block["id"],
        "page": block.get("page"),
        "text": text,
    }


def build_block_context_chunks(
    blocks: Sequence[dict[str, Any]],
    *,
    max_chunk_chars: int = MAX_CHUNK_CHARACTERS,
    reserved_chars: int = BASE_INSTRUCTION_RESERVE,
) -> list[list[dict[str, Any]]]:
    """Create sequential block-context chunks at source parsing time."""

    rows = [block_context_row(block) for block in blocks]
    return chunk_sequence_by_json_budget(
        rows,
        max_payload_chars=max_chunk_chars,
        reserved_chars=reserved_chars,
    )


def page_summaries_for_pages(
    blocks: Sequence[dict[str, Any]],
    pages: set[int],
    *,
    chars_per_page: int = 250,
) -> list[dict[str, Any]]:
    """Compact per-page previews for a subset of pages."""

    by_page: dict[int, list[str]] = {}
    for block in blocks:
        page = int(block.get("page") or 1)
        if page not in pages:
            continue
        snippet = " ".join(str(block.get("text") or "").split())
        if snippet:
            by_page.setdefault(page, []).append(snippet[:120])

    rows = []
    for page in sorted(by_page):
        preview = " ".join(by_page[page])
        if len(preview) > chars_per_page:
            preview = preview[:chars_per_page] + "..."
        rows.append({"page": page, "preview": preview})
    return rows
