"""Sequential chunk extract → pipe-delimited accumulator → global synthesis.

Used by Pipelines B and C only. Pipeline A does not import this module.

After every B/C run, ``pipeline_accumulator.txt`` remains on disk until the
next B/C run overwrites it (opened in write mode at start).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from document_outline_categories import (
    flatten_hierarchy_groups,
    llm_outline_category_instructions,
)
from global_chunker import ContextChunk, GlobalContextChunker
from heading_mapper import map_hierarchy
from llm import generate
from llm_json_util import parse_llm_json_value
from llm_payload_chunking import block_context_row

ACCUMULATOR_FILENAME = "pipeline_accumulator.txt"
# ~1500 tokens of source payload at ~4 chars/token, plus prompt headroom.
EXTRACT_SOURCE_CHARACTERS = 6000
EXTRACT_INSTRUCTION_RESERVE = 900
EXTRACT_CHUNK_CHARACTERS = EXTRACT_SOURCE_CHARACTERS + EXTRACT_INSTRUCTION_RESERVE
_FIELD_SEP = " | "


class AccumulatorError(ValueError):
    """Raised when extract/synthesize cannot produce a usable hierarchy."""


def accumulator_path() -> Path:
    return Path(__file__).resolve().parent / ACCUMULATOR_FILENAME


def sanitize_field(value: Any) -> str:
    text = " ".join(str(value or "").replace("|", "/").split())
    return text


def reset_accumulator(path: Path | None = None) -> Path:
    """Open the accumulator in write mode, clearing any previous run."""

    target = Path(path) if path is not None else accumulator_path()
    target.write_text("", encoding="utf-8")
    return target


def append_accumulator_line(
    chunk_index: int,
    source_block_ids: Sequence[str],
    headings: Sequence[str],
    compact_context: str,
    *,
    path: Path | None = None,
) -> None:
    target = Path(path) if path is not None else accumulator_path()
    ids = ",".join(sanitize_field(item) for item in source_block_ids if str(item).strip())
    heading_field = ";".join(sanitize_field(item) for item in headings if str(item).strip())
    context = sanitize_field(compact_context)
    line = f"{int(chunk_index)}{_FIELD_SEP}{ids}{_FIELD_SEP}{heading_field}{_FIELD_SEP}{context}\n"
    with target.open("a", encoding="utf-8") as handle:
        handle.write(line)


def read_accumulator(path: Path | None = None) -> str:
    target = Path(path) if path is not None else accumulator_path()
    if not target.is_file():
        return ""
    return target.read_text(encoding="utf-8")


def parse_accumulator_lines(text: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split("|", 3)]
        if len(parts) != 4:
            continue
        rows.append(
            {
                "chunk_index": parts[0],
                "source_block_ids": parts[1],
                "candidate_headings": parts[2],
                "compact_context": parts[3],
            }
        )
    return rows


def blocks_as_mapping_candidates(blocks: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Turn PDF blocks into heading-like records for two-pointer mapping."""

    candidates: list[dict[str, Any]] = []
    for index, block in enumerate(blocks or []):
        text = " ".join(str(block.get("text") or "").split())
        if not text:
            continue
        coordinates = block.get("coordinates") or {}
        block_id = str(block.get("id") or f"b{index:06d}")
        candidates.append(
            {
                "id": block_id,
                "block_id": block_id,
                "text": text[:240],
                "page": block.get("page") if block.get("page") is not None else 1,
                "y": round(float(coordinates.get("y0") or 0), 2),
                "font": block.get("font") or 0,
                "score": 0,
                "index": index,
            }
        )
    return candidates


def _parse_extract_payload(response: str, stage: str) -> tuple[list[str], str]:
    payload = parse_llm_json_value(response, stage=stage)
    headings: list[str] = []
    context = ""
    if isinstance(payload, dict):
        raw_headings = payload.get("h") or payload.get("headings") or payload.get("topics") or []
        context = str(payload.get("c") or payload.get("ctx") or payload.get("context") or "")
        if isinstance(raw_headings, str):
            headings = [raw_headings]
        elif isinstance(raw_headings, list):
            headings = [str(item).strip() for item in raw_headings if str(item).strip()]
    elif isinstance(payload, list):
        headings = [str(item).strip() for item in payload if str(item).strip()]
    return headings, sanitize_field(context)


def _chunk_fallback_context(chunk_rows: Sequence[dict[str, Any]]) -> str:
    parts = []
    for row in chunk_rows:
        text = " ".join(str(row.get("text") or row.get("snippet") or "").split())
        if text:
            parts.append(text[:80])
    return sanitize_field(" ; ".join(parts)[:400])


def _source_ids_for_chunk(chunk_rows: Sequence[dict[str, Any]]) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for row in chunk_rows:
        value = str(row.get("id") or row.get("block_id") or "").strip()
        if value and value not in seen:
            ids.append(value)
            seen.add(value)
    return ids


def _extract_prompt(chunk_index: int, chunk_count: int, chunk_rows: Sequence[dict[str, Any]]) -> str:
    ids = ",".join(_source_ids_for_chunk(chunk_rows))
    return f"""
Extract from this document chunk only. Sequential pass {chunk_index}/{chunk_count}.

Return ONLY JSON:
{{"h":["heading"],"c":"dense_ctx"}}

h = candidate headings/topics in this chunk (short titles, no coords).
c = ultra-compact machine context for later merge. Telegraphic. Use key=val; abbrev; entities; relations. No prose. Must let another model reconstruct this chunk's role in the whole document.

Do not invent page numbers or y coordinates. Do not output a tree yet.

SOURCE_IDS: {ids}
CHUNK:
{json.dumps(chunk_rows, ensure_ascii=False)}
""".strip()


def _synthesis_prompt(
    accumulator_text: str,
    draft_hierarchy: Sequence[dict[str, Any]] | None,
    *,
    outline_category_mode: str = "auto",
    outline_category_hint: str | None = None,
) -> str:
    draft_block = ""
    if draft_hierarchy:
        draft_block = (
            "\nOPTIONAL PYTHON DRAFT (prefer if it matches accumulated headings):\n"
            + json.dumps(list(draft_hierarchy), ensure_ascii=False)
        )
    category_block = llm_outline_category_instructions(
        outline_category_mode,
        outline_category_hint,
    )
    return f"""
Read the entire accumulator first. Each line is:
CHUNK_INDEX | SOURCE_BLOCK_IDS | CANDIDATE_HEADINGS | COMPACT_CONTEXT

From COMPACT_CONTEXT understand the whole document. Then nest CANDIDATE_HEADINGS into a study outline.

Return ONLY JSON (flat topics with optional category, or grouped):
[{{"topic":"Title","category":"Unit I","chunk_index":1,"source_block_id":"b000000","subtopics":[{{"text":"Sub","chunk_index":1,"source_block_id":"b000001"}}]}}]
OR
[{{"category":"Unit I","topics":[{{"topic":"Title","subtopics":["Sub"]}}]}}]

Rules:
- Titles come from accumulated headings (faithful; do not invent new units).
- Nesting: optional category -> topic -> subtopic. Preserve document/chunk order.
- source_block_id is an approximate id from that row's SOURCE_BLOCK_IDS. chunk_index is the row index.
- Do NOT output page numbers, y coordinates, fonts, or exact PDF layout.
{category_block}
{draft_block}

ACCUMULATOR:
{accumulator_text}
""".strip()


def _normalize_subtopic(item: Any) -> dict[str, Any] | None:
    if isinstance(item, dict):
        text = str(item.get("text") or item.get("title") or item.get("topic") or "").strip()
        if not text:
            return None
        node = {"text": text}
        block_id = item.get("source_block_id") or item.get("start_block_id") or item.get("block_id")
        if block_id:
            node["block_id"] = str(block_id)
            node["start_block_id"] = str(block_id)
        if item.get("chunk_index") is not None:
            node["chunk_index"] = item.get("chunk_index")
        return node
    text = str(item or "").strip()
    if not text:
        return None
    return {"text": text}


def parse_synthesis_hierarchy(response: str, stage: str = "Accumulator synthesis") -> list[dict[str, Any]]:
    payload = parse_llm_json_value(response, stage=stage)
    if isinstance(payload, dict):
        payload = payload.get("topics") or payload.get("hierarchy") or []
    if not isinstance(payload, list):
        raise AccumulatorError(f"{stage} must return a JSON array.")

    payload = flatten_hierarchy_groups(payload)

    hierarchy: list[dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        title = str(item.get("topic") or item.get("title") or "").strip()
        if not title:
            continue
        subtopics = []
        for sub in item.get("subtopics") or []:
            node = _normalize_subtopic(sub)
            if node:
                subtopics.append(node)
        record: dict[str, Any] = {"topic": title, "subtopics": subtopics}
        category = str(item.get("category") or "").strip()
        if category:
            record["category"] = category
        block_id = item.get("source_block_id") or item.get("start_block_id") or item.get("topic_id")
        if block_id:
            record["start_block_id"] = str(block_id)
            record["topic_id"] = str(block_id)
        if item.get("chunk_index") is not None:
            record["chunk_index"] = item.get("chunk_index")
        hierarchy.append(record)

    if not hierarchy:
        raise AccumulatorError(f"{stage} produced no topics.")
    return hierarchy


def _fill_unresolved_from_block_refs(
    hierarchy: list[dict[str, Any]],
    resolved: list[dict[str, Any]],
    blocks: Sequence[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Inject layout coords from approximate block ids when token-match missed."""

    block_by_id = {str(block.get("id")): block for block in (blocks or []) if block.get("id")}
    if not block_by_id:
        return resolved

    def _coords(block: dict[str, Any]) -> tuple[Any, Any, Any]:
        coordinates = block.get("coordinates") or {}
        page = block.get("page") if block.get("page") is not None else 1
        y = round(float(coordinates.get("y0") or 0), 2)
        return block.get("id"), page, y

    filled = []
    for index, item in enumerate(resolved):
        orig = hierarchy[index] if index < len(hierarchy) else {}
        updated = dict(item)
        if not updated.get("start_block_id"):
            ref = orig.get("start_block_id") or orig.get("topic_id")
            block = block_by_id.get(str(ref or ""))
            if block:
                block_id, page, y = _coords(block)
                updated["start_block_id"] = block_id
                updated["start_page"] = page
                updated["start_y"] = y
                updated["start_heading"] = updated.get("start_heading") or updated.get("topic")
                updated["start_font"] = block.get("font")
                updated["start_index"] = orig.get("chunk_index")
        subtopics = []
        orig_subs = orig.get("subtopics") or []
        for sub_index, sub in enumerate(updated.get("subtopics") or []):
            sub_copy = dict(sub) if isinstance(sub, dict) else {"text": str(sub)}
            if not sub_copy.get("block_id"):
                orig_sub = orig_subs[sub_index] if sub_index < len(orig_subs) else {}
                ref = None
                if isinstance(orig_sub, dict):
                    ref = orig_sub.get("block_id") or orig_sub.get("start_block_id")
                block = block_by_id.get(str(ref or ""))
                if block:
                    block_id, page, y = _coords(block)
                    sub_copy["block_id"] = block_id
                    sub_copy["page"] = page
                    sub_copy["y"] = y
                    sub_copy["font"] = block.get("font")
                    sub_copy["index"] = sub_index
            subtopics.append(sub_copy)
        updated["subtopics"] = subtopics
        filled.append(updated)
    return filled


def apply_deterministic_coordinates(
    hierarchy: list[dict[str, Any]],
    mapping_pool: Sequence[dict[str, Any]],
    *,
    blocks: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Two-pointer token map like Pipeline A, then fill leftover block-id refs."""

    resolved = map_hierarchy(hierarchy, list(mapping_pool))
    return _fill_unresolved_from_block_refs(hierarchy, resolved, blocks)


def _rows_from_source(source: Sequence[dict[str, Any]] | ContextChunk) -> list[dict[str, Any]]:
    if isinstance(source, ContextChunk):
        return source.to_extract_rows()
    return list(source or [])


def extract_chunks_to_accumulator(
    source_chunks: Sequence[Sequence[dict[str, Any]] | ContextChunk],
    *,
    model=None,
    path: Path | None = None,
    stage: str = "Accumulator extract",
) -> Path:
    """Reset the accumulator, then sequentially extract and append each chunk."""

    target = reset_accumulator(path)
    total = len(source_chunks) or 1
    for chunk_index, source in enumerate(source_chunks, start=1):
        chunk_rows = _rows_from_source(source)
        if not chunk_rows:
            continue
        prompt = _extract_prompt(chunk_index, total, chunk_rows)
        headings: list[str] = []
        context = ""
        try:
            headings, context = _parse_extract_payload(
                generate(prompt, model=model),
                f"{stage} chunk {chunk_index}/{total}",
            )
        except Exception:
            headings = []
            context = ""
        if not context:
            if isinstance(source, ContextChunk) and source.context_state:
                context = sanitize_field(source.context_state)
            else:
                context = _chunk_fallback_context(chunk_rows)
        if isinstance(source, ContextChunk) and context:
            source.context_state = context
            path_label = source.metadata.get("section_path") or source.metadata.get("heading_text") or "-"
            source.enriched_text = (
                f"[Category: {source.metadata.get('category_name') or source.metadata.get('category_id') or '-'} | "
                f"Doc: {source.metadata.get('doc_name') or source.metadata.get('doc_id') or '-'} | "
                f"Path: {path_label} | "
                f"Context: {context}]\n{source.raw_text}"
            ).strip()
        append_accumulator_line(
            chunk_index,
            _source_ids_for_chunk(chunk_rows),
            headings,
            context,
            path=target,
        )
    return target


def synthesize_hierarchy_from_accumulator(
    *,
    model=None,
    draft_hierarchy: Sequence[dict[str, Any]] | None = None,
    path: Path | None = None,
    outline_category_mode: str = "auto",
    outline_category_hint: str | None = None,
) -> list[dict[str, Any]]:
    accumulator_text = read_accumulator(path).strip()
    if not accumulator_text:
        raise AccumulatorError("Accumulator file is empty.")
    response = generate(
        _synthesis_prompt(
            accumulator_text,
            draft_hierarchy,
            outline_category_mode=outline_category_mode,
            outline_category_hint=outline_category_hint,
        ),
        model=model,
    )
    return parse_synthesis_hierarchy(response)


def chunk_heading_rows(
    candidates: Sequence[dict[str, Any]],
    *,
    category_id: str | None = None,
    category_name: str | None = None,
    doc_id: str | None = None,
    doc_name: str | None = None,
    seed_context_state: str | None = None,
) -> list[list[dict[str, Any]]]:
    chunker = GlobalContextChunker()
    records = []
    for item in candidates or []:
        block_id = item.get("block_id") or item.get("id")
        text = str(item.get("text") or "").strip()
        snippet = str(item.get("snippet") or "")[:250]
        records.append(
            {
                "id": block_id,
                "hid": item.get("id"),
                "block_id": block_id,
                "text": " ".join(part for part in (text, snippet) if part).strip() or text,
                "snippet": snippet,
                "page": item.get("page"),
                "order": item.get("order") or item.get("index"),
                "heading_text": text,
            }
        )
    context_chunks = chunker.chunk_records(
        records,
        category_id=category_id,
        category_name=category_name,
        doc_id=doc_id,
        doc_name=doc_name,
        seed_context_state=seed_context_state,
    )
    packed = [chunk.to_extract_rows() for chunk in context_chunks]
    return packed if packed else [[]]


def chunk_block_rows(
    blocks: Sequence[dict[str, Any]],
    *,
    headings: Sequence[dict[str, Any]] | None = None,
    category_id: str | None = None,
    category_name: str | None = None,
    doc_id: str | None = None,
    doc_name: str | None = None,
    seed_context_state: str | None = None,
) -> list[list[dict[str, Any]]]:
    chunker = GlobalContextChunker()
    context_chunks = chunker.chunk_blocks(
        blocks,
        headings,
        category_id=category_id,
        category_name=category_name,
        doc_id=doc_id,
        doc_name=doc_name,
        seed_context_state=seed_context_state,
    )
    packed = [chunk.to_extract_rows() for chunk in context_chunks]
    if packed:
        return packed
    rows = [block_context_row(block) for block in blocks or [] if block.get("text")]
    return [rows] if rows else [[]]


def context_chunks_from_blocks(
    blocks: Sequence[dict[str, Any]] | None,
    *,
    headings: Sequence[dict[str, Any]] | None = None,
    category_id: str | None = None,
    category_name: str | None = None,
    doc_id: str | None = None,
    doc_name: str | None = None,
    seed_context_state: str | None = None,
) -> list[ContextChunk]:
    chunker = GlobalContextChunker()
    return chunker.chunk_blocks(
        blocks,
        headings,
        category_id=category_id,
        category_name=category_name,
        doc_id=doc_id,
        doc_name=doc_name,
        seed_context_state=seed_context_state,
    )


def run_accumulator_hierarchy(
    source_chunks: Sequence[Sequence[dict[str, Any]] | ContextChunk] | None = None,
    *,
    mapping_pool: Sequence[dict[str, Any]],
    blocks: Sequence[dict[str, Any]] | None = None,
    draft_hierarchy: Sequence[dict[str, Any]] | None = None,
    model=None,
    path: Path | None = None,
    stage: str = "Accumulator",
    outline_category_mode: str = "auto",
    outline_category_hint: str | None = None,
    headings: Sequence[dict[str, Any]] | None = None,
    category_id: str | None = None,
    category_name: str | None = None,
    doc_id: str | None = None,
    doc_name: str | None = None,
    seed_context_state: str | None = None,
) -> dict[str, Any]:
    """Extract per chunk, synthesize one tree, then Python-map coordinates."""

    context_chunks: list[ContextChunk] = []
    if source_chunks and any(isinstance(item, ContextChunk) for item in source_chunks):
        context_chunks = [item for item in source_chunks if isinstance(item, ContextChunk)]
        extract_source = source_chunks
    elif source_chunks and any(chunk for chunk in source_chunks):
        extract_source = source_chunks
    else:
        context_chunks = context_chunks_from_blocks(
            blocks,
            headings=headings,
            category_id=category_id,
            category_name=category_name,
            doc_id=doc_id,
            doc_name=doc_name,
            seed_context_state=seed_context_state,
        )
        extract_source = context_chunks

    if not extract_source or all(not _rows_from_source(item) for item in extract_source):
        raise AccumulatorError(f"{stage}: no source chunks to extract.")

    extract_chunks_to_accumulator(extract_source, model=model, path=path, stage=stage)
    hierarchy = synthesize_hierarchy_from_accumulator(
        model=model,
        draft_hierarchy=draft_hierarchy,
        path=path,
        outline_category_mode=outline_category_mode,
        outline_category_hint=outline_category_hint,
    )
    resolved = apply_deterministic_coordinates(
        hierarchy,
        mapping_pool,
        blocks=blocks,
    )
    public = [
        {
            "topic": item.get("topic"),
            "subtopics": [
                str(sub.get("text") or sub.get("title") or sub).strip()
                if isinstance(sub, dict)
                else str(sub).strip()
                for sub in (item.get("subtopics") or [])
            ],
        }
        for item in hierarchy
    ]
    if not context_chunks and blocks:
        context_chunks = context_chunks_from_blocks(
            blocks,
            headings=headings,
            category_id=category_id,
            category_name=category_name,
            doc_id=doc_id,
            doc_name=doc_name,
            seed_context_state=seed_context_state,
        )
    return {
        "hierarchy": public,
        "semantic_hierarchy": hierarchy,
        "resolved_hierarchy": resolved,
        "context_chunks": context_chunks,
    }
