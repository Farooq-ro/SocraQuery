"""Hierarchy-generation strategies used by the three preprocessing pipelines.

Only the hierarchy-construction strategy differs between pipelines.
Downstream resolution, extraction, enrichment, and clustering are shared.
"""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from heading_mapper import hierarchy_from_candidate_ids
from headingsclassifier import classify_headings
from llm import generate, generate_stream
from llm_json_util import parse_llm_json_value
from pipeline_accumulator import (
    AccumulatorError,
    run_accumulator_hierarchy,
)
from llm_payload_chunking import (
    BASE_INSTRUCTION_RESERVE,
    MAX_CHUNK_CHARACTERS,
    chunk_sequence_by_json_budget,
    json_char_length,
    merge_id_hierarchy_records,
)
from document_outline_categories import llm_outline_category_instructions
from structurebuilder import (
    StructureInferenceError,
    infer_unstructured_hierarchy,
    infer_weak_hierarchy,
)

PIPELINE_A_CLEANUP_MAX = 40
_PIPELINE_A_PRIOR_CONTEXT_RESERVE = 700


def _pipeline_a_prior_context_block(prior_records: list[dict]) -> str:
    """Compact decisions from earlier chunks so later chunks stay consistent."""

    if not prior_records:
        return ""

    compact = [
        {
            "topic_id": item["topic_id"],
            "subtopic_ids": item.get("subtopic_ids") or [],
        }
        for item in prior_records
    ]
    last = prior_records[-1]
    subtopic_ids = last.get("subtopic_ids") or []
    anchor_id = subtopic_ids[-1] if subtopic_ids else last["topic_id"]

    return f"""
PRIOR CHUNK DECISIONS (already assigned — do not reuse these ids):
{json.dumps(compact, ensure_ascii=False)}

CONTINUITY:
Continue document order after id `{anchor_id}`. Nest only ids from CANDIDATES below.
""".strip()


class HierarchyStrategyError(ValueError):
    """Raised when a hierarchy strategy cannot produce a usable result."""


def _parse_json_array(response, stage):
    if not response or not str(response).strip():
        raise HierarchyStrategyError(f"{stage} returned an empty response.")

    try:
        payload = parse_llm_json_value(response, stage=stage)
    except ValueError as exc:
        raise HierarchyStrategyError(str(exc)) from exc

    if isinstance(payload, dict):
        payload = payload.get("topics") or payload.get("hierarchy") or []
    if not isinstance(payload, list):
        raise HierarchyStrategyError(f"{stage} must return a JSON array.")
    return payload


def _normalize_hierarchy(payload, stage):
    hierarchy = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise HierarchyStrategyError(f"{stage}: item {index} must be an object.")
        topic = str(item.get("topic", "")).strip()
        if not topic:
            raise HierarchyStrategyError(f"{stage}: item {index} is missing a topic.")
        subtopics = item.get("subtopics", [])
        if not isinstance(subtopics, list):
            raise HierarchyStrategyError(f"{stage}: item {index} has invalid subtopics.")
        cleaned = []
        for subtopic in subtopics:
            if isinstance(subtopic, dict):
                text = str(subtopic.get("text") or subtopic.get("title") or "").strip()
                if text:
                    cleaned.append(subtopic if subtopic.get("id") else text)
            elif isinstance(subtopic, str) and subtopic.strip():
                cleaned.append(subtopic.strip())
        hierarchy.append({"topic": topic, "subtopics": cleaned})

    if not hierarchy:
        raise HierarchyStrategyError(f"{stage}: hierarchy is empty.")
    return hierarchy


def build_structured_hierarchy(candidates, model=None):
    """Legacy Pipeline A path: LLM nests heading strings."""

    hierarchy = classify_headings(candidates, model=model)
    if not hierarchy:
        raise HierarchyStrategyError("Structured hierarchy generation produced no topics.")
    return hierarchy


def cleanup_structured_hierarchy(
    candidates,
    draft_hierarchy,
    model=None,
    *,
    outline_category_mode: str = "auto",
    outline_category_hint: str | None = None,
):
    """Pipeline A light cleanup: drop noise and nest using candidate ids only."""

    compact = [
        {
            "id": item.get("id"),
            "text": item.get("text"),
            "page": item.get("page"),
        }
        for item in candidates
    ]
    draft_json = json.dumps(draft_hierarchy, ensure_ascii=False)
    instruction_reserve = BASE_INSTRUCTION_RESERVE + json_char_length(draft_hierarchy) + 120
    if len(compact) >= 20:
        instruction_reserve += _PIPELINE_A_PRIOR_CONTEXT_RESERVE
    chunks = chunk_sequence_by_json_budget(
        compact,
        max_payload_chars=MAX_CHUNK_CHARACTERS,
        reserved_chars=instruction_reserve,
    )

    multi_chunk = len(chunks) > 1
    used_ids: set[str] = set()
    all_records: list[dict] = []
    for chunk_index, chunk in enumerate(chunks, start=1):
        prior_context = ""
        if multi_chunk and chunk_index > 1:
            prior_context = _pipeline_a_prior_context_block(all_records)

        category_block = llm_outline_category_instructions(
            outline_category_mode,
            outline_category_hint,
        )
        prompt = f"""
You clean a Python-built study outline. Use only supplied ids.

Rules:
- Keep document order.
- Do not invent, rename, or merge headings.
- You may drop noise and nest existing ids under a parent topic_id.
- Every id appears at most once.
- This is candidate chunk {chunk_index} of {len(chunks)} in document order.
- Unit/chapter boundary headings may become outline categories (not topics) when appropriate.

{category_block}

Return ONLY JSON:
[{{"topic_id":"h000000","subtopic_ids":["h000001"]}}]

DRAFT:
{draft_json}
{chr(10) + prior_context + chr(10) if prior_context else ""}
CANDIDATES:
{json.dumps(chunk, ensure_ascii=False)}
""".strip()
        records = _parse_json_array(
            generate(prompt, model=model),
            f"Structured hierarchy cleanup chunk {chunk_index}/{len(chunks)}",
        )
        all_records.extend(merge_id_hierarchy_records(records, used_ids))

    hierarchy, metadata = hierarchy_from_candidate_ids(all_records, candidates)
    if not hierarchy:
        raise HierarchyStrategyError("Structured hierarchy cleanup produced no topics.")
    return hierarchy, metadata


def improve_weak_hierarchy(
    candidates,
    draft_hierarchy=None,
    model=None,
    blocks=None,
    *,
    outline_category_mode: str = "auto",
    outline_category_hint: str | None = None,
):
    """Pipeline B: sequential extract into pipeline_accumulator.txt, then synthesize."""

    try:
        result = run_accumulator_hierarchy(
            None,
            mapping_pool=candidates,
            blocks=blocks,
            draft_hierarchy=draft_hierarchy or [],
            model=model,
            stage="Pipeline B extract",
            outline_category_mode=outline_category_mode,
            outline_category_hint=outline_category_hint,
            headings=candidates,
        )
    except AccumulatorError as exc:
        raise HierarchyStrategyError(str(exc)) from exc

    hierarchy = result.get("semantic_hierarchy") or result.get("hierarchy") or []
    if not hierarchy:
        raise HierarchyStrategyError("Weak hierarchy improvement produced no topics.")
    return hierarchy, {"context_chunks": result.get("context_chunks") or []}


def build_hierarchy_from_headings(candidates, blocks, model=None):
    """Pipeline C path when heading candidates exist: infer hierarchy from them."""

    try:
        result = infer_weak_hierarchy(candidates, blocks, model=model)
    except StructureInferenceError as exc:
        raise HierarchyStrategyError(str(exc)) from exc

    return {
        "hierarchy": result["hierarchy"],
        "resolved_hierarchy": result["resolved_hierarchy"],
        "excluded": [],
    }


def build_hierarchy_from_content(blocks, model=None):
    """Pipeline C: construct hierarchy from document content without heading assumptions."""

    try:
        result = infer_unstructured_hierarchy(blocks, model=model)
    except StructureInferenceError as exc:
        raise HierarchyStrategyError(str(exc)) from exc

    return {
        "hierarchy": result["hierarchy"],
        "resolved_hierarchy": result["resolved_hierarchy"],
        "excluded": result.get("excluded", []),
    }


PIPELINE_C_NUM_PREDICT = 4096
_PIPELINE_C_WINDOW_CHARS = 3500


def _complete_without_cutoff(prompt: str, *, model=None) -> str:
    """Collect a full generation so JSON/prose is not truncated mid-sentence."""

    pieces: list[str] = []
    for token in generate_stream(
        prompt,
        model=model,
        options={"num_predict": PIPELINE_C_NUM_PREDICT},
    ):
        if token:
            pieces.append(str(token))
    return "".join(pieces)


def _sentence_safe_windows(chunks: Sequence[Any], *, max_chars: int = _PIPELINE_C_WINDOW_CHARS):
    windows: list[list[Any]] = []
    current: list[Any] = []
    current_chars = 0
    for chunk in chunks:
        text = str(getattr(chunk, "text", "") or "")
        if current and current_chars + len(text) > max_chars:
            windows.append(current)
            current = [chunk]
            current_chars = len(text)
            continue
        current.append(chunk)
        current_chars += len(text)
    if current:
        windows.append(current)
    return windows


def _anchor_from_chunk(title: str, chunk: Any, blocks_by_id: Mapping[str, Mapping[str, Any]]):
    block = None
    for block_id in getattr(chunk, "block_ids", ()) or ():
        block = blocks_by_id.get(block_id)
        if block:
            break
    if block is None:
        raise HierarchyStrategyError("Semantic topic could not be anchored to a source block.")
    coordinates = block.get("coordinates") or {}
    return {
        "topic": title,
        "start_heading": title,
        "start_page": block.get("page") or getattr(chunk, "page_start", 1),
        "start_y": round(float(coordinates.get("y0") or 0), 2),
        "start_font": block.get("font") or 0,
        "start_score": 0,
        "start_index": block.get("order") or getattr(chunk, "document_start_order", 0),
        "start_block_id": block.get("id"),
        "source": "semantic_index",
        "subtopics": [],
    }


def build_hierarchy_from_semantic_index(
    layout,
    *,
    model=None,
    outline_category_mode: str = "auto",
    outline_category_hint: str | None = None,
):
    """Pipeline C: infer topics from a semantic index over raw text, not heading templates.

    Headings from Pipeline A are not used. Chunks are retrieved through the
    semantic index, and generation uses a high token budget so completions
    finish naturally.
    """

    from semantic_context import build_semantic_context

    blocks = list((layout or {}).get("blocks") or [])
    if not blocks:
        raise HierarchyStrategyError("Pipeline C failed: no source text to index.")
    blocks_by_id = {block["id"]: block for block in blocks if block.get("id")}

    try:
        context = build_semantic_context(layout, headings=None, embed_chunks=True)
        embeddings_built = True
    except Exception as exc:
        print(f"Pipeline C embeddings unavailable ({exc}); using lexical document order")
        context = build_semantic_context(layout, headings=None, embed_chunks=False)
        embeddings_built = False

    chunks = context.index.all_chunks()
    if not chunks:
        raise HierarchyStrategyError("Pipeline C failed: semantic index produced no chunks.")

    windows = _sentence_safe_windows(chunks)
    dynamic_state = "No topics extracted yet. Begin from the start of the document."
    chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    merged: list[dict[str, Any]] = []
    seen_titles: set[str] = set()

    for index, window in enumerate(windows, start=1):
        window_text = "\n\n".join(str(chunk.text or "").strip() for chunk in window if chunk.text)
        if not window_text.strip():
            continue
        query = window_text[:500]
        try:
            related = (
                context.search_in_document_order(query, top_k=6)
                if embeddings_built
                else context.search_lexical(query, top_k=6)
            )
        except Exception:
            related = []
        related_block = "\n\n".join(
            f"[{item.chunk_id} p.{item.page_start}] {item.text}"
            for item in related
        ) or "(no additional semantic neighbors)"
        window_ids = ", ".join(chunk.chunk_id for chunk in window)
        category_block = llm_outline_category_instructions(
            outline_category_mode,
            outline_category_hint,
        )
        prompt = f"""
Extract study topics from RAW DOCUMENT TEXT only.

Rules:
- Do not use heading templates, outline numbering, or Pipeline A structure.
- Continue from DYNAMIC CONTEXT STATE so topics complete naturally.
- Never cut a sentence mid-way. Finish each topic in fluent prose.
- Map each topic to one or more chunk_ids from the window or related chunks.
- This is window {index} of {len(windows)}.
- Optional outline category (unit/chapter) may be set per topic via "category".

{category_block}

Return ONLY JSON:
{{"state":"updated running summary","topics":[{{"topic":"...","category":"Unit I","summary":"...","chunk_ids":["c000001"]}}]}}

DYNAMIC CONTEXT STATE:
{dynamic_state}

WINDOW CHUNK IDS: {window_ids}

WINDOW TEXT:
{window_text}

RELATED SEMANTIC CONTEXT:
{related_block}
""".strip()
        try:
            response = _complete_without_cutoff(prompt, model=model)
            payload = parse_llm_json_value(response, stage=f"Pipeline C semantic window {index}")
        except Exception as exc:
            print(f"Pipeline C semantic window {index} failed ({exc})")
            continue
        if isinstance(payload, list):
            payload = {"topics": payload, "state": dynamic_state}
        if not isinstance(payload, dict):
            continue
        dynamic_state = str(payload.get("state") or dynamic_state)
        for record in payload.get("topics") or []:
            if not isinstance(record, dict):
                continue
            title = str(record.get("topic") or "").strip()
            if not title or title.casefold() in seen_titles:
                continue
            chunk_ids = record.get("chunk_ids") or []
            chunk = None
            for chunk_id in chunk_ids:
                chunk = chunk_by_id.get(str(chunk_id))
                if chunk:
                    break
            if chunk is None:
                chunk = window[0]
            try:
                resolved = _anchor_from_chunk(title, chunk, blocks_by_id)
            except HierarchyStrategyError:
                continue
            seen_titles.add(title.casefold())
            hierarchy_row = {"topic": title, "subtopics": []}
            category = str(record.get("category") or "").strip()
            if category:
                hierarchy_row["category"] = category
                resolved["category"] = category
            merged.append({
                "hierarchy": hierarchy_row,
                "resolved": resolved,
            })

    if not merged:
        raise HierarchyStrategyError("Pipeline C semantic stream produced no topics.")

    return {
        "hierarchy": [item["hierarchy"] for item in merged],
        "resolved_hierarchy": [item["resolved"] for item in merged],
        "excluded": [],
        "embeddings_built": embeddings_built,
        "strategy": "semantic_index_dynamic_context",
    }
