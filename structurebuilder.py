"""Source-anchored hierarchy construction for all document-processing paths."""

import re

from llm_json_util import parse_llm_json_value
from llm_payload_chunking import block_context_row
from pipeline_accumulator import (
    AccumulatorError,
    blocks_as_mapping_candidates,
    run_accumulator_hierarchy,
)


class StructureInferenceError(ValueError):
    """Raised when inferred structure cannot be anchored to source blocks."""


def _candidate_maps(candidates):
    by_id = {candidate["id"]: candidate for candidate in candidates}
    order = {candidate["id"]: index for index, candidate in enumerate(candidates)}
    return by_id, order


def _block_maps(blocks):
    by_id = {block["id"]: block for block in blocks}
    order = {block["id"]: index for index, block in enumerate(blocks)}
    return by_id, order


def _anchor_from_candidate(candidate, confidence, source="verified_candidate"):
    return {
        "text": candidate["text"],
        "page": candidate["page"],
        "y": candidate["y"],
        "font": candidate["font"],
        "score": candidate["score"],
        "index": candidate["index"],
        "block_id": candidate["block_id"],
        "confidence": confidence,
        "source": source,
    }


def _anchor_from_block(title, block, source="ai_inferred"):
    return {
        "text": title,
        "page": block["page"],
        "y": round(block["coordinates"]["y0"], 2),
        "font": block.get("font", 0.0),
        "score": 0,
        "index": block["id"],
        "block_id": block["id"],
        "confidence": None,
        "source": source,
    }


def _resolved_topic(title, anchor, subtopics, end_block_id=None):
    topic = {
        "topic": title,
        "start_heading": anchor["text"],
        "start_page": anchor["page"],
        "start_y": anchor["y"],
        "start_font": anchor["font"],
        "start_score": anchor["score"],
        "start_index": anchor["index"],
        "start_block_id": anchor["block_id"],
        "source": anchor["source"],
        "confidence": anchor["confidence"],
        "subtopics": subtopics,
    }
    if end_block_id is not None:
        topic["end_block_id"] = end_block_id
    return topic


def _hierarchy_record(title, subtopics):
    return {"topic": title, "subtopics": [item["text"] for item in subtopics]}


def build_structured_hierarchy(candidates, verification):
    """Build hierarchy solely from AI labels and immutable candidate records."""

    candidate_by_id, _ = _candidate_maps(candidates)
    labels = {item["id"]: item for item in verification["candidates"]}
    hierarchy = []
    resolved = []
    current_subtopics = []
    current_anchor = None
    current_title = None

    def finish_topic():
        if current_anchor is None:
            return
        hierarchy.append(_hierarchy_record(current_title, current_subtopics))
        resolved.append(_resolved_topic(current_title, current_anchor, current_subtopics))

    for candidate in candidates:
        label = labels[candidate["id"]]["label"]
        confidence = labels[candidate["id"]]["confidence"]
        if label == "noise":
            continue
        if label == "topic":
            finish_topic()
            current_title = candidate["text"]
            current_anchor = _anchor_from_candidate(candidate, confidence)
            current_subtopics = []
            continue
        if current_anchor is None:
            raise StructureInferenceError(
                f"Orphan subtopic '{candidate['text']}' appears before a topic."
            )
        current_subtopics.append(_anchor_from_candidate(candidate, confidence))

    finish_topic()
    if not resolved:
        raise StructureInferenceError("Structured verification produced no topics.")
    return {"hierarchy": hierarchy, "resolved_hierarchy": resolved}


def _structure_context(
    blocks,
    *,
    max_blocks=350,
    chars_per_block=160,
):
    """Produce ordered block summaries sized for downstream chunking."""

    if not blocks:
        return []

    if len(blocks) > max_blocks:
        step = len(blocks) / max_blocks
        indices = sorted(
            {
                0,
                len(blocks) - 1,
                *{min(len(blocks) - 1, int(step * index)) for index in range(max_blocks)},
            }
        )
        selected = [blocks[index] for index in indices[:max_blocks]]
    else:
        selected = blocks

    return [block_context_row(block) for block in selected]


def _page_summaries(blocks, chars_per_page=500):
    """Compact per-page previews when heading candidates already carry structure."""

    by_page: dict[int, list[str]] = {}
    for block in blocks:
        page = int(block.get("page") or 1)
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


def _parse_json_object(response, stage):
    try:
        payload = parse_llm_json_value(response, stage=stage)
    except ValueError as exc:
        raise StructureInferenceError(str(exc)) from exc
    if not isinstance(payload, dict):
        raise StructureInferenceError(f"{stage} must return a JSON object.")
    return payload


def _parse_weak_inference_response(response, stage):
    try:
        payload = parse_llm_json_value(response, stage=stage)
    except ValueError as exc:
        raise StructureInferenceError(str(exc)) from exc
    if isinstance(payload, list):
        return {"topics": payload}
    if isinstance(payload, dict):
        return payload
    raise StructureInferenceError(f"{stage} must return a JSON object or array.")


def _parse_unstructured_inference_response(response, stage):
    try:
        payload = parse_llm_json_value(response, stage=stage)
    except ValueError as exc:
        raise StructureInferenceError(str(exc)) from exc
    if isinstance(payload, list):
        return {"topics": payload, "excluded": []}
    if isinstance(payload, dict):
        if "topics" in payload:
            return payload
        if payload.get("title") or payload.get("start_block_id"):
            return {"topics": [payload], "excluded": []}
        raise StructureInferenceError(f"{stage} JSON object is missing topics.")
    raise StructureInferenceError(f"{stage} must return a JSON object or array.")


def _resolve_block_id(block_id, block_by_id, blocks):
    if block_id in block_by_id:
        return block_id

    normalized = str(block_id or "").strip().lower()
    for key in block_by_id:
        if key.lower() == normalized:
            return key

    digits = re.findall(r"\d+", normalized)
    if digits:
        target = int(digits[-1])
        clamped = min(max(target, 0), len(blocks) - 1)
        return blocks[clamped]["id"]
    return blocks[0]["id"]


def _build_weak_hierarchy_from_records(records, candidates):
    candidate_by_id, candidate_order = _candidate_maps(candidates)
    used = set()
    previous_order = -1
    hierarchy = []
    resolved = []
    for record in records:
        if not isinstance(record, dict):
            raise StructureInferenceError("Each weak-structure topic must be an object.")
        topic_id = record.get("topic_id")
        if topic_id not in candidate_by_id or topic_id in used:
            raise StructureInferenceError("Weak-structure topic IDs must be unique candidates.")
        if candidate_order[topic_id] <= previous_order:
            raise StructureInferenceError("Weak-structure topics must preserve source order.")
        topic_candidate = candidate_by_id[topic_id]
        topic_anchor = _anchor_from_candidate(topic_candidate, None, "weak_inference")
        used.add(topic_id)
        previous_order = candidate_order[topic_id]

        subtopics = []
        for subtopic_id in record.get("subtopic_ids", []):
            if subtopic_id not in candidate_by_id or subtopic_id in used:
                raise StructureInferenceError("Weak-structure subtopic IDs must be unique candidates.")
            if candidate_order[subtopic_id] <= candidate_order[topic_id]:
                raise StructureInferenceError("A subtopic must follow its parent topic.")
            subtopics.append(_anchor_from_candidate(
                candidate_by_id[subtopic_id], None, "weak_inference"
            ))
            used.add(subtopic_id)

        hierarchy.append(_hierarchy_record(topic_candidate["text"], subtopics))
        resolved.append(_resolved_topic(topic_candidate["text"], topic_anchor, subtopics))

    return {"hierarchy": hierarchy, "resolved_hierarchy": resolved}


def infer_weak_hierarchy(candidates, blocks, model=None):
    """Pipeline C heading-guided path: accumulator extract, then Python coordinates."""

    mapping_pool = list(candidates or []) + blocks_as_mapping_candidates(blocks)
    try:
        result = run_accumulator_hierarchy(
            None,
            mapping_pool=mapping_pool,
            blocks=blocks,
            headings=candidates,
            model=model,
            stage="Pipeline C heading extract",
        )
    except AccumulatorError as exc:
        raise StructureInferenceError(str(exc)) from exc

    if not result.get("hierarchy"):
        raise StructureInferenceError("Weak-structure inference returned no topics.")
    return {
        "hierarchy": result["hierarchy"],
        "resolved_hierarchy": result["resolved_hierarchy"],
        "excluded": [],
    }


def infer_unstructured_hierarchy(blocks, model=None):
    """Pipeline C unstructured path: accumulator extract, then Python coordinates."""

    mapping_pool = blocks_as_mapping_candidates(blocks)
    try:
        result = run_accumulator_hierarchy(
            None,
            mapping_pool=mapping_pool,
            blocks=blocks,
            model=model,
            stage="Pipeline C content extract",
        )
    except AccumulatorError as exc:
        raise StructureInferenceError(str(exc)) from exc

    resolved = result.get("resolved_hierarchy") or []
    if not resolved:
        raise StructureInferenceError("Unstructured inference produced no anchored topics.")
    return {
        "hierarchy": result["hierarchy"],
        "resolved_hierarchy": resolved,
        "excluded": [],
    }
