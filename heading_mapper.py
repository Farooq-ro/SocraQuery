"""Heading Mapper: sequential two-pointer reconciliation of headings to PDF candidates.

Phase 1 — order-preserving token matching (>= 0.85).
Phase 2 — optional embedding fallback (cosine >= 0.4) on leftovers only.
Pre-LLM mapping binds outline candidates to PDF headings before generation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from math import sqrt
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

TOKEN_MATCH_THRESHOLD = 0.85
EMBEDDING_MATCH_THRESHOLD = 0.4
_BODY_PREVIEW_CHARS = 500
SNIPPET_CHARS = 250
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def _safe_int(value: Any, default: int = -1) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _document_order_key(item: Mapping[str, Any]) -> tuple[int, int, float]:
    order = item.get("order")
    if order is None:
        order = item.get("index")
    return (
        _safe_int(order, 10**9),
        _safe_int(item.get("page"), 0),
        _safe_float(item.get("y"), 0.0),
    )


def _clean_text(text: Any) -> str:
    """Strip unicode replacement glyphs, control characters, and normalize whitespace."""

    if not text:
        return ""
    cleaned = str(text).replace("\ufffd", "").replace("\u00a0", " ")
    cleaned = _CONTROL_CHAR_RE.sub("", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _token_set(text: Any) -> set[str]:
    return set(_TOKEN_RE.findall(_clean_text(text).lower()))


def token_set_similarity(left: str, right: str) -> float:
    """Jaccard similarity over intersecting alphanumeric word sets."""

    left_tokens = _token_set(left)
    right_tokens = _token_set(right)
    if not left_tokens or not right_tokens:
        return 0.0
    intersection = left_tokens & right_tokens
    union = left_tokens | right_tokens
    return len(intersection) / len(union)


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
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


@dataclass(frozen=True)
class _LhsItem:
    key: str
    label: str
    kind: str
    topic_idx: int
    sub_idx: int | None


@dataclass(frozen=True)
class _RhsItem:
    key: str
    candidate: Dict[str, Any]
    label: str


def _collect_lhs_items(semantic_hierarchy: List[Dict[str, Any]]) -> list[_LhsItem]:
    items: list[_LhsItem] = []
    for topic_idx, item in enumerate(semantic_hierarchy):
        topic_label = _clean_text(item.get("topic", ""))
        if topic_label:
            items.append(_LhsItem(f"t:{topic_idx}", topic_label, "topic", topic_idx, None))
        for sub_idx, semantic_subtopic in enumerate(item.get("subtopics") or []):
            if isinstance(semantic_subtopic, dict):
                label = _clean_text(semantic_subtopic.get("text", ""))
            else:
                label = _clean_text(semantic_subtopic)
            if label:
                items.append(
                    _LhsItem(
                        f"t:{topic_idx}:s:{sub_idx}",
                        label,
                        "subtopic",
                        topic_idx,
                        sub_idx,
                    )
                )
    return items


def _collect_rhs_items(canonical_headings: List[Dict[str, Any]]) -> list[_RhsItem]:
    items: list[_RhsItem] = []
    for candidate in canonical_headings:
        key = str(candidate.get("block_id") or candidate.get("id") or candidate.get("index"))
        label = _clean_text(candidate.get("text", ""))
        if label:
            items.append(_RhsItem(key, candidate, label))
    return sorted(
        items,
        key=lambda item: (
            _safe_int(item.candidate.get("index"), -1),
            _safe_int(item.candidate.get("page"), 0),
            _safe_float(item.candidate.get("y"), 0.0),
        ),
    )


def sequential_two_pointer_match(
    lhs_items: Sequence[_LhsItem],
    rhs_items: Sequence[_RhsItem],
    *,
    score_fn: Callable[[_LhsItem, _RhsItem], float],
    threshold: float,
) -> dict[str, _RhsItem]:
    """Match left items to right items in document order without rewinding.

    For each left heading, scan from the current right pointer forward until a
    score meets ``threshold``. A match consumes both items. Unmatched left
    items are skipped; the right pointer never moves backward.
    """

    matches: dict[str, _RhsItem] = {}
    right_index = 0
    rhs_count = len(rhs_items)
    for lhs in lhs_items:
        found_at = None
        for scan in range(right_index, rhs_count):
            if score_fn(lhs, rhs_items[scan]) >= threshold:
                found_at = scan
                break
        if found_at is None:
            continue
        matches[lhs.key] = rhs_items[found_at]
        right_index = found_at + 1
    return matches


def _token_score(lhs: _LhsItem, rhs: _RhsItem) -> float:
    return token_set_similarity(lhs.label, rhs.label)


def _sequential_token_matches(
    lhs_items: Sequence[_LhsItem],
    rhs_items: Sequence[_RhsItem],
) -> dict[str, _RhsItem]:
    return sequential_two_pointer_match(
        lhs_items,
        rhs_items,
        score_fn=_token_score,
        threshold=TOKEN_MATCH_THRESHOLD,
    )


def _block_index_map(all_raw_blocks: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return {str(block["id"]): index for index, block in enumerate(all_raw_blocks)}


def _slice_body_after_candidate(
    candidate: Mapping[str, Any],
    all_raw_blocks: Sequence[Mapping[str, Any]],
    *,
    next_block_index: int | None,
) -> str:
    indexes = _block_index_map(all_raw_blocks)
    block_id = str(candidate.get("block_id", ""))
    if block_id not in indexes:
        return ""

    start = indexes[block_id] + 1
    end = (next_block_index - 1) if next_block_index is not None else len(all_raw_blocks) - 1
    if end < start:
        return ""

    parts: list[str] = []
    for block in all_raw_blocks[start:end + 1]:
        text = _clean_text(block.get("text", ""))
        if text:
            parts.append(text)
    return "\n\n".join(parts)


def _context_payload_for_rhs(
    rhs_items: Sequence[_RhsItem],
    all_raw_blocks: Sequence[Mapping[str, Any]],
) -> dict[str, str]:
    indexes = _block_index_map(all_raw_blocks)
    ordered = sorted(
        rhs_items,
        key=lambda item: indexes.get(str(item.candidate.get("block_id", "")), 10**9),
    )
    payloads: dict[str, str] = {}
    for position, rhs in enumerate(ordered):
        next_block_index = None
        if position + 1 < len(ordered):
            next_id = str(ordered[position + 1].candidate.get("block_id", ""))
            next_block_index = indexes.get(next_id)
        body = _slice_body_after_candidate(
            rhs.candidate,
            all_raw_blocks,
            next_block_index=next_block_index,
        )
        payloads[rhs.key] = f"{rhs.label}\n\n{body[:_BODY_PREVIEW_CHARS]}"
    return payloads


def _embed_batch(
    texts: Sequence[str],
    embedding_fn: Callable[[str | list[str]], list[list[float]]],
) -> list[list[float]]:
    if not texts:
        return []
    vectors = embedding_fn(list(texts))
    if vectors and isinstance(vectors[0], (int, float)):
        return [list(vectors)]  # type: ignore[arg-type]
    return vectors


def _sequential_embedding_matches(
    lhs_items: Sequence[_LhsItem],
    rhs_items: Sequence[_RhsItem],
    *,
    embedding_fn: Callable[[str | list[str]], list[list[float]]],
    all_raw_blocks: Sequence[Mapping[str, Any]],
    min_cosine: float = EMBEDDING_MATCH_THRESHOLD,
) -> dict[str, _RhsItem]:
    if not lhs_items or not rhs_items:
        return {}

    payloads = _context_payload_for_rhs(rhs_items, all_raw_blocks)
    lhs_texts = [item.label for item in lhs_items]
    rhs_texts = [payloads[item.key] for item in rhs_items]

    lhs_vectors = _embed_batch(lhs_texts, embedding_fn)
    rhs_vectors = _embed_batch(rhs_texts, embedding_fn)
    lhs_index = {item.key: index for index, item in enumerate(lhs_items)}
    rhs_index = {item.key: index for index, item in enumerate(rhs_items)}

    def score_fn(lhs: _LhsItem, rhs: _RhsItem) -> float:
        return cosine_similarity(
            lhs_vectors[lhs_index[lhs.key]],
            rhs_vectors[rhs_index[rhs.key]],
        )

    return sequential_two_pointer_match(
        lhs_items,
        rhs_items,
        score_fn=score_fn,
        threshold=min_cosine,
    )


def _id_matches(
    lhs_items: Sequence[_LhsItem],
    rhs_items: Sequence[_RhsItem],
    semantic_hierarchy: List[Dict[str, Any]],
) -> dict[str, _RhsItem]:
    """Bind hierarchy rows that already carry candidate ids."""

    by_id = {}
    by_block = {}
    for rhs in rhs_items:
        candidate_id = str(rhs.candidate.get("id") or "")
        block_id = str(rhs.candidate.get("block_id") or "")
        if candidate_id:
            by_id[candidate_id] = rhs
        if block_id:
            by_block[block_id] = rhs

    matches: dict[str, _RhsItem] = {}
    used_rhs: set[str] = set()
    for lhs in lhs_items:
        topic = semantic_hierarchy[lhs.topic_idx]
        wanted = None
        if lhs.kind == "topic":
            wanted = topic.get("topic_id") or topic.get("id") or topic.get("start_block_id")
        else:
            sub = (topic.get("subtopics") or [])[lhs.sub_idx]
            if isinstance(sub, dict):
                wanted = sub.get("id") or sub.get("block_id") or sub.get("topic_id")
            else:
                wanted = None
        if not wanted:
            continue
        wanted = str(wanted)
        rhs = by_id.get(wanted) or by_block.get(wanted)
        if rhs is None or rhs.key in used_rhs:
            continue
        matches[lhs.key] = rhs
        used_rhs.add(rhs.key)
    return matches


def reconcile_headings(
    semantic_hierarchy: List[Dict[str, Any]],
    canonical_headings: List[Dict[str, Any]],
    *,
    embedding_fn: Callable[[str | list[str]], list[list[float]]] | None = None,
    all_raw_blocks: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, _RhsItem]:
    """Run id, sequential token, and optional sequential embedding matching."""

    lhs_items = _collect_lhs_items(semantic_hierarchy)
    rhs_items = _collect_rhs_items(canonical_headings)
    matches = _id_matches(lhs_items, rhs_items, semantic_hierarchy)

    lhs_rem = [item for item in lhs_items if item.key not in matches]
    rhs_rem = [item for item in rhs_items if item.key not in {rhs.key for rhs in matches.values()}]
    matches.update(_sequential_token_matches(lhs_rem, rhs_rem))

    lhs_rem = [item for item in lhs_items if item.key not in matches]
    rhs_rem = [item for item in rhs_items if item.key not in {rhs.key for rhs in matches.values()}]

    if (
        embedding_fn is not None
        and all_raw_blocks
        and lhs_rem
        and rhs_rem
    ):
        matches.update(
            _sequential_embedding_matches(
                lhs_rem,
                rhs_rem,
                embedding_fn=embedding_fn,
                all_raw_blocks=all_raw_blocks,
            )
        )

    return matches


def pre_map_headings(
    outline: Sequence[Mapping[str, Any]],
    canonical_headings: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Bind outline headings onto the full PDF heading list before the LLM."""

    if not outline:
        return []

    by_id = {
        str(item.get("id")): dict(item)
        for item in canonical_headings
        if item.get("id") is not None
    }
    mapped: list[dict[str, Any]] = []
    leftover_left: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for item in outline:
        item_id = str(item.get("id") or "")
        if item_id and item_id in by_id and item_id not in used_ids:
            merged = dict(by_id[item_id])
            if item.get("document_strength") is not None:
                merged["document_strength"] = item["document_strength"]
            mapped.append(merged)
            used_ids.add(item_id)
        else:
            leftover_left.append(dict(item))

    if leftover_left:
        remaining_right = [
            item for item in canonical_headings if str(item.get("id") or "") not in used_ids
        ]
        hierarchy = [{"topic": item.get("text", ""), "subtopics": []} for item in leftover_left]
        matches = reconcile_headings(hierarchy, remaining_right)
        for index, item in enumerate(leftover_left):
            rhs = matches.get(f"t:{index}")
            if rhs is None:
                mapped.append(item)
                continue
            merged = dict(rhs.candidate)
            if item.get("document_strength") is not None:
                merged["document_strength"] = item["document_strength"]
            mapped.append(merged)

    mapped.sort(key=_document_order_key)
    return mapped


def attach_heading_snippets(
    candidates: Sequence[Mapping[str, Any]],
    all_raw_blocks: Sequence[Mapping[str, Any]] | None,
    *,
    max_chars: int = SNIPPET_CHARS,
) -> list[dict[str, Any]]:
    """Attach one truncated paragraph after each heading for LLM context."""

    if not all_raw_blocks:
        return [dict(item, snippet="") for item in candidates]

    indexes = _block_index_map(all_raw_blocks)
    ordered = sorted(
        candidates,
        key=lambda item: indexes.get(str(item.get("block_id", "")), 10**9),
    )
    enriched: list[dict[str, Any]] = []
    for position, candidate in enumerate(ordered):
        next_block_index = None
        if position + 1 < len(ordered):
            next_id = str(ordered[position + 1].get("block_id", ""))
            next_block_index = indexes.get(next_id)
        body = _slice_body_after_candidate(
            candidate,
            all_raw_blocks,
            next_block_index=next_block_index,
        )
        snippet = " ".join(body.split())[:max_chars]
        enriched.append(dict(candidate, snippet=snippet))
    return enriched


def hierarchy_from_candidate_ids(
    records: Sequence[Mapping[str, Any]],
    candidates: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Turn LLM topic_id / subtopic_ids records into hierarchy plus metadata."""

    by_id = {str(item.get("id")): item for item in candidates if item.get("id") is not None}
    hierarchy: list[dict[str, Any]] = []
    metadata: list[dict[str, Any]] = []
    used: set[str] = set()
    for record in records:
        if not isinstance(record, dict):
            continue
        topic_id = str(record.get("topic_id") or record.get("id") or "")
        topic_candidate = by_id.get(topic_id)
        if topic_candidate is None or topic_id in used:
            continue
        used.add(topic_id)
        subtopics = []
        for sub_id in record.get("subtopic_ids") or []:
            sub_id = str(sub_id)
            sub = by_id.get(sub_id)
            if sub is None or sub_id in used:
                continue
            used.add(sub_id)
            subtopics.append({
                "text": str(sub.get("text") or "").strip(),
                "id": sub_id,
                "block_id": sub.get("block_id"),
            })
        title = str(topic_candidate.get("text") or "").strip()
        hierarchy.append({
            "topic": title,
            "topic_id": topic_id,
            "subtopics": subtopics,
        })
        metadata.append({
            "topic": title,
            "importance": int(record.get("importance") or 5),
            "difficulty": int(record.get("difficulty") or 5),
            "prerequisites": [
                str(item).strip()
                for item in (record.get("prerequisites") or [])
                if str(item).strip()
            ],
        })
    return hierarchy, metadata


def _candidate_to_subtopic(candidate: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "text": _clean_text(candidate.get("text", "")),
        "page": candidate.get("page"),
        "y": candidate.get("y"),
        "font": candidate.get("font"),
        "score": candidate.get("score"),
        "index": candidate.get("index"),
        "block_id": candidate.get("block_id"),
        "line_id": candidate.get("line_id"),
        "id": candidate.get("id"),
        "x": candidate.get("x"),
        "bold": candidate.get("bold"),
        "cues": list(candidate.get("cues") or []),
    }


def _unresolved_subtopic(label: str) -> Dict[str, Any]:
    return {
        "text": _clean_text(label),
        "page": None,
        "y": None,
        "font": None,
        "score": None,
        "index": None,
        "block_id": None,
        "line_id": None,
        "id": None,
        "x": None,
        "bold": None,
        "cues": [],
    }


def _resolved_topic_fields(rhs: _RhsItem | None, *, fallback_label: str) -> Dict[str, Any]:
    if rhs is None:
        return {
            "topic": fallback_label,
            "start_heading": fallback_label,
            "start_page": None,
            "start_y": None,
            "start_font": None,
            "start_score": None,
            "start_index": None,
            "start_block_id": None,
        }

    candidate = rhs.candidate
    matched_text = _clean_text(candidate.get("text", "")) or fallback_label
    if token_set_similarity(fallback_label, matched_text) >= TOKEN_MATCH_THRESHOLD:
        topic_name = matched_text
    else:
        topic_name = fallback_label
    return {
        "topic": topic_name,
        "start_heading": matched_text,
        "start_page": candidate.get("page"),
        "start_y": candidate.get("y"),
        "start_font": candidate.get("font"),
        "start_score": candidate.get("score"),
        "start_index": candidate.get("index"),
        "start_block_id": candidate.get("block_id"),
    }


def map_hierarchy(
    semantic_hierarchy: List[Dict[str, Any]],
    canonical_headings: List[Dict[str, Any]],
    *,
    embedding_fn: Callable[[str | list[str]], list[list[float]]] | None = None,
    all_raw_blocks: Sequence[Mapping[str, Any]] | None = None,
) -> List[Dict[str, Any]]:
    """Map LLM semantic hierarchy to physical heading candidates."""

    matches = reconcile_headings(
        semantic_hierarchy,
        canonical_headings,
        embedding_fn=embedding_fn,
        all_raw_blocks=all_raw_blocks,
    )

    resolved_hierarchy: list[Dict[str, Any]] = []
    for topic_idx, item in enumerate(semantic_hierarchy):
        topic_label = _clean_text(item.get("topic", ""))
        topic_match = matches.get(f"t:{topic_idx}")
        topic_fields = _resolved_topic_fields(topic_match, fallback_label=topic_label)

        resolved_subtopics = []
        for sub_idx, semantic_subtopic in enumerate(item.get("subtopics") or []):
            if isinstance(semantic_subtopic, dict):
                label = _clean_text(semantic_subtopic.get("text", ""))
            else:
                label = _clean_text(semantic_subtopic)
            if not label:
                continue

            sub_match = matches.get(f"t:{topic_idx}:s:{sub_idx}")
            if sub_match is not None:
                resolved_subtopics.append(_candidate_to_subtopic(sub_match.candidate))
            else:
                resolved_subtopics.append(_unresolved_subtopic(label))

        resolved_hierarchy.append({
            **topic_fields,
            "subtopics": resolved_subtopics,
        })

    return resolved_hierarchy
