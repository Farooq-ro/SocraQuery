import json
import re

from document_outline_categories import llm_outline_category_instructions
from llm import generate
from llm_json_util import parse_llm_json_value


class HeadingVerificationError(ValueError):
    """Raised when heading classification returns unusable output."""


def _normalize_text(text):
    text = re.sub(r"^\s*(?:\d+|[ivxlcdm]+)\s*[.)-]\s*", "", str(text).lower())
    return re.sub(r"[^a-z0-9]", "", text)


def _should_send_to_llm(candidate):
    if "document_strength" in candidate:
        return True
    return candidate.get("score", 0) >= 3


def _ordered_candidates(candidates):
    source = [item for item in candidates if _should_send_to_llm(item)]
    if not source:
        source = list(candidates)
    return sorted(
        source,
        key=lambda item: (
            _safe_sort_int(item.get("order"), 10**9),
            _safe_sort_int(item.get("page"), 0),
            _safe_sort_float(item.get("y"), 0.0),
        ),
    )


def _safe_sort_int(value, default=0):
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_sort_float(value, default=0.0):
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _format_heading_candidate(item):
    order = item.get("order", "?")
    text = item.get("text", "")
    return f"[{order}] {text}"


def _allowlist_key_map(candidates):
    mapping = {}
    for item in candidates:
        text = str(item.get("text") or "").strip()
        key = _normalize_text(text)
        if key and key not in mapping:
            mapping[key] = text
    return mapping


def _allowlist_hierarchy(hierarchy, candidates):
    allowed = _allowlist_key_map(candidates)
    cleaned = []
    for item in hierarchy:
        topic_key = _normalize_text(item.get("topic", ""))
        topic = allowed.get(topic_key)
        if not topic:
            continue
        subtopics = []
        seen = set()
        for subtopic in item.get("subtopics") or []:
            sub_key = _normalize_text(subtopic)
            if sub_key == topic_key or sub_key in seen:
                continue
            matched = allowed.get(sub_key)
            if not matched:
                continue
            seen.add(sub_key)
            subtopics.append(matched)
        cleaned.append({"topic": topic, "subtopics": subtopics})
    return cleaned


def _parse_hierarchy_response(response):
    if not response or not str(response).strip():
        raise HeadingVerificationError("Heading classifier returned an empty response.")

    try:
        hierarchy = parse_llm_json_value(response, stage="Heading classifier")
    except ValueError as exc:
        raise HeadingVerificationError(str(exc)) from exc

    if not isinstance(hierarchy, list):
        raise HeadingVerificationError("Heading hierarchy must be a JSON array.")

    normalized = []
    for index, item in enumerate(hierarchy):
        if not isinstance(item, dict):
            continue
        topic = str(item.get("topic", "")).strip()
        if not topic:
            continue
        subtopics = item.get("subtopics", [])
        cleaned_subtopics = [
            s.strip() for s in subtopics if isinstance(s, str) and s.strip()
        ]
        normalized.append({
            "topic": topic,
            "subtopics": cleaned_subtopics,
        })

    return normalized


def _chunk_candidates(candidates, chunk_size=20):
    """Yield successive chunks of size n from candidates."""
    for i in range(0, len(candidates), chunk_size):
        yield candidates[i : i + chunk_size]


def classify_headings_chunk(
    chunk,
    previous_topic=None,
    model=None,
    *,
    outline_category_mode: str = "auto",
    outline_category_hint: str | None = None,
):
    """Process a single batch of headings with context from the prior chunk."""
    heading_list = "\n".join(_format_heading_candidate(item) for item in chunk)
    
    context_str = (
        f"Active Parent Topic from Previous Chunk: \"{previous_topic}\"\n"
        if previous_topic
        else "Active Parent Topic from Previous Chunk: None\n"
    )

    category_block = llm_outline_category_instructions(
        outline_category_mode,
        outline_category_hint,
    )
    prompt = f"""You are a document structure analyzer. Organize the given candidate headings into a study outline.

{context_str}

CANDIDATE HEADINGS:
{heading_list}

{category_block}

RULES:
1. Extract verbatim heading text ONLY. Do NOT include bracketed order numbers (e.g., "[12]").
2. If an active parent topic exists and the initial items belong to it, add them under that parent topic or start a new topic if a main section begins.
3. Preserve the exact input document order.
4. Omit body noise, slide text, table headers, and page footers.
5. Do NOT alter, correct spelling, or rename heading strings.

EXAMPLE INPUT:
[1] UNIT-1
[2] Types of Digital Data
[3] Structured Data

EXAMPLE OUTPUT:
[
    {{
        "topic": "UNIT-1",
        "subtopics": ["Types of Digital Data", "Structured Data"]
    }}
]

Return ONLY valid JSON matching this schema:
[
    {{
        "topic": "<exact candidate heading>",
        "subtopics": ["<exact candidate heading>"]
    }}
]"""

    response = generate(prompt, model=model)
    return _parse_hierarchy_response(response)


def classify_headings(
    candidates,
    chunk_size=20,
    model=None,
    *,
    outline_category_mode: str = "auto",
    outline_category_hint: str | None = None,
):
    """Chunk candidates into batches and aggregate their hierarchies."""
    ordered = _ordered_candidates(candidates)
    if not ordered:
        return []

    print(f"\n Processing {len(ordered)} candidates in chunks of {chunk_size}...\n")

    full_hierarchy = []
    previous_topic = None

    for chunk in _chunk_candidates(ordered, chunk_size=chunk_size):
        try:
            chunk_hierarchy = classify_headings_chunk(
                chunk,
                previous_topic=previous_topic,
                model=model,
                outline_category_mode=outline_category_mode,
                outline_category_hint=outline_category_hint,
            )
            
            # Merge logic for context bridging
            for entry in chunk_hierarchy:
                if (
                    full_hierarchy 
                    and entry["topic"] == previous_topic 
                    and entry["topic"] == full_hierarchy[-1]["topic"]
                ):
                    # Append subtopics to existing active topic
                    full_hierarchy[-1]["subtopics"].extend(entry["subtopics"])
                else:
                    full_hierarchy.append(entry)
                
                previous_topic = entry["topic"]

        except HeadingVerificationError as err:
            print(f"Warning: Chunk failed with error: {err}")
            continue

    return _allowlist_hierarchy(full_hierarchy, ordered)


def _candidate_id(candidate):
    return candidate.get("id") or candidate.get("line_id") or candidate.get("block_id")


def _labels_from_hierarchy(candidates, hierarchy):
    topic_labels = {}
    subtopic_labels = set()

    for item in hierarchy:
        topic_labels[_normalize_text(item["topic"])] = "topic"
        for subtopic in item.get("subtopics", []):
            subtopic_labels.add(_normalize_text(subtopic))

    verified = []
    for candidate in candidates:
        key = _normalize_text(candidate["text"])
        if key in topic_labels:
            label = "topic"
        elif key in subtopic_labels:
            label = "subtopic"
        else:
            label = "noise"
        verified.append({
            "id": _candidate_id(candidate),
            "label": label,
            "confidence": None,
        })

    return verified


def verify_heading_candidates(candidates, model=None):
    if not candidates:
        return {
            "document_quality": "unstructured",
            "candidates": [],
        }

    try:
        hierarchy = classify_headings(candidates, model=model)
    except HeadingVerificationError:
        hierarchy = []

    document_quality = "structured" if hierarchy else "unstructured"

    return {
        "document_quality": document_quality,
        "candidates": _labels_from_hierarchy(candidates, hierarchy),
    }