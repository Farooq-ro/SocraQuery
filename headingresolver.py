import re
from difflib import get_close_matches


def _subtopic_text(subtopic):
    if isinstance(subtopic, dict):
        return str(subtopic.get("text") or subtopic.get("topic") or "").strip()
    return str(subtopic or "").strip()


def normalize(text):
    """Normalize heading text while ignoring common leading list numbers."""
    text = _subtopic_text(text)
    text = re.sub(r"^\s*(?:\d+|[ivxlcdm]+)\s*[.)-]\s*", "", text.lower())
    return re.sub(r"[^a-z0-9]", "", text)


def _position(heading):
    page = heading.get("page")
    y = heading.get("y")
    if page is None:
        page = -1
    if y is None:
        y = -1.0
    try:
        page = int(page)
    except (TypeError, ValueError):
        page = -1
    try:
        y = float(y)
    except (TypeError, ValueError):
        y = -1.0
    return page, y


def _unresolved(text):
    return {
        "text": text,
        "page": None,
        "y": None,
        "font": None,
        "score": None,
        "index": None,
        "block_id": None,
    }


def resolve_heading(
    text,
    normalized_lookup,
    minimum_index=0,
    minimum_position=None,
    maximum_index=None,
    maximum_position=None,
    used_indices=None,
):
    """Resolve one heading to the first valid candidate in document order."""
    label = _subtopic_text(text)
    normalized = normalize(label)
    candidate_keys = [normalized] if normalized in normalized_lookup else []

    if not candidate_keys:
        candidate_keys = get_close_matches(
            normalized,
            normalized_lookup.keys(),
            n=len(normalized_lookup),
            cutoff=0.8,
        )

    for candidate_key in candidate_keys:
        for candidate in normalized_lookup[candidate_key]:
            candidate_index = candidate.get("index")
            if candidate_index is None:
                continue
            if candidate_index < minimum_index:
                continue
            if used_indices is not None and candidate_index in used_indices:
                continue
            if minimum_position is not None and _position(candidate) <= minimum_position:
                continue
            if maximum_index is not None and candidate_index >= maximum_index:
                continue
            if maximum_position is not None and _position(candidate) >= maximum_position:
                continue
            return candidate.copy()

    return _unresolved(label)


def resolve_headings(hierarchy, headings):
    """Attach ordered PDF coordinates to topic and subtopic hierarchy entries.

    Topic and subtopic labels are resolved separately. A topic candidate that
    occurs after its first resolved subtopic cannot be that topic's heading,
    so the documented subtopic fallback is used instead.
    """
    normalized_lookup = {}
    for index, heading in enumerate(headings):
        heading_copy = heading.copy()
        heading_copy["index"] = index
        normalized_lookup.setdefault(normalize(heading["text"]), []).append(
            heading_copy
        )

    anchored_topics = []
    topic_floor = 0
    global_used_indices = set()

    for topic in hierarchy:
        resolved_topic = resolve_heading(
            topic["topic"],
            normalized_lookup,
            minimum_index=topic_floor,
            used_indices=global_used_indices,
        )

        resolved_subtopics = []
        subtopic_floor = topic_floor
        previous_subtopic_position = None
        topic_used_indices = set()

        for subtopic in topic.get("subtopics", []):
            resolved_subtopic = resolve_heading(
                subtopic,
                normalized_lookup,
                minimum_index=subtopic_floor,
                minimum_position=previous_subtopic_position,
                used_indices=global_used_indices,
            )

            if (
                resolved_subtopic["index"] is not None
                and resolved_subtopic["index"] not in topic_used_indices
            ):
                resolved_subtopics.append(resolved_subtopic)
                topic_used_indices.add(resolved_subtopic["index"])
                global_used_indices.add(resolved_subtopic["index"])
                subtopic_floor = resolved_subtopic["index"] + 1
                previous_subtopic_position = _position(resolved_subtopic)
            elif resolved_subtopic["index"] is None:
                resolved_subtopics.append(resolved_subtopic)

        first_resolved_subtopic = next(
            (item for item in resolved_subtopics if item["page"] is not None),
            None,
        )

        if first_resolved_subtopic is not None and (
            resolved_topic["page"] is None
            or _position(resolved_topic) > _position(first_resolved_subtopic)
        ):
            resolved_topic = first_resolved_subtopic

        if resolved_topic["index"] is not None:
            topic_floor = resolved_topic["index"] + 1
            global_used_indices.add(resolved_topic["index"])

        anchored_topics.append((topic, resolved_topic))

    resolved_hierarchy = []
    for topic_index, (topic, resolved_topic) in enumerate(anchored_topics):
        next_topic = (
            anchored_topics[topic_index + 1][1]
            if topic_index + 1 < len(anchored_topics)
            else None
        )
        maximum_index = (
            next_topic["index"] if next_topic and next_topic["index"] is not None else None
        )
        maximum_position = (
            _position(next_topic) if next_topic and next_topic["page"] is not None else None
        )

        resolved_subtopics = []
        subtopic_floor = resolved_topic["index"] or 0
        previous_subtopic_position = None
        topic_used_indices = set()

        for subtopic in topic.get("subtopics", []):
            resolved_subtopic = resolve_heading(
                subtopic,
                normalized_lookup,
                minimum_index=subtopic_floor,
                minimum_position=previous_subtopic_position,
                maximum_index=maximum_index,
                maximum_position=maximum_position,
                used_indices=global_used_indices,
            )

            if (
                resolved_subtopic["index"] is not None
                and resolved_subtopic["index"] not in topic_used_indices
            ):
                resolved_subtopics.append(resolved_subtopic)
                topic_used_indices.add(resolved_subtopic["index"])
                global_used_indices.add(resolved_subtopic["index"])
                subtopic_floor = resolved_subtopic["index"] + 1
                previous_subtopic_position = _position(resolved_subtopic)
            elif resolved_subtopic["index"] is None:
                resolved_subtopics.append(resolved_subtopic)

        start_block_id = resolved_topic.get("block_id")
        if not start_block_id:
            for subtopic in resolved_subtopics:
                if subtopic.get("block_id"):
                    start_block_id = subtopic["block_id"]
                    break

        resolved_hierarchy.append({
            "topic": topic["topic"],
            "start_heading": resolved_topic["text"],
            "start_page": resolved_topic["page"],
            "start_y": resolved_topic["y"],
            "start_font": resolved_topic["font"],
            "start_score": resolved_topic["score"],
            "start_index": resolved_topic["index"],
            "start_block_id": start_block_id,
            "subtopics": resolved_subtopics,
        })

    return resolved_hierarchy
