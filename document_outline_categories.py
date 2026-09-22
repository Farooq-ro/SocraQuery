"""Optional outline categories above topics (units, chapters) in document hierarchy."""

from __future__ import annotations

import re
from typing import Any, Literal, Mapping, Sequence

OutlineCategoryMode = Literal["auto", "none", "single", "multiple"]

OUTLINE_CATEGORY_MODES: frozenset[str] = frozenset({"auto", "none", "single", "multiple"})

_OUTLINE_CATEGORY_PREFIX_RE = re.compile(
    r"^\s*(?:unit|chapter|part|module)\s*[-.:]?\s*(?:\d+|[ivxlcdm]+)\s*(?:[.:]\s*|$)",
    re.IGNORECASE,
)

_UNIT_ONLY_RE = re.compile(
    r"^\s*(?:unit|chapter|part|module|section)\s*[-.:]?\s*(?:\d+|[ivxlcdm]+)\s*$",
    re.IGNORECASE,
)

_NUMBERING_RE = re.compile(
    r"^\s*(?:chapter|unit|section|part|module)?\s*(?:\d+(?:\.\d+)*|[ivxlcdm]+)[.)\-:]?\s+",
    re.IGNORECASE,
)


def normalize_outline_category_mode(mode: str | None) -> OutlineCategoryMode:
    value = str(mode or "auto").strip().lower()
    if value not in OUTLINE_CATEGORY_MODES:
        return "auto"
    return value  # type: ignore[return-value]


def is_outline_category_label(text: str) -> bool:
    """True when a heading line is a category boundary, not a study topic."""

    stripped = str(text or "").strip()
    if not stripped:
        return False
    if _UNIT_ONLY_RE.match(stripped):
        return True
    if _OUTLINE_CATEGORY_PREFIX_RE.match(stripped):
        words = stripped.split()
        if len(words) <= 6:
            return True
    lowered = stripped.lower()
    if any(
        lowered.startswith(prefix)
        for prefix in ("unit ", "chapter ", "part ", "module ")
    ):
        if len(stripped.split()) <= 4:
            return True
    if _NUMBERING_RE.match(stripped) and len(stripped.split()) <= 3:
        first = stripped.split()[0].lower()
        if any(token in first for token in ("unit", "chapter", "part", "module")):
            return True
    return False


def _copy_topic_item(item: Mapping[str, Any]) -> dict[str, Any]:
    record = dict(item)
    record["topic"] = str(item.get("topic") or "").strip()
    record["subtopics"] = list(item.get("subtopics") or [])
    return record


def flatten_hierarchy_groups(data: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    """Nested hierarchy.json groups → flat topic list with optional category."""

    if not data:
        return []
    first = data[0]
    if not isinstance(first, dict) or "topics" not in first:
        return [_copy_topic_item(item) for item in data if isinstance(item, dict)]

    flat: list[dict[str, Any]] = []
    for group in data:
        if not isinstance(group, dict):
            continue
        category = str(group.get("category") or "").strip() or None
        for topic in group.get("topics") or []:
            if not isinstance(topic, dict):
                continue
            record = _copy_topic_item(topic)
            if category and not record.get("category"):
                record["category"] = category
            flat.append(record)
    return flat


def nest_hierarchy_groups(flat_topics: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Flat topics with optional category → nested groups for hierarchy.json."""

    if not flat_topics:
        return []
    has_category = any(str(item.get("category") or "").strip() for item in flat_topics)
    if not has_category:
        return [
            {
                "topic": str(item.get("topic") or "").strip(),
                "subtopics": list(item.get("subtopics") or []),
            }
            for item in flat_topics
        ]

    groups: list[dict[str, Any]] = []
    current_category: str | None = None
    bucket: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal bucket, current_category
        if not bucket:
            return
        group: dict[str, Any] = {"topics": bucket}
        if current_category:
            group["category"] = current_category
        groups.append(group)
        bucket = []

    for item in flat_topics:
        cat = str(item.get("category") or "").strip() or None
        if cat != current_category:
            flush()
            current_category = cat
        bucket.append(
            {
                "topic": str(item.get("topic") or "").strip(),
                "subtopics": list(item.get("subtopics") or []),
            }
        )
    flush()
    return groups


def strip_category_boundary_topics(hierarchy: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Remove category-only rows; stamp category on following topics."""

    out: list[dict[str, Any]] = []
    current_category: str | None = None

    for item in hierarchy:
        if not isinstance(item, dict):
            continue
        topic = str(item.get("topic") or "").strip()
        explicit = str(item.get("category") or "").strip() or None

        if is_outline_category_label(topic):
            current_category = topic
            continue

        record = _copy_topic_item(item)
        if explicit:
            record["category"] = explicit
            current_category = explicit
        elif current_category:
            record["category"] = current_category
        out.append(record)

    return out


def enforce_outline_category_mode(
    flat_hierarchy: Sequence[Mapping[str, Any]],
    mode: str | None,
    hint: str | None = None,
) -> list[dict[str, Any]]:
    """Apply user-selected outline category mode after extraction."""

    normalized = normalize_outline_category_mode(mode)
    hint_text = str(hint or "").strip() or None
    result: list[dict[str, Any]] = []

    for item in flat_hierarchy:
        record = _copy_topic_item(item)
        result.append(record)

    if normalized == "none":
        for record in result:
            record.pop("category", None)
        return result

    if normalized == "single":
        label = hint_text
        if not label:
            for record in result:
                if record.get("category"):
                    label = str(record["category"]).strip()
                    break
        if label:
            for record in result:
                record["category"] = label
        return result

    if hint_text and normalized in {"auto", "multiple"}:
        for record in result:
            if not record.get("category"):
                record["category"] = hint_text

    return result


def llm_outline_category_instructions(mode: str | None, hint: str | None = None) -> str:
    """Prompt block for hierarchy LLMs."""

    normalized = normalize_outline_category_mode(mode)
    hint_text = str(hint or "").strip()
    lines = [
        "OUTLINE CATEGORIES (optional level above topics):",
        "- Categories group major divisions (units, chapters, parts). Topics sit under categories.",
        "- Subtopics stay nested under topics only (topic → subtopic).",
    ]
    if normalized == "none":
        lines.append("- User mode: do NOT assign categories; output topics only.")
    elif normalized == "single":
        lines.append("- User mode: use exactly one outline category for the whole document when appropriate.")
        if hint_text:
            lines.append(f"- Prefer this category label when applicable: {hint_text!r}.")
    elif normalized == "multiple":
        lines.append("- User mode: use multiple outline categories when the document has clear units/chapters.")
        if hint_text:
            lines.append(f"- Known unit label to include when relevant: {hint_text!r}.")
    else:
        lines.append("- User mode: auto — assign 0, 1, or several categories only when the document supports them.")
        if hint_text:
            lines.append(f"- User hint (optional): {hint_text!r}.")
    lines.append(
        "- You may set optional \"category\" on each topic, or group as "
        '[{"category":"Unit I","topics":[{"topic":"...","subtopics":[]}]}].'
    )
    return "\n".join(lines)


def finalize_outline_hierarchy(
    raw_hierarchy: Sequence[Mapping[str, Any]],
    mode: str | None = "auto",
    hint: str | None = None,
) -> list[dict[str, Any]]:
    """Flatten nested LLM output, strip boundaries, enforce mode."""

    flat = flatten_hierarchy_groups(raw_hierarchy)
    if not flat and raw_hierarchy:
        flat = strip_category_boundary_topics(raw_hierarchy)
    else:
        flat = strip_category_boundary_topics(flat)
    return enforce_outline_category_mode(flat, mode, hint)


def sync_categories_to_resolved(
    flat_hierarchy: Sequence[Mapping[str, Any]],
    resolved_hierarchy: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Copy category field from flat draft onto resolved rows by index."""

    for index, resolved in enumerate(resolved_hierarchy):
        if index >= len(flat_hierarchy):
            break
        category = flat_hierarchy[index].get("category")
        if category:
            resolved["category"] = category
        else:
            resolved.pop("category", None)
    return resolved_hierarchy


def finalize_outline_with_resolved(
    raw_hierarchy: Sequence[Mapping[str, Any]],
    raw_resolved: Sequence[Mapping[str, Any]],
    mode: str | None = "auto",
    hint: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Finalize flat topics and keep resolved rows aligned."""

    raw_flat = flatten_hierarchy_groups(raw_hierarchy)
    if len(raw_flat) != len(raw_resolved):
        raw_flat = [
            dict(item)
            for item in raw_hierarchy
            if isinstance(item, dict) and item.get("topic")
        ]
    filtered_h: list[dict[str, Any]] = []
    filtered_r: list[dict[str, Any]] = []
    for item_h, item_r in zip(raw_flat, raw_resolved):
        title = str(item_h.get("topic") or item_r.get("topic") or "").strip()
        if is_outline_category_label(title):
            continue
        filtered_h.append(dict(item_h))
        filtered_r.append(dict(item_r))

    flat = finalize_outline_hierarchy(filtered_h, mode, hint)
    resolved = align_resolved_hierarchy(flat, filtered_h, filtered_r)
    sync_categories_to_resolved(flat, resolved)
    return flat, resolved


def align_resolved_hierarchy(
    flat_hierarchy: Sequence[Mapping[str, Any]],
    raw_hierarchy: Sequence[Mapping[str, Any]],
    raw_resolved: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Match resolved rows to finalized flat topics by topic title."""

    resolved_by_topic: dict[str, dict[str, Any]] = {}
    for item in raw_resolved:
        if not isinstance(item, dict):
            continue
        key = str(item.get("topic") or "").casefold()
        if key:
            resolved_by_topic[key] = dict(item)

    aligned: list[dict[str, Any]] = []
    for item in flat_hierarchy:
        key = str(item.get("topic") or "").casefold()
        resolved = resolved_by_topic.get(key)
        if resolved is None:
            continue
        aligned.append(resolved)
    if len(aligned) != len(flat_hierarchy):
        # Fall back to index alignment when titles were normalized in finalize only.
        raw_flat = flatten_hierarchy_groups(raw_hierarchy)
        if len(raw_flat) == len(raw_resolved):
            index_map = {
                str(raw_flat[i].get("topic") or "").casefold(): dict(raw_resolved[i])
                for i in range(len(raw_flat))
                if str(raw_flat[i].get("topic") or "").strip()
            }
            aligned = []
            for item in flat_hierarchy:
                key = str(item.get("topic") or "").casefold()
                if key in index_map:
                    aligned.append(index_map[key])
    return aligned
