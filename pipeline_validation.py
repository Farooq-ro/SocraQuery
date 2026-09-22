"""Validation gates for source-anchored SocraQuery knowledge artifacts."""

from collections import Counter

from document_outline_categories import flatten_hierarchy_groups


VALID_EXCLUSION_CLASSES = {
    "title_page",
    "table_of_contents",
    "references",
    "bibliography",
    "appendix",
    "glossary",
    "index",
    "acknowledgements",
    "exercises",
    "document_noise",
}


def _report(errors=None, warnings=None, **extra):
    return {
        "valid": not errors,
        "errors": errors or [],
        "warnings": warnings or [],
        **extra,
    }


def validate_hierarchy(hierarchy, resolved_hierarchy, blocks):
    """Validate hierarchy identity, ordering, and source-anchored boundaries."""

    errors = []
    warnings = []
    block_order = {block["id"]: index for index, block in enumerate(blocks)}
    flat_hierarchy = flatten_hierarchy_groups(hierarchy)
    if not flat_hierarchy or len(flat_hierarchy) != len(resolved_hierarchy):
        errors.append("Hierarchy and resolved hierarchy must contain the same topics.")
        return _report(errors, warnings)

    topic_names = set()
    previous_topic_start = -1
    topic_ranges = []
    for index, (topic, resolved) in enumerate(zip(flat_hierarchy, resolved_hierarchy)):
        title = str(topic.get("topic", "")).strip()
        public_category = str(topic.get("category") or "").strip()
        resolved_category = str(resolved.get("category") or "").strip()
        if public_category and resolved_category and public_category != resolved_category:
            warnings.append(
                f"Outline category mismatch for topic '{title}' at position {index}."
            )
        normalized_title = title.casefold()
        if not title or normalized_title in topic_names:
            errors.append(f"Duplicate or empty topic at position {index}.")
        topic_names.add(normalized_title)

        start_id = resolved.get("start_block_id")
        if start_id not in block_order:
            errors.append(f"Topic '{title}' has no valid source start block.")
            continue
        start = block_order[start_id]
        if start <= previous_topic_start:
            errors.append(f"Topic '{title}' is out of document order.")
        previous_topic_start = start
        end_id = resolved.get("end_block_id")
        end = block_order.get(end_id, len(blocks) - 1)
        if end < start:
            errors.append(f"Topic '{title}' has an invalid end boundary.")
        topic_ranges.append((start, end, title))

        subtopic_names = set()
        previous_subtopic_start = start - 1
        for subtopic in resolved.get("subtopics", []):
            sub_title = str(subtopic.get("text", "")).strip()
            normalized_subtopic = sub_title.casefold()
            if not sub_title or normalized_subtopic in subtopic_names:
                errors.append(f"Topic '{title}' has a duplicate or empty subtopic.")
            subtopic_names.add(normalized_subtopic)
            sub_start_id = subtopic.get("block_id")
            if sub_start_id not in block_order:
                errors.append(f"Subtopic '{sub_title}' has no valid source boundary.")
                continue
            sub_start = block_order[sub_start_id]
            sub_end = block_order.get(subtopic.get("end_block_id"), end)
            if sub_start < start or sub_end > end or sub_start > sub_end:
                errors.append(f"Subtopic '{sub_title}' falls outside '{title}'.")
            if sub_start <= previous_subtopic_start:
                errors.append(f"Subtopics in '{title}' are out of source order.")
            previous_subtopic_start = sub_start

    for index, (current, following) in enumerate(zip(topic_ranges, topic_ranges[1:])):
        if current[1] >= following[0] and "end_block_id" in resolved_hierarchy[index]:
            errors.append(f"Topics '{current[2]}' and '{following[2]}' overlap.")

    if not errors and len(topic_ranges) == 1:
        warnings.append("Only one topic was produced; inspect structure confidence.")
    return _report(errors, warnings, topics=len(flat_hierarchy))


def validate_coverage(sections, blocks, excluded_blocks):
    """Confirm every source block is assigned once or intentionally excluded."""

    errors = []
    warnings = []
    all_ids = {block["id"] for block in blocks}
    section_ids = [block_id for section in sections for block_id in section["block_ids"]]
    excluded_ids = [item["block_id"] for item in excluded_blocks]
    section_counts = Counter(section_ids)
    excluded_counts = Counter(excluded_ids)

    duplicates = [block_id for block_id, count in section_counts.items() if count > 1]
    duplicates += [block_id for block_id, count in excluded_counts.items() if count > 1]
    duplicates += sorted(set(section_ids) & set(excluded_ids))
    if duplicates:
        errors.append("Source blocks are assigned more than once.")

    unknown = (set(section_ids) | set(excluded_ids)) - all_ids
    if unknown:
        errors.append("An assignment references an unknown source block.")

    invalid_exclusions = [
        item["block_id"]
        for item in excluded_blocks
        if item.get("classification") not in VALID_EXCLUSION_CLASSES
    ]
    if invalid_exclusions:
        errors.append("An excluded block has an invalid classification.")

    unclassified = [
        item["block_id"]
        for item in excluded_blocks
        if item.get("classification") == "unclassified"
    ]
    if unclassified:
        errors.append("Meaningful or unknown source blocks were left unclassified.")

    missing = all_ids - set(section_ids) - set(excluded_ids)
    if missing:
        errors.append("Some source blocks are missing from the knowledge base.")

    empty_sections = [section["topic"] for section in sections if not section["content"].strip()]
    if empty_sections:
        errors.append("The pipeline produced an empty topic section.")

    coverage = 0.0
    if all_ids:
        coverage = round(len(set(section_ids)) / len(all_ids), 4)
    if excluded_ids:
        warnings.append(f"{len(set(excluded_ids))} blocks were intentionally excluded.")
    return _report(
        errors,
        warnings,
        total_blocks=len(all_ids),
        section_blocks=len(set(section_ids)),
        excluded_blocks=len(set(excluded_ids)),
        coverage=coverage,
    )
