"""Deterministic extraction of section content from source-block boundaries."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from pdfprocess import extract_document_blocks
from pipeline_validation import VALID_EXCLUSION_CLASSES

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _sanitize_text(text: Any) -> str:
    """Strip replacement glyphs, control characters, and normalize whitespace."""

    if not text:
        return ""
    cleaned = str(text).replace("\ufffd", "").replace("\u00a0", " ")
    cleaned = _CONTROL_CHAR_RE.sub("", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _normalize_heading_key(text: Any) -> str:
    return _sanitize_text(text).casefold()


def _is_heading_block(block: Mapping[str, Any], heading_title: str, heading_block_id: str | None) -> bool:
    block_id = str(block.get("id", ""))
    if heading_block_id and block_id == heading_block_id:
        return True
    if block.get("is_heading"):
        return True
    if heading_title and _normalize_heading_key(block.get("text")) == _normalize_heading_key(heading_title):
        return True
    return False


def _content_text_for_blocks(
    blocks: Sequence[Mapping[str, Any]],
    *,
    heading_title: str = "",
    heading_block_id: str | None = None,
) -> str:
    """Join body blocks, excluding the heading block itself."""

    parts: list[str] = []
    for block in blocks:
        if _is_heading_block(block, heading_title, heading_block_id):
            continue
        text = _sanitize_text(block.get("text", ""))
        if text:
            parts.append(text)
    return "\n\n".join(parts)


def _blocks_from_pdf_or_layout(pdf_path, layout: dict[str, Any] | None = None):
    """Return source blocks from a pre-loaded layout or by opening the PDF."""

    if layout is not None:
        blocks = layout.get("blocks")
        if not isinstance(blocks, list):
            raise ValueError("layout must contain a 'blocks' list")
        return blocks
    return extract_document_blocks(pdf_path)


def _block_indexes(blocks):
    return {block["id"]: index for index, block in enumerate(blocks)}


def _interpolate_start_indices(hierarchy, blocks):
    """Resolve or topologically interpolate topic start block indices."""

    indexes = _block_indexes(blocks)
    block_count = len(blocks)
    starts: list[int | None] = []

    for topic in hierarchy:
        start_id = topic.get("start_block_id")
        starts.append(indexes.get(start_id) if start_id in indexes else None)

    for position, start in enumerate(starts):
        if start is not None:
            continue

        previous = next(
            (starts[index] for index in range(position - 1, -1, -1) if starts[index] is not None),
            None,
        )
        following = next(
            (starts[index] for index in range(position + 1, len(starts)) if starts[index] is not None),
            None,
        )

        if previous is not None and following is not None:
            starts[position] = min(previous + 1, (previous + following) // 2)
        elif previous is not None:
            starts[position] = min(previous + 1, block_count - 1)
        elif following is not None:
            starts[position] = max(0, following - 1)
        else:
            starts[position] = 0

    return [max(0, min(index, block_count - 1)) for index in starts]


def _topic_ranges(hierarchy, blocks):
    indexes = _block_indexes(blocks)
    start_indices = _interpolate_start_indices(hierarchy, blocks)
    ranges = []

    for position, start in enumerate(start_indices):
        topic = hierarchy[position]
        if topic.get("end_block_id") in indexes:
            end = indexes[topic["end_block_id"]]
        elif position + 1 < len(hierarchy):
            end = start_indices[position + 1] - 1
        else:
            end = len(blocks) - 1
        end = max(start, min(end, len(blocks) - 1))
        ranges.append((start, end))

    return ranges


def _section_from_range(
    topic,
    source_blocks,
    *,
    all_blocks: Sequence[Mapping[str, Any]] | None = None,
    topic_start: int | None = None,
    topic_end: int | None = None,
):
    pages = sorted({block["page"] for block in source_blocks})
    heading_title = topic.get("start_heading") or topic.get("topic") or ""
    heading_block_id = topic.get("start_block_id")

    dual_mode = _build_dual_mode_content(
        topic,
        all_blocks if all_blocks is not None else source_blocks,
        topic_start if topic_start is not None else 0,
        topic_end if topic_end is not None else len(source_blocks) - 1,
        heading_title=heading_title,
        heading_block_id=heading_block_id,
    )

    return {
        "topic": topic["topic"],
        "start_heading": topic["start_heading"],
        "start_page": topic["start_page"],
        "start_y": topic["start_y"],
        "start_index": topic["start_index"],
        "start_block_id": topic["start_block_id"],
        "end_page": pages[-1] if pages else topic.get("start_page"),
        "pages": pages,
        "block_ids": [block["id"] for block in source_blocks],
        "blocks": [
            {
                "id": block["id"],
                "page": block["page"],
                "coordinates": block["coordinates"],
                "is_heading": block["id"] == topic["start_block_id"],
                "text": _sanitize_text(block.get("text", "")),
            }
            for block in source_blocks
        ],
        "content": dual_mode["full_topic_content"],
        "full_topic_content": dual_mode["full_topic_content"],
        "intro_content": dual_mode["intro_content"],
        "subtopics": dual_mode["subtopics"],
    }


def _first_subtopic_start_index(
    topic: Mapping[str, Any],
    indexes: Mapping[str, int],
    *,
    topic_start: int,
    topic_end: int,
) -> int | None:
    for subtopic in topic.get("subtopics") or []:
        start_id = subtopic.get("block_id")
        if start_id not in indexes:
            continue
        start_index = indexes[start_id]
        if topic_start <= start_index <= topic_end:
            return start_index
    return None


def _subtopic_range(
    subtopics: Sequence[Mapping[str, Any]],
    position: int,
    indexes: Mapping[str, int],
    *,
    topic_end: int,
) -> tuple[int, int] | None:
    subtopic = subtopics[position]
    start_id = subtopic.get("block_id")
    if start_id not in indexes:
        return None

    start = indexes[start_id]
    if subtopic.get("end_block_id") in indexes:
        end = indexes[subtopic["end_block_id"]]
    elif position + 1 < len(subtopics):
        next_id = subtopics[position + 1].get("block_id")
        if next_id not in indexes:
            return None
        end = indexes[next_id] - 1
    else:
        end = topic_end

    if end < start:
        end = start
    return start, end


def _build_dual_mode_content(
    topic: Mapping[str, Any],
    blocks: Sequence[Mapping[str, Any]],
    topic_start: int,
    topic_end: int,
    *,
    heading_title: str,
    heading_block_id: str | None,
) -> dict[str, Any]:
    """Assemble full-topic, intro, and nested subtopic slices for dual-mode study."""

    indexes = _block_indexes(blocks)

    first_subtopic_start = _first_subtopic_start_index(
        topic,
        indexes,
        topic_start=topic_start,
        topic_end=topic_end,
    )
    if first_subtopic_start is None:
        intro_end = topic_end
    else:
        intro_end = max(topic_start, first_subtopic_start - 1)

    intro_blocks = blocks[topic_start:intro_end + 1]
    intro_content = _content_text_for_blocks(
        intro_blocks,
        heading_title=heading_title,
        heading_block_id=heading_block_id,
    )

    nested_subtopics: list[dict[str, Any]] = []
    resolved_subtopics = topic.get("subtopics") or []
    for position, subtopic in enumerate(resolved_subtopics):
        sub_range = _subtopic_range(
            resolved_subtopics,
            position,
            indexes,
            topic_end=topic_end,
        )
        if sub_range is None:
            continue

        sub_start, sub_end = sub_range
        if sub_start < topic_start or sub_end > topic_end:
            continue

        sub_blocks = blocks[sub_start:sub_end + 1]
        sub_heading = subtopic.get("text") or ""
        sub_block_id = subtopic.get("block_id")
        sub_pages = sorted({block["page"] for block in sub_blocks})
        nested_subtopics.append({
            "title": sub_heading,
            "start_page": sub_pages[0] if sub_pages else subtopic.get("page"),
            "content": _content_text_for_blocks(
                sub_blocks,
                heading_title=sub_heading,
                heading_block_id=sub_block_id,
            ),
        })

    if nested_subtopics:
        full_parts = [intro_content] if intro_content else []
        full_parts.extend(
            entry["content"]
            for entry in nested_subtopics
            if entry.get("content")
        )
        full_topic_content = "\n\n".join(full_parts)
    else:
        full_topic_content = intro_content

    return {
        "full_topic_content": full_topic_content,
        "intro_content": intro_content,
        "subtopics": nested_subtopics,
    }


def _classification_for_unassigned(block, *, before_first_topic=False):
    text = " ".join(_sanitize_text(block["text"]).lower().split())
    if "table of contents" in text or text == "contents":
        return "table_of_contents"
    if any(marker in text for marker in ("references", "bibliography")):
        return "references" if "references" in text else "bibliography"
    if "acknowledg" in text:
        return "acknowledgements"
    if "appendix" in text:
        return "appendix"
    if "glossary" in text:
        return "glossary"
    if before_first_topic or (block["page"] == 1 and len(text) <= 250):
        return "title_page"
    if len(text) <= 40 and not any(char.isdigit() for char in text):
        return "document_noise"
    return "document_noise"


def _expand_exclusions(explicit_exclusions, blocks, assigned_ids, first_topic_start=None):
    indexes = _block_indexes(blocks)
    excluded = []
    for item in explicit_exclusions or []:
        if not isinstance(item, dict):
            continue
        classification = item.get("classification")
        start_id = item.get("start_block_id")
        end_id = item.get("end_block_id")
        if (
            classification not in VALID_EXCLUSION_CLASSES
            or start_id not in indexes
            or end_id not in indexes
            or indexes[start_id] > indexes[end_id]
        ):
            continue
        for block in blocks[indexes[start_id]:indexes[end_id] + 1]:
            if block["id"] not in assigned_ids:
                excluded.append({
                    "block_id": block["id"],
                    "page": block["page"],
                    "classification": classification,
                })

    excluded_ids = {item["block_id"] for item in excluded}
    for index, block in enumerate(blocks):
        if block["id"] in assigned_ids or block["id"] in excluded_ids:
            continue
        excluded.append({
            "block_id": block["id"],
            "page": block["page"],
            "classification": _classification_for_unassigned(
                block,
                before_first_topic=(
                    first_topic_start is not None and index < first_topic_start
                ),
            ),
        })
    return excluded


def extract_sections_from_blocks(blocks, hierarchy, explicit_exclusions=None):
    """Create non-overlapping topic sections and explicit coverage assignments."""

    sections = []
    assigned_ids = set()
    topic_ranges = _topic_ranges(hierarchy, blocks)
    first_topic_start = topic_ranges[0][0] if topic_ranges else None

    for topic, (start, end) in zip(hierarchy, topic_ranges):
        source_blocks = blocks[start:end + 1]
        section = _section_from_range(
            topic,
            source_blocks,
            all_blocks=blocks,
            topic_start=start,
            topic_end=end,
        )
        sections.append(section)
        assigned_ids.update(section["block_ids"])

    excluded = _expand_exclusions(
        explicit_exclusions,
        blocks,
        assigned_ids,
        first_topic_start=first_topic_start,
    )
    return sections, excluded


def extract_subsections_from_blocks(blocks, hierarchy):
    """Extract subtopic ranges while preserving the established artifact schema."""

    indexes = _block_indexes(blocks)
    topic_ranges = _topic_ranges(hierarchy, blocks)
    subsections = []
    for topic, (_, topic_end) in zip(hierarchy, topic_ranges):
        subtopics = topic.get("subtopics", [])
        for position, subtopic in enumerate(subtopics):
            start_id = subtopic.get("block_id")
            if start_id not in indexes:
                continue
            start = indexes[start_id]
            if subtopic.get("end_block_id") in indexes:
                end = indexes[subtopic["end_block_id"]]
            elif position + 1 < len(subtopics):
                end = indexes[subtopics[position + 1]["block_id"]] - 1
            else:
                end = topic_end
            source_blocks = blocks[start:end + 1]
            heading_title = subtopic.get("text") or ""
            heading_block_id = subtopic.get("block_id")
            subsections.append({
                "topic": topic["topic"],
                "subtopic": subtopic["text"],
                "start_page": subtopic["page"],
                "start_y": subtopic["y"],
                "start_block_id": subtopic["block_id"],
                "pages": sorted({block["page"] for block in source_blocks}),
                "block_ids": [block["id"] for block in source_blocks],
                "content": _content_text_for_blocks(
                    source_blocks,
                    heading_title=heading_title,
                    heading_block_id=heading_block_id,
                ),
            })
    return subsections


class SectionExtractor:
    """Compatibility wrapper for callers that use the former class API."""

    def __init__(self, pdf_path, hierarchy_path=None, output_path=None, layout=None):
        self.pdf_path = pdf_path
        self.hierarchy_path = hierarchy_path
        self.output_path = output_path
        self.layout = layout
        self.hierarchy = None
        self.sections = []

    def _source_blocks(self):
        return _blocks_from_pdf_or_layout(self.pdf_path, self.layout)

    def load_hierarchy(self):
        if self.hierarchy_path is None:
            raise ValueError("hierarchy_path is required for load_hierarchy().")
        with open(self.hierarchy_path, "r", encoding="utf-8") as handle:
            self.hierarchy = json.load(handle)

    def extract(self, hierarchy):
        self.hierarchy = hierarchy
        self.sections, _ = extract_sections_from_blocks(
            self._source_blocks(), hierarchy
        )
        return self.sections

    def extract_subtopics(self, hierarchy):
        return extract_subsections_from_blocks(self._source_blocks(), hierarchy)

    def extract_all(self):
        if self.hierarchy is None:
            raise ValueError("Hierarchy must be loaded before extraction.")
        return self.extract(self.hierarchy)

    def save(self):
        if self.output_path is None:
            raise ValueError("output_path is required for save().")
        Path(self.output_path).write_text(
            json.dumps({"sections": self.sections}, indent=4, ensure_ascii=False),
            encoding="utf-8",
        )

    def run(self):
        self.load_hierarchy()
        self.extract_all()
        self.save()
        return self.sections


def extract_sections(pdf_path, hierarchy, layout: dict[str, Any] | None = None):
    """Extract topic sections from resolved hierarchy boundaries.

    When ``layout`` is supplied, ``layout["blocks"]`` is used directly and the
    PDF is not opened via PyMuPDF.
    """

    return SectionExtractor(pdf_path, layout=layout).extract(hierarchy)


def extract_subsections(pdf_path, hierarchy, layout: dict[str, Any] | None = None):
    """Extract subtopic sections from resolved hierarchy boundaries.

    When ``layout`` is supplied, ``layout["blocks"]`` is used directly and the
    PDF is not opened via PyMuPDF.
    """

    return SectionExtractor(pdf_path, layout=layout).extract_subtopics(hierarchy)
