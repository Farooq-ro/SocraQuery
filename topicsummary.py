"""Deterministic topic summarisation using exact block ranges."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from llm import generate
from semantic_context import join_blocks_by_range

SHORT_CIRCUIT_WORD_LIMIT = 250
NOT_FOUND_MESSAGE = "topic not found"


def word_count(text: str) -> int:
    return len([token for token in text.split() if token.strip()])


def summarise_topic(
    topic_name: str,
    blocks: Sequence[Mapping[str, Any]],
    *,
    start_block_id: str,
    end_block_id: str,
    max_words_without_llm: int = SHORT_CIRCUIT_WORD_LIMIT,
) -> str:
    """Summarise one topic using an exact block range from section extraction."""

    joined_text = join_blocks_by_range(
        blocks,
        start_block_id=start_block_id,
        end_block_id=end_block_id,
    )
    if not joined_text.strip():
        return NOT_FOUND_MESSAGE
    if word_count(joined_text) <= max_words_without_llm:
        return joined_text
    return _summarise_with_llm(topic_name, joined_text)


def summarise_topic_section(
    topic_name: str,
    section: Mapping[str, Any],
    *,
    max_words_without_llm: int = SHORT_CIRCUIT_WORD_LIMIT,
) -> str:
    """Summarise one topic using a section artifact from ``sectionextractor``."""

    section_blocks = list(section.get("blocks") or [])
    block_ids = list(section.get("block_ids") or [])
    if section_blocks and block_ids:
        return summarise_topic(
            topic_name,
            section_blocks,
            start_block_id=str(block_ids[0]),
            end_block_id=str(block_ids[-1]),
            max_words_without_llm=max_words_without_llm,
        )

    content = str(section.get("content", "")).strip()
    if not content:
        return NOT_FOUND_MESSAGE
    if word_count(content) <= max_words_without_llm:
        return content
    return _summarise_with_llm(topic_name, content)


def _summarise_with_llm(topic_name: str, study_material: str) -> str:
    prompt = f"""
Using ONLY the study material provided below, summarise the topic "{topic_name}".

If the topic is not found, say "{NOT_FOUND_MESSAGE}".

Study material:
{study_material}
""".strip()
    return generate(prompt)
