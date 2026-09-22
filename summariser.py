"""Summarise document content using pre-indexed semantic chunks."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from llm import generate
from semantic_context import SemanticContext, join_semantic_chunks
from topicsummary import SHORT_CIRCUIT_WORD_LIMIT, word_count


def generate_summary(
    text: str | None = None,
    *,
    semantic_context: SemanticContext | None = None,
    blocks: Sequence[Mapping[str, Any]] | None = None,
    start_block_id: str | None = None,
    end_block_id: str | None = None,
    max_words_without_llm: int = SHORT_CIRCUIT_WORD_LIMIT,
) -> str:
    """Summarise content using semantic chunks or a direct text fallback."""

    if semantic_context is not None:
        if blocks is None or start_block_id is None or end_block_id is None:
            raise ValueError(
                "generate_summary requires blocks, start_block_id, and end_block_id "
                "when semantic_context is provided."
            )
        return generate_summary_from_semantic_context(
            semantic_context,
            blocks=blocks,
            start_block_id=start_block_id,
            end_block_id=end_block_id,
            max_words_without_llm=max_words_without_llm,
        )

    if text is None:
        raise ValueError("generate_summary requires text or semantic_context.")

    normalized = text.strip()
    if not normalized:
        return ""
    if word_count(normalized) <= max_words_without_llm:
        return normalized
    return generate(_single_chunk_prompt(normalized))


def generate_summary_from_semantic_context(
    semantic_context: SemanticContext,
    *,
    blocks: Sequence[Mapping[str, Any]],
    start_block_id: str,
    end_block_id: str,
    max_words_without_llm: int = SHORT_CIRCUIT_WORD_LIMIT,
) -> str:
    """Summarise a block range using pre-indexed semantic chunk spans."""

    chunks = semantic_context.chunks_for_block_range(
        blocks,
        start_block_id=start_block_id,
        end_block_id=end_block_id,
    )
    if not chunks:
        return ""

    joined_text = join_semantic_chunks(chunks)
    if not joined_text.strip():
        return ""
    if word_count(joined_text) <= max_words_without_llm:
        return joined_text

    if len(chunks) == 1:
        return generate(_single_chunk_prompt(chunks[0].text))

    chunk_summaries = [
        generate(_single_chunk_prompt(chunk.text))
        for chunk in chunks
    ]
    combined = "\n\n".join(
        summary.strip()
        for summary in chunk_summaries
        if summary and summary.strip()
    )
    if not combined.strip():
        return joined_text
    if word_count(combined) <= max_words_without_llm:
        return combined
    return generate(_combine_prompt(combined))


def _single_chunk_prompt(chunk_text: str) -> str:
    return f"""
Summarise this study material clearly and concisely.

Study material:
{chunk_text}
""".strip()


def _combine_prompt(combined_summaries: str) -> str:
    return f"""
Combine these study summaries into one well-structured summary.

Summaries:
{combined_summaries}
""".strip()
