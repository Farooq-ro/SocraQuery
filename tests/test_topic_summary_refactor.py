"""Unit tests for deterministic topic summary helpers."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from semantic_context import SemanticChunk, SemanticContext, SemanticIndex, IndexedChunk
from summariser import generate_summary_from_semantic_context
from topicsummary import (
    SHORT_CIRCUIT_WORD_LIMIT,
    summarise_topic,
    summarise_topic_section,
    word_count,
)


def _blocks():
    return [
        {"id": "b000001", "page": 1, "text": "Introduction", "coordinates": {"x0": 0, "y0": 0, "x1": 1, "y1": 1}},
        {"id": "b000002", "page": 1, "text": "Short body text.", "coordinates": {"x0": 0, "y0": 1, "x1": 1, "y1": 2}},
        {"id": "b000003", "page": 2, "text": "More supporting detail.", "coordinates": {"x0": 0, "y0": 2, "x1": 1, "y1": 3}},
    ]


class TopicSummaryTests(unittest.TestCase):
    def test_joins_exact_block_range_without_string_matching(self):
        summary = summarise_topic(
            "Introduction",
            _blocks(),
            start_block_id="b000001",
            end_block_id="b000002",
        )
        self.assertIn("Introduction", summary)
        self.assertIn("Short body text.", summary)

    def test_short_circuits_without_llm_for_small_ranges(self):
        with patch("topicsummary.generate") as mock_generate:
            summary = summarise_topic(
                "Introduction",
                _blocks(),
                start_block_id="b000001",
                end_block_id="b000002",
            )
        self.assertIn("Introduction", summary)
        mock_generate.assert_not_called()

    def test_section_artifact_uses_block_ids(self):
        section = {
            "topic": "Introduction",
            "block_ids": ["b000001", "b000002"],
            "blocks": _blocks()[:2],
            "content": "Introduction\n\nShort body text.",
        }
        summary = summarise_topic_section("Introduction", section)
        self.assertEqual(summary, "Introduction\n\nShort body text.")

    def test_word_count_threshold(self):
        words = " ".join(f"word{i}" for i in range(SHORT_CIRCUIT_WORD_LIMIT))
        self.assertEqual(word_count(words), SHORT_CIRCUIT_WORD_LIMIT)


class SummariserTests(unittest.TestCase):
    def test_uses_semantic_chunks_without_recursive_splitting(self):
        chunk_one = SemanticChunk(
            chunk_id="c000001",
            text="Chunk one about storage systems.",
            page_start=1,
            page_end=1,
            document_start_order=1,
            document_end_order=1,
            block_ids=("b000001",),
        )
        chunk_two = SemanticChunk(
            chunk_id="c000002",
            text="Chunk two about analytics pipelines.",
            page_start=1,
            page_end=1,
            document_start_order=2,
            document_end_order=2,
            block_ids=("b000002",),
        )
        context = SemanticContext(
            SemanticIndex([
                IndexedChunk(chunk=chunk_one, embedding=[1.0]),
                IndexedChunk(chunk=chunk_two, embedding=[1.0]),
            ])
        )

        with patch(
            "summariser.generate",
            side_effect=[
                " ".join(f"alpha{i}" for i in range(200)),
                " ".join(f"beta{i}" for i in range(200)),
                "final summary",
            ],
        ) as mock_generate:
            summary = generate_summary_from_semantic_context(
                context,
                blocks=_blocks(),
                start_block_id="b000001",
                end_block_id="b000002",
                max_words_without_llm=5,
            )

        self.assertEqual(summary, "final summary")
        self.assertEqual(mock_generate.call_count, 3)


if __name__ == "__main__":
    unittest.main()
