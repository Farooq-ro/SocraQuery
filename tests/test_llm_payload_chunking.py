"""Tests for conservative LLM payload chunking."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hierarchy_strategies import cleanup_structured_hierarchy, improve_weak_hierarchy
from llm_payload_chunking import (
    MAX_CHUNK_CHARACTERS,
    build_block_context_chunks,
    chunk_sequence_by_json_budget,
    json_char_length,
    merge_id_hierarchy_records,
)
from structurebuilder import infer_unstructured_hierarchy, infer_weak_hierarchy


def _candidate(index, text="Heading"):
    return {
        "id": f"h{index:06d}",
        "text": f"{text} {index}",
        "page": 1,
        "index": index,
        "y": float(index),
        "font": 14.0,
        "score": 5,
        "block_id": f"b{index:06d}",
    }


class ChunkBudgetTests(unittest.TestCase):
    def test_chunk_sequence_respects_budget(self):
        items = [{"id": f"h{i:06d}", "text": "x" * 200} for i in range(80)]
        chunks = chunk_sequence_by_json_budget(items, reserved_chars=700)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(json_char_length(chunk), MAX_CHUNK_CHARACTERS - 700)

    def test_build_block_context_chunks_splits_large_documents(self):
        blocks = [
            {
                "id": f"b{i:06d}",
                "page": 1,
                "text": f"Block body content number {i} " + ("detail " * 40),
            }
            for i in range(120)
        ]
        chunks = build_block_context_chunks(blocks)
        self.assertGreater(len(chunks), 1)

    def test_merge_id_records_deduplicates_across_chunks(self):
        used: set[str] = set()
        first = merge_id_hierarchy_records(
            [{"topic_id": "h000001", "subtopic_ids": ["h000002"]}],
            used,
        )
        second = merge_id_hierarchy_records(
            [{"topic_id": "h000001", "subtopic_ids": ["h000003"]}, {"topic_id": "h000004", "subtopic_ids": []}],
            used,
        )
        self.assertEqual(len(first), 1)
        self.assertEqual(len(second), 1)
        self.assertEqual(second[0]["topic_id"], "h000004")


class PipelineChunkingIntegrationTests(unittest.TestCase):
    def test_pipeline_a_cleanup_iterates_chunks(self):
        candidates = [
            _candidate(i, text="Topic " + ("section " * 30))
            for i in range(60)
        ]
        draft = [{"topic": "Topic 0", "subtopics": []}]
        response = '[{"topic_id":"h000000","subtopic_ids":[]}]'
        with patch("hierarchy_strategies.generate", return_value=response) as generate_mock:
            cleanup_structured_hierarchy(candidates, draft)
        self.assertGreater(generate_mock.call_count, 1)

    def test_pipeline_a_passes_prior_context_to_later_chunks(self):
        candidates = [
            _candidate(i, text="Topic " + ("section " * 30))
            for i in range(60)
        ]
        draft = [{"topic": "Topic 0", "subtopics": []}]
        response = '[{"topic_id":"h000000","subtopic_ids":["h000001"]}]'
        with patch("hierarchy_strategies.generate", return_value=response) as generate_mock:
            cleanup_structured_hierarchy(candidates, draft)
        prompts = [call.args[0] for call in generate_mock.call_args_list]
        self.assertGreater(len(prompts), 1)
        self.assertNotIn("PRIOR CHUNK DECISIONS", prompts[0])
        self.assertIn("PRIOR CHUNK DECISIONS", prompts[1])
        self.assertIn("h000001", prompts[1])
        self.assertIn("CONTINUITY", prompts[1])

    def test_pipeline_b_improve_iterates_chunks(self):
        candidates = [
            {
                "id": f"h{i:06d}",
                "text": f"Heading {i}",
                "page": 1,
                "block_id": f"b{i:06d}",
                "snippet": "Body " * 40,
            }
            for i in range(50)
        ]

        def fake_generate(prompt, model=None):
            if "ACCUMULATOR:" in prompt:
                return '[{"topic":"Heading 0","source_block_id":"b000000","subtopics":[]}]'
            return '{"h":["Heading 0"],"c":"k=v"}'

        with patch("pipeline_accumulator.generate", side_effect=fake_generate) as generate_mock:
            improve_weak_hierarchy(candidates, draft_hierarchy=[])
        self.assertGreater(generate_mock.call_count, 1)
        self.assertTrue(any("ACCUMULATOR:" in call.args[0] for call in generate_mock.call_args_list))

    def test_pipeline_c_unstructured_iterates_chunks(self):
        blocks = [
            {
                "id": f"b{i:06d}",
                "page": 1,
                "text": f"Paragraph {i} " + ("word " * 80),
                "font": 12.0,
                "coordinates": {"y0": float(i), "y1": float(i) + 10},
            }
            for i in range(100)
        ]

        def fake_generate(prompt, model=None):
            if "ACCUMULATOR:" in prompt:
                return '[{"topic":"Paragraph 0","source_block_id":"b000000","subtopics":[]}]'
            return '{"h":["Paragraph 0"],"c":"p0=body"}'

        with patch("pipeline_accumulator.generate", side_effect=fake_generate) as generate_mock:
            result = infer_unstructured_hierarchy(blocks)
        self.assertGreater(generate_mock.call_count, 1)
        self.assertEqual(len(result["resolved_hierarchy"]), 1)
        self.assertEqual(result["resolved_hierarchy"][0]["start_block_id"], "b000000")
        self.assertEqual(result["resolved_hierarchy"][0]["start_page"], 1)

    def test_pipeline_c_heading_guided_iterates_chunks(self):
        candidates = [
            _candidate(i, text="Heading " + ("label " * 25))
            for i in range(50)
        ]
        blocks = [
            {
                "id": f"b{i:06d}",
                "page": 1,
                "text": f"Body {i}",
                "coordinates": {"y0": float(i), "y1": float(i) + 10},
            }
            for i in range(50)
        ]

        def fake_generate(prompt, model=None):
            if "ACCUMULATOR:" in prompt:
                return '[{"topic":"Heading label label label label label label label label label label label label label label label label label label label label label label label label label 0","source_block_id":"b000000","subtopics":[]}]'
            return '{"h":["Heading 0"],"c":"h=0"}'

        with patch("pipeline_accumulator.generate", side_effect=fake_generate) as generate_mock:
            result = infer_weak_hierarchy(candidates, blocks)
        self.assertGreater(generate_mock.call_count, 1)
        self.assertEqual(len(result["resolved_hierarchy"]), 1)


if __name__ == "__main__":
    unittest.main()
