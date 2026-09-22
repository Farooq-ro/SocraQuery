"""Tests for Pipeline C structure inference."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from structurebuilder import (
    infer_unstructured_hierarchy,
    infer_weak_hierarchy,
    _parse_unstructured_inference_response,
)


def _block(index, text, page=1):
    return {
        "id": f"b{index:06d}",
        "page": page,
        "text": text,
        "font": 12.0,
        "coordinates": {"y0": float(index), "y1": float(index) + 10},
    }


def _candidate(index, text):
    return {
        "id": f"h{index:06d}",
        "order": index,
        "text": text,
        "page": 1,
        "y": float(index),
        "font": 14.0,
        "score": 5,
        "block_id": f"b{index:06d}",
        "index": index,
    }


class UnstructuredInferenceTests(unittest.TestCase):
    def test_accepts_json_array_of_topics(self):
        payload = _parse_unstructured_inference_response(
            """[
                {
                    "title": "Intro",
                    "start_block_id": "b000000",
                    "end_block_id": "b000001",
                    "subtopics": []
                }
            ]""",
            "test",
        )
        self.assertEqual(len(payload["topics"]), 1)

    def test_infer_unstructured_with_array_response(self):
        blocks = [
            _block(0, "Chapter One"),
            _block(1, "Body paragraph one."),
            _block(2, "Body paragraph two."),
        ]
        extract = '{"h":["Chapter One"],"c":"ch1=body"}'
        synthesis = '[{"topic":"Chapter One","source_block_id":"b000000","subtopics":[]}]'
        with patch("pipeline_accumulator.generate", side_effect=[extract, synthesis]):
            result = infer_unstructured_hierarchy(blocks)

        self.assertEqual(len(result["resolved_hierarchy"]), 1)
        self.assertEqual(result["resolved_hierarchy"][0]["topic"], "Chapter One")
        self.assertEqual(result["resolved_hierarchy"][0]["start_block_id"], "b000000")
        self.assertEqual(result["resolved_hierarchy"][0]["start_page"], 1)


class WeakInferenceTests(unittest.TestCase):
    def test_infer_weak_hierarchy_from_candidates(self):
        blocks = [
            _block(0, "Unit I"),
            _block(1, "First topic body"),
            _block(2, "Second topic body"),
        ]
        candidates = [
            _candidate(0, "Unit I"),
            _candidate(1, "1. First topic"),
            _candidate(2, "2. Second topic"),
        ]
        extract = '{"h":["Unit I","1. First topic","2. Second topic"],"c":"u1=t1,t2"}'
        synthesis = """[{
            "topic": "Unit I",
            "source_block_id": "b000000",
            "subtopics": [
                {"text": "1. First topic", "source_block_id": "b000001"},
                {"text": "2. Second topic", "source_block_id": "b000002"}
            ]
        }]"""

        with patch("pipeline_accumulator.generate", side_effect=[extract, synthesis]):
            result = infer_weak_hierarchy(candidates, blocks)

        self.assertEqual(result["hierarchy"][0]["topic"], "Unit I")
        self.assertEqual(
            result["hierarchy"][0]["subtopics"],
            ["1. First topic", "2. Second topic"],
        )


if __name__ == "__main__":
    unittest.main()
