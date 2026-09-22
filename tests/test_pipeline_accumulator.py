"""Tests for Pipeline B/C accumulator extract and Python coordinate mapping."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline_accumulator import (
    apply_deterministic_coordinates,
    append_accumulator_line,
    parse_accumulator_lines,
    parse_synthesis_hierarchy,
    read_accumulator,
    reset_accumulator,
    run_accumulator_hierarchy,
    sanitize_field,
)


class AccumulatorFileTests(unittest.TestCase):
    def test_pipe_line_round_trip_and_sanitizes_delimiter(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pipeline_accumulator.txt"
            reset_accumulator(path)
            append_accumulator_line(
                1,
                ["b000001", "b000002"],
                ["Unit | 1", "Types"],
                "doc=bigdata; u1=types",
                path=path,
            )
            text = read_accumulator(path)
            self.assertTrue(path.is_file())
            rows = parse_accumulator_lines(text)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["chunk_index"], "1")
            self.assertEqual(rows[0]["source_block_ids"], "b000001,b000002")
            self.assertNotIn("|", rows[0]["candidate_headings"])
            self.assertIn("Unit / 1", rows[0]["candidate_headings"])

    def test_reset_overwrites_previous_run_but_file_remains(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pipeline_accumulator.txt"
            reset_accumulator(path)
            append_accumulator_line(1, ["b1"], ["Old"], "old", path=path)
            reset_accumulator(path)
            self.assertTrue(path.is_file())
            self.assertEqual(read_accumulator(path), "")
            append_accumulator_line(1, ["b2"], ["New"], "new", path=path)
            self.assertIn("New", read_accumulator(path))

    def test_sanitize_collapses_whitespace(self):
        self.assertEqual(sanitize_field("a\n|\tb"), "a / b")


class SynthesisParseTests(unittest.TestCase):
    def test_parse_titles_without_coordinates(self):
        payload = """[{
            "topic": "Unit I",
            "chunk_index": 1,
            "source_block_id": "b000001",
            "subtopics": [{"text": "Types", "source_block_id": "b000002"}]
        }]"""
        hierarchy = parse_synthesis_hierarchy(payload)
        self.assertEqual(hierarchy[0]["topic"], "Unit I")
        self.assertEqual(hierarchy[0]["start_block_id"], "b000001")
        self.assertNotIn("start_page", hierarchy[0])
        self.assertEqual(hierarchy[0]["subtopics"][0]["text"], "Types")


class DeterministicMappingTests(unittest.TestCase):
    def test_token_map_injects_page_and_y(self):
        hierarchy = [{"topic": "Chapter One", "subtopics": [{"text": "Intro body"}]}]
        blocks = [
            {
                "id": "b000000",
                "page": 2,
                "text": "Chapter One",
                "font": 16.0,
                "coordinates": {"y0": 40.5},
            },
            {
                "id": "b000001",
                "page": 2,
                "text": "Intro body continues here",
                "font": 12.0,
                "coordinates": {"y0": 80.0},
            },
        ]
        pool = [
            {
                "id": "b000000",
                "block_id": "b000000",
                "text": "Chapter One",
                "page": 2,
                "y": 40.5,
                "font": 16.0,
                "score": 0,
                "index": 0,
            },
            {
                "id": "b000001",
                "block_id": "b000001",
                "text": "Intro body continues here",
                "page": 2,
                "y": 80.0,
                "font": 12.0,
                "score": 0,
                "index": 1,
            },
        ]
        resolved = apply_deterministic_coordinates(hierarchy, pool, blocks=blocks)
        self.assertEqual(resolved[0]["start_block_id"], "b000000")
        self.assertEqual(resolved[0]["start_page"], 2)
        self.assertEqual(resolved[0]["start_y"], 40.5)

    def test_block_id_fallback_when_title_differs(self):
        hierarchy = [{
            "topic": "Semantic Label",
            "start_block_id": "b000000",
            "subtopics": [],
        }]
        blocks = [
            {
                "id": "b000000",
                "page": 3,
                "text": "Completely different visible text",
                "coordinates": {"y0": 12.0},
            }
        ]
        resolved = apply_deterministic_coordinates(hierarchy, [], blocks=blocks)
        self.assertEqual(resolved[0]["start_block_id"], "b000000")
        self.assertEqual(resolved[0]["start_page"], 3)
        self.assertEqual(resolved[0]["start_y"], 12.0)


class AccumulatorRunTests(unittest.TestCase):
    def test_sequential_extract_then_one_synthesis(self):
        chunks = [
            [{"id": "b000000", "text": "Chapter One " + ("word " * 40)}],
            [{"id": "b000001", "text": "Chapter Two " + ("word " * 40)}],
        ]
        calls = []

        def fake_generate(prompt, model=None):
            calls.append(prompt)
            if "ACCUMULATOR:" in prompt:
                self.assertIn("1 |", prompt)
                return (
                    '[{"topic":"Chapter One","source_block_id":"b000000","subtopics":[]},'
                    '{"topic":"Chapter Two","source_block_id":"b000001","subtopics":[]}]'
                )
            return '{"h":["Chapter"],"c":"k=v"}'

        pool = [
            {
                "id": "b000000",
                "block_id": "b000000",
                "text": "Chapter One",
                "page": 1,
                "y": 1.0,
                "index": 0,
            },
            {
                "id": "b000001",
                "block_id": "b000001",
                "text": "Chapter Two",
                "page": 2,
                "y": 2.0,
                "index": 1,
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pipeline_accumulator.txt"
            with patch("pipeline_accumulator.generate", side_effect=fake_generate):
                result = run_accumulator_hierarchy(
                    chunks,
                    mapping_pool=pool,
                    path=path,
                )
            self.assertEqual(len(calls), 3)
            self.assertTrue(path.is_file())
            stored = read_accumulator(path)
            self.assertIn("Chapter", stored)
            self.assertEqual(len(parse_accumulator_lines(stored)), 2)
            self.assertEqual(result["resolved_hierarchy"][0]["start_block_id"], "b000000")
            self.assertEqual(result["resolved_hierarchy"][1]["start_page"], 2)


if __name__ == "__main__":
    unittest.main()
