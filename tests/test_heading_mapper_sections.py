"""Tests for heading mapper floors and section content de-stuttering."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from heading_mapper import (
    attach_heading_snippets,
    hierarchy_from_candidate_ids,
    map_hierarchy,
    pre_map_headings,
    sequential_two_pointer_match,
    token_set_similarity,
    _LhsItem,
    _RhsItem,
)
from sectionextractor import extract_sections_from_blocks, _topic_ranges


def _canonical_headings():
    return [
        {
            "id": "h000001",
            "index": 1,
            "text": "Introduction to BigData",
            "page": 1,
            "y": 100.0,
            "font": 18.0,
            "score": 7,
            "block_id": "b000001",
            "line_id": "l000001",
            "x": 10.0,
            "bold": True,
            "cues": ["bold"],
        },
        {
            "id": "h000002",
            "index": 5,
            "text": "Hadoop",
            "page": 2,
            "y": 120.0,
            "font": 18.0,
            "score": 7,
            "block_id": "b000005",
            "line_id": "l000010",
            "x": 10.0,
            "bold": True,
            "cues": ["bold"],
        },
        {
            "id": "h000003",
            "index": 10,
            "text": "Spark",
            "page": 3,
            "y": 140.0,
            "font": 18.0,
            "score": 7,
            "block_id": "b000010",
            "line_id": "l000020",
            "x": 10.0,
            "bold": True,
            "cues": ["bold"],
        },
    ]


class HeadingMapperTests(unittest.TestCase):
    def test_token_set_similarity_exact_match(self):
        self.assertEqual(token_set_similarity("Hadoop", "Hadoop"), 1.0)

    def test_phase_one_matches_high_overlap_topics(self):
        hierarchy = [{"topic": "Introduction to BigData", "subtopics": []}]
        resolved = map_hierarchy(hierarchy, _canonical_headings())
        self.assertEqual(resolved[0]["start_block_id"], "b000001")

    def test_low_confidence_topic_does_not_force_match(self):
        hierarchy = [
            {"topic": "zzzz unrelated topic name", "subtopics": []},
            {"topic": "Hadoop", "subtopics": []},
        ]
        resolved = map_hierarchy(hierarchy, _canonical_headings())

        self.assertIsNone(resolved[0]["start_block_id"])
        self.assertEqual(resolved[1]["start_block_id"], "b000005")
        self.assertEqual(resolved[1]["topic"], "Hadoop")

    def test_sanitizes_replacement_glyphs(self):
        hierarchy = [{"topic": "Intro\ufffdduction to BigData", "subtopics": []}]
        resolved = map_hierarchy(hierarchy, _canonical_headings())
        self.assertEqual(resolved[0]["topic"], "Introduction to BigData")

    def test_phase_two_embedding_fallback(self):
        hierarchy = [{"topic": "distributed storage framework", "subtopics": []}]
        blocks = [
            {"id": "b000005", "order": 5, "page": 2, "text": "Hadoop"},
            {"id": "b000006", "order": 6, "page": 2, "text": "Hadoop is a framework for distributed storage."},
            {"id": "b000010", "order": 10, "page": 3, "text": "Spark"},
        ]

        def fake_embed(texts):
            vectors = {
                "distributed storage framework": [1.0, 0.0, 0.0],
                "Hadoop\n\nHadoop is a framework for distributed storage.": [0.95, 0.05, 0.0],
                "Spark\n\n": [0.0, 1.0, 0.0],
            }
            if isinstance(texts, str):
                return [vectors.get(texts, [0.0, 0.0, 1.0])]
            return [vectors.get(text, [0.0, 0.0, 1.0]) for text in texts]

        resolved = map_hierarchy(
            hierarchy,
            _canonical_headings(),
            embedding_fn=fake_embed,
            all_raw_blocks=blocks,
        )
        self.assertEqual(resolved[0]["start_block_id"], "b000005")

    def test_subtopics_match_in_phase_one(self):
        hierarchy = [
            {
                "topic": "Introduction to BigData",
                "subtopics": ["Hadoop"],
            }
        ]
        resolved = map_hierarchy(hierarchy, _canonical_headings())
        self.assertEqual(resolved[0]["start_block_id"], "b000001")
        self.assertEqual(resolved[0]["subtopics"][0]["block_id"], "b000005")

    def test_two_pointer_does_not_rewind_after_match(self):
        left = [
            _LhsItem("t:0", "Introduction to BigData", "topic", 0, None),
            _LhsItem("t:1", "Spark", "topic", 1, None),
        ]
        right = [
            _RhsItem("b000001", _canonical_headings()[0], "Introduction to BigData"),
            _RhsItem("b000005", _canonical_headings()[1], "Hadoop"),
            _RhsItem("b000010", _canonical_headings()[2], "Spark"),
        ]
        matches = sequential_two_pointer_match(
            left,
            right,
            score_fn=lambda lhs, rhs: token_set_similarity(lhs.label, rhs.label),
            threshold=0.85,
        )
        self.assertEqual(matches["t:0"].key, "b000001")
        self.assertEqual(matches["t:1"].key, "b000010")

    def test_two_pointer_leaves_unmatchable_headings(self):
        hierarchy = [
            {"topic": "zzzz unrelated topic name", "subtopics": []},
            {"topic": "Hadoop", "subtopics": []},
        ]
        resolved = map_hierarchy(hierarchy, _canonical_headings())
        self.assertIsNone(resolved[0]["start_block_id"])
        self.assertEqual(resolved[1]["start_block_id"], "b000005")

    def test_pre_map_preserves_block_ids(self):
        outline = [{"id": "h000002", "text": "Hadoop", "document_strength": 6}]
        mapped = pre_map_headings(outline, _canonical_headings())
        self.assertEqual(mapped[0]["block_id"], "b000005")
        self.assertEqual(mapped[0]["document_strength"], 6)

    def test_attach_heading_snippets_uses_following_paragraph(self):
        headings = [_canonical_headings()[1]]
        blocks = [
            {"id": "b000005", "page": 2, "text": "Hadoop"},
            {"id": "b000006", "page": 2, "text": "Hadoop is a framework for distributed storage."},
        ]
        enriched = attach_heading_snippets(headings, blocks)
        self.assertIn("distributed storage", enriched[0]["snippet"])

    def test_hierarchy_from_candidate_ids(self):
        records = [{"topic_id": "h000001", "subtopic_ids": ["h000002"], "importance": 8, "difficulty": 3}]
        hierarchy, metadata = hierarchy_from_candidate_ids(records, _canonical_headings())
        self.assertEqual(hierarchy[0]["topic"], "Introduction to BigData")
        self.assertEqual(hierarchy[0]["subtopics"][0]["text"], "Hadoop")
        self.assertEqual(metadata[0]["importance"], 8)


class SectionExtractorStutterTests(unittest.TestCase):
    def test_topic_ranges_interpolate_unmapped_topics(self):
        blocks = [
            {"id": "b000001", "order": 1, "page": 1, "text": "A"},
            {"id": "b000002", "order": 2, "page": 1, "text": "gap"},
            {"id": "b000003", "order": 3, "page": 1, "text": "B"},
            {"id": "b000004", "order": 4, "page": 1, "text": "tail"},
        ]
        hierarchy = [
            {
                "topic": "A",
                "start_heading": "A",
                "start_page": 1,
                "start_y": 1.0,
                "start_index": 1,
                "start_block_id": "b000001",
                "subtopics": [],
            },
            {
                "topic": "Missing",
                "start_heading": "Missing",
                "start_page": None,
                "start_y": None,
                "start_index": None,
                "start_block_id": None,
                "subtopics": [],
            },
            {
                "topic": "B",
                "start_heading": "B",
                "start_page": 1,
                "start_y": 3.0,
                "start_index": 3,
                "start_block_id": "b000003",
                "subtopics": [],
            },
        ]

        ranges = _topic_ranges(hierarchy, blocks)
        self.assertEqual(ranges[0], (0, 0))
        self.assertEqual(ranges[1], (1, 1))
        self.assertEqual(ranges[2], (2, 3))

    def test_section_content_excludes_heading_block(self):
        blocks = [
            {
                "id": "b000001",
                "order": 1,
                "page": 1,
                "text": "Hadoop",
                "coordinates": {"x0": 0, "y0": 0, "x1": 1, "y1": 1},
            },
            {
                "id": "b000002",
                "order": 2,
                "page": 1,
                "text": "Hadoop is a framework for distributed storage.",
                "coordinates": {"x0": 0, "y0": 0, "x1": 1, "y1": 1},
            },
        ]
        hierarchy = [
            {
                "topic": "Hadoop",
                "start_heading": "Hadoop",
                "start_page": 1,
                "start_y": 10.0,
                "start_index": 1,
                "start_block_id": "b000001",
                "subtopics": [],
            }
        ]

        sections, _ = extract_sections_from_blocks(blocks, hierarchy)
        self.assertEqual(sections[0]["content"], "Hadoop is a framework for distributed storage.")
        self.assertNotIn("Hadoop\n\nHadoop", sections[0]["content"])

    def test_dual_mode_section_fields(self):
        blocks = [
            {
                "id": "b000001",
                "order": 1,
                "page": 1,
                "text": "Big Data",
                "coordinates": {"x0": 0, "y0": 0, "x1": 1, "y1": 1},
            },
            {
                "id": "b000002",
                "order": 2,
                "page": 1,
                "text": "Introductory overview of analytics.",
                "coordinates": {"x0": 0, "y0": 0, "x1": 1, "y1": 1},
            },
            {
                "id": "b000003",
                "order": 3,
                "page": 2,
                "text": "Hadoop",
                "coordinates": {"x0": 0, "y0": 0, "x1": 1, "y1": 1},
            },
            {
                "id": "b000004",
                "order": 4,
                "page": 2,
                "text": "Hadoop stores large datasets efficiently.",
                "coordinates": {"x0": 0, "y0": 0, "x1": 1, "y1": 1},
            },
        ]
        hierarchy = [
            {
                "topic": "Big Data",
                "start_heading": "Big Data",
                "start_page": 1,
                "start_y": 10.0,
                "start_index": 1,
                "start_block_id": "b000001",
                "subtopics": [
                    {
                        "text": "Hadoop",
                        "page": 2,
                        "y": 20.0,
                        "block_id": "b000003",
                    }
                ],
            }
        ]

        sections, _ = extract_sections_from_blocks(blocks, hierarchy)
        section = sections[0]

        self.assertEqual(section["end_page"], 2)
        self.assertIn("Introductory overview of analytics.", section["intro_content"])
        self.assertIn("Hadoop stores large datasets efficiently.", section["full_topic_content"])
        self.assertEqual(section["subtopics"][0]["title"], "Hadoop")
        self.assertEqual(
            section["subtopics"][0]["content"],
            "Hadoop stores large datasets efficiently.",
        )
        self.assertNotIn("Hadoop\n\nHadoop", section["full_topic_content"])

    def test_subsection_content_excludes_heading_block(self):
        blocks = [
            {
                "id": "b000001",
                "order": 1,
                "page": 1,
                "text": "Big Data",
                "coordinates": {"x0": 0, "y0": 0, "x1": 1, "y1": 1},
            },
            {
                "id": "b000005",
                "order": 5,
                "page": 2,
                "text": "Spark",
                "coordinates": {"x0": 0, "y0": 0, "x1": 1, "y1": 1},
            },
            {
                "id": "b000006",
                "order": 6,
                "page": 2,
                "text": "Spark processes data in memory.",
                "coordinates": {"x0": 0, "y0": 0, "x1": 1, "y1": 1},
            },
        ]
        hierarchy = [
            {
                "topic": "Big Data",
                "start_heading": "Big Data",
                "start_page": 1,
                "start_y": 10.0,
                "start_index": 1,
                "start_block_id": "b000001",
                "subtopics": [
                    {
                        "text": "Spark",
                        "page": 2,
                        "y": 140.0,
                        "block_id": "b000005",
                    }
                ],
            }
        ]

        from sectionextractor import extract_subsections_from_blocks

        subsections = extract_subsections_from_blocks(blocks, hierarchy)
        self.assertEqual(subsections[0]["content"], "Spark processes data in memory.")


if __name__ == "__main__":
    unittest.main()
