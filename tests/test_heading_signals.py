"""Tests for per-document heading-signal trust and outline selection."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from heading_signals import (
    analyze_heading_signals,
    is_phrase_fragment,
    select_outline_headings,
)
from headingsclassifier import _allowlist_hierarchy, _ordered_candidates
from heading_mapper import map_hierarchy
from studyengine import StudyEngine


def _line(order, text, *, font=12.0, bold=False, x=60.0, y=10.0, page=1):
    return {
        "id": f"l{order:06d}",
        "order": order,
        "text": text,
        "font": font,
        "bold": bold,
        "x": x,
        "y": y,
        "page": page,
        "block_id": f"b{order:06d}",
    }


def _candidate(order, text, **kwargs):
    item = {
        "id": f"h{order:06d}",
        "order": order,
        "text": text,
        "page": 1,
        "y": float(order),
        "font": kwargs.get("font", 12.0),
        "bold": kwargs.get("bold", False),
        "score": kwargs.get("score", 3),
        "cues": kwargs.get("cues", []),
        "block_id": f"b{order:06d}",
    }
    return item


class HeadingSignalTrustTests(unittest.TestCase):
    def test_high_bold_rate_untrusts_bold(self):
        lines = [
            _line(index, f"Body paragraph line {index} is emphasized", font=12.0, bold=True)
            for index in range(20)
        ]
        lines.append(_line(20, "1. Real Heading", font=16.0, bold=True))
        lines.append(_line(21, "2. Second Heading", font=16.0, bold=True))
        profile = analyze_heading_signals({"lines": lines})
        self.assertFalse(profile["trust"]["bold"])
        self.assertTrue(profile["trust"]["font"])
        self.assertTrue(profile["trust"]["numbering"])

        outline = select_outline_headings(
            [
                _candidate(1, "by", score=3, bold=True, cues=["bold", "short"]),
                _candidate(2, "and", score=3, bold=True, cues=["bold", "short"]),
                _candidate(
                    3,
                    "1. Real Heading",
                    font=16.0,
                    bold=True,
                    score=3,
                    cues=["numbering", "larger_font"],
                ),
            ],
            profile,
        )
        texts = [item["text"] for item in outline]
        self.assertIn("1. Real Heading", texts)
        self.assertNotIn("by", texts)
        self.assertNotIn("and", texts)

    def test_single_font_untrusts_font(self):
        lines = [_line(index, f"Same size body {index}", font=12.0) for index in range(15)]
        lines.append(_line(15, "1. Numbered Title", font=12.0, bold=True))
        lines.append(_line(16, "2. Another Title", font=12.0, bold=True))
        profile = analyze_heading_signals({"lines": lines})
        self.assertFalse(profile["trust"]["font"])
        self.assertTrue(profile["trust"]["numbering"])

        outline = select_outline_headings(
            [
                _candidate(1, "1. Numbered Title", cues=["numbering"], bold=True),
                _candidate(2, "2. Another Title", cues=["numbering"], bold=True),
                _candidate(3, "by", cues=["short"]),
            ],
            profile,
        )
        texts = [item["text"] for item in outline]
        self.assertIn("1. Numbered Title", texts)
        self.assertNotIn("by", texts)

    def test_distinct_font_tiers_trust_font(self):
        lines = [_line(index, f"Body copy {index}", font=12.0) for index in range(20)]
        lines.append(_line(20, "Major Section Title", font=18.0, bold=True))
        profile = analyze_heading_signals({"lines": lines})
        self.assertTrue(profile["trust"]["font"])

        outline = select_outline_headings(
            [
                _candidate(
                    1,
                    "Major Section Title",
                    font=18.0,
                    bold=True,
                    cues=["larger_font", "title_case"],
                ),
                _candidate(2, "by", font=12.0, cues=["short"]),
            ],
            profile,
        )
        self.assertEqual([item["text"] for item in outline], ["Major Section Title"])


class PhraseFragmentTests(unittest.TestCase):
    def test_stopword_fragments(self):
        self.assertTrue(is_phrase_fragment("by"))
        self.assertTrue(is_phrase_fragment("and"))
        self.assertTrue(is_phrase_fragment("the 5"))
        self.assertFalse(is_phrase_fragment("UNIT-1"))
        self.assertFalse(is_phrase_fragment("Spark"))
        self.assertFalse(is_phrase_fragment("Definition of BigData"))


class HeadingClassifierAllowlistTests(unittest.TestCase):
    def test_outline_candidates_are_all_sent(self):
        candidates = [
            _candidate(1, "UNIT-1", score=1),
            _candidate(2, "schema.", score=1),
        ]
        candidates[0]["document_strength"] = 4
        candidates[1]["document_strength"] = 2
        selected = _ordered_candidates(candidates)
        self.assertEqual([item["text"] for item in selected], ["UNIT-1", "schema."])

    def test_pipeline_b_score_floor_unchanged(self):
        candidates = [
            _candidate(1, "UNIT-1", score=7),
            _candidate(2, "schema.", score=1),
        ]
        selected = _ordered_candidates(candidates)
        self.assertEqual([item["text"] for item in selected], ["UNIT-1"])

    def test_invented_topics_are_dropped(self):
        candidates = [
            {"text": "Definition of BigData"},
            {"text": "Evolution of Big data"},
        ]
        hierarchy = [
            {
                "topic": "Discover insights and solve problems faster",
                "subtopics": ["Definition of BigData"],
            },
            {
                "topic": "Definition of BigData",
                "subtopics": ["Made Up Child"],
            },
        ]
        cleaned = _allowlist_hierarchy(hierarchy, candidates)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned[0]["topic"], "Definition of BigData")
        self.assertEqual(cleaned[0]["subtopics"], [])


class HeadingMapperRenameTests(unittest.TestCase):
    def test_does_not_rename_topic_onto_dissimilar_heading(self):
        hierarchy = [{"topic": "Introduction to BDA", "subtopics": []}]
        headings = [
            {
                "id": "h1",
                "index": 1,
                "text": "Discover insights and solve problems faster by analyzing structured and unstructured data",
                "page": 17,
                "y": 1,
                "font": 12,
                "score": 1,
                "block_id": "b000278",
                "line_id": "l1",
                "x": 1,
                "bold": False,
                "cues": ["short"],
            }
        ]
        blocks = [
            {"id": "b000278", "text": "Discover insights and solve problems faster by analyzing structured and unstructured data"},
            {"id": "b000279", "text": "Big data analytics helps teams decide faster."},
        ]

        def fake_embed(texts):
            payload = texts if isinstance(texts, list) else [texts]
            return [[1.0, 0.0] for _ in payload]

        resolved = map_hierarchy(
            hierarchy,
            headings,
            embedding_fn=fake_embed,
            all_raw_blocks=blocks,
        )
        self.assertEqual(resolved[0]["topic"], "Introduction to BDA")
        self.assertNotIn("Discover insights", resolved[0]["topic"])


class FakeKnowledge:
    def __init__(self, rows):
        self.rows = {item["topic"]: item for item in rows}

    def get_topics(self):
        return list(self.rows)

    def topic_exists(self, topic):
        return topic in self.rows

    def get_importance(self, topic):
        return self.rows[topic]["importance"]

    def get_difficulty(self, topic):
        return self.rows[topic]["difficulty"]

    def get_cluster(self, topic):
        return None

    def get_pages(self, topic):
        return []

    def get_subtopics(self, topic):
        return []

    def get_prerequisites(self, topic):
        return self.rows[topic]["prerequisites"]

    def get_related_topics(self, topic):
        return []

    def get_content(self, topic):
        return "word " * 50


class StudyRecommendTests(unittest.TestCase):
    def test_start_topic_is_zero_prereq_highest_importance(self):
        engine = FakeKnowledge(
            [
                {
                    "topic": "Advanced Analytics",
                    "importance": 10,
                    "difficulty": 8,
                    "prerequisites": ["Foundations"],
                },
                {
                    "topic": "Foundations",
                    "importance": 8,
                    "difficulty": 3,
                    "prerequisites": [],
                },
                {
                    "topic": "Side Topic",
                    "importance": 9,
                    "difficulty": 2,
                    "prerequisites": [],
                },
            ]
        )
        study = StudyEngine(engine)
        recommended = study.recommend_topics(limit=1)
        self.assertEqual(recommended[0]["topic"], "Side Topic")

        ordered = study.recommend_topics(limit=3)
        self.assertEqual(ordered[0]["topic"], "Side Topic")
        self.assertNotEqual(ordered[0]["topic"], "Advanced Analytics")


if __name__ == "__main__":
    unittest.main()
