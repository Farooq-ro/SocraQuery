"""Unit tests for heading resolver edge cases."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from headingresolver import normalize, resolve_headings


class HeadingResolverTests(unittest.TestCase):
    def test_normalize_accepts_dict_subtopics(self):
        self.assertEqual(
            normalize({"text": "1. Structured Data"}),
            normalize("1. Structured Data"),
        )

    def test_resolve_headings_does_not_reuse_heading_index(self):
        headings = [
            {"text": "UNIT-1", "page": 1, "y": 1.0, "font": 18, "score": 5, "block_id": "b1"},
            {"text": "Shared Label", "page": 2, "y": 2.0, "font": 14, "score": 4, "block_id": "b2"},
            {"text": "Shared Label", "page": 3, "y": 3.0, "font": 14, "score": 4, "block_id": "b3"},
        ]
        hierarchy = [
            {
                "topic": "UNIT-1",
                "subtopics": ["Shared Label"],
            },
            {
                "topic": "Other Topic",
                "subtopics": ["Shared Label"],
            },
        ]
        resolved = resolve_headings(hierarchy, headings)
        used_indices = [
            sub["index"]
            for topic in resolved
            for sub in topic["subtopics"]
            if sub.get("index") is not None
        ]
        self.assertEqual(len(used_indices), len(set(used_indices)))


if __name__ == "__main__":
    unittest.main()
