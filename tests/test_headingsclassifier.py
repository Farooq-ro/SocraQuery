"""Unit tests for heading classifier candidate selection."""

from pathlib import Path
import sys
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from headingsclassifier import _ordered_candidates


class HeadingClassifierSelectionTests(unittest.TestCase):
    def test_pipeline_a_outline_is_sent_to_llm(self):
        candidates = [
            {"id": "h000000", "text": "UNIT-1", "page": 1, "y": 1, "score": 7, "cues": ["bold"], "document_strength": 5},
            {"id": "h000001", "text": "Introduction to Big Data", "page": 1, "y": 2, "score": 4, "cues": ["bold", "short"], "document_strength": 4},
        ]

        selected = _ordered_candidates(candidates)
        self.assertEqual(len(selected), 2)
        self.assertEqual([item["id"] for item in selected], ["h000000", "h000001"])

    def test_pipeline_b_filters_low_score_candidates(self):
        candidates = [
            {"id": "h000000", "text": "UNIT-1", "page": 1, "y": 1, "score": 7, "cues": ["bold"]},
            {"id": "h000001", "text": "Introduction to Big Data", "page": 1, "y": 2, "score": 4, "cues": ["bold", "short"]},
            {"id": "h000002", "text": "schema.", "page": 1, "y": 3, "score": 1, "cues": ["short"]},
        ]

        selected = _ordered_candidates(candidates)
        self.assertEqual([item["id"] for item in selected], ["h000000", "h000001"])

    def test_document_order_is_preserved(self):
        candidates = [
            {"id": "h000002", "text": "Second", "page": 2, "y": 1, "score": 3},
            {"id": "h000000", "text": "First", "page": 1, "y": 5, "score": 3},
            {"id": "h000001", "text": "Third", "page": 2, "y": 0, "score": 3},
        ]

        selected = _ordered_candidates(candidates)
        self.assertEqual([item["id"] for item in selected], ["h000000", "h000001", "h000002"])


if __name__ == "__main__":
    unittest.main()
