"""Tests for LLM JSON extraction."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm_json_util import parse_llm_json_value
from topicenricher import enrich_topics


class LlmJsonUtilTests(unittest.TestCase):
    def test_stops_before_trailing_explanation(self):
        text = """```json
{
    "topics": [
        {
            "topic": "General Introduction to Database System",
            "importance": 10,
            "difficulty": 1,
            "prerequisites": []
        }
    ]
}
```

**Explanation:**

* The provided topic is foundational.
"""
        parsed = parse_llm_json_value(text, stage="test")
        self.assertEqual(len(parsed["topics"]), 1)
        self.assertEqual(parsed["topics"][0]["topic"], "General Introduction to Database System")


class TopicEnricherParseTests(unittest.TestCase):
    def test_enrich_topics_handles_explanation_after_json(self):
        response = """{
    "topics": [
        {
            "topic": "DBMS",
            "importance": 8,
            "difficulty": 4,
            "prerequisites": []
        }
    ]
}

**Explanation:** foundational topic."""

        from unittest.mock import patch

        hierarchy = [{"topic": "DBMS"}]
        with patch("topicenricher.generate", return_value=response):
            topics = enrich_topics(hierarchy)
        self.assertEqual(len(topics), 1)
        self.assertEqual(topics[0]["topic"], "DBMS")


if __name__ == "__main__":
    unittest.main()
