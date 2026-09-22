"""Category-wide retrieval merges existing per-document retrieve_context."""

from pathlib import Path
import sys
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from category_knowledge import CategoryKnowledge
from chatEngine import ChatEngine


class FakeEngine:
    def __init__(self, context):
        self.context = context
        self.ensure_calls = 0
        self.retrieve_calls = []

    def ensure_semantic_context(self):
        self.ensure_calls += 1
        return None

    def retrieve_context(self, question):
        self.retrieve_calls.append(question)
        return self.context


class CategoryKnowledgeTests(unittest.TestCase):
    def test_merges_member_contexts_with_source_labels(self):
        first = FakeEngine(
            {
                "found": True,
                "topics": [{"topic": "Hadoop"}],
                "content": "Hadoop stores data.",
            }
        )
        second = FakeEngine(
            {
                "found": True,
                "topics": [{"topic": "Spark"}],
                "content": "Spark processes data.",
            }
        )
        facade = CategoryKnowledge(
            [
                ("d1", "notes-a.pdf", first),
                ("d2", "notes-b.pdf", second),
            ]
        )
        result = facade.retrieve_context("What is storage?")
        self.assertTrue(result["found"])
        self.assertIn("SOURCE DOCUMENT: notes-a.pdf", result["content"])
        self.assertIn("Hadoop stores data.", result["content"])
        self.assertIn("Spark processes data.", result["content"])
        self.assertEqual(first.retrieve_calls, ["What is storage?"])
        self.assertEqual(second.retrieve_calls, ["What is storage?"])
        topics = [item["topic"] for item in result["topics"]]
        self.assertIn("notes-a.pdf: Hadoop", topics)
        self.assertIn("notes-b.pdf: Spark", topics)

    def test_chat_engine_uses_merged_retrieval(self):
        facade = CategoryKnowledge(
            [
                (
                    "d1",
                    "one.pdf",
                    FakeEngine(
                        {
                            "found": True,
                            "topics": [{"topic": "Intro"}],
                            "content": "Chapter one.",
                        }
                    ),
                )
            ]
        )
        chat = ChatEngine(facade)
        prompt, context = chat._prepare_turn("Summarize")
        self.assertIn("Chapter one.", context["content"])
        self.assertEqual(chat.last_retrieval, ["one.pdf: Intro"])
        self.assertIn("Chapter one.", prompt)


if __name__ == "__main__":
    unittest.main()
