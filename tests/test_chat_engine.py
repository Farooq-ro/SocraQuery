"""Unit tests for ChatEngine."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chatEngine import (
    ChatEngine,
    GENERAL_DISCLAIMER,
    GENERAL_SECTION_HEADING,
    MAX_HISTORY_MESSAGES,
    NOT_FOUND_MESSAGE,
    PDF_SECTION_HEADING,
    requests_external_knowledge,
)
from llm import LLMGenerationError


class FakeKnowledgeEngine:
    def __init__(self, context=None):
        self.context = context or {
            "found": True,
            "topics": [{"topic": "Big Data"}],
            "content": "Big Data refers to large and complex datasets.",
        }
        self.retrieve_calls = []
        self.semantic_warmed = 0

    def retrieve_context(self, question):
        self.retrieve_calls.append(question)
        return self.context

    def ensure_semantic_context(self):
        self.semantic_warmed += 1
        return None


class ChatEngineTests(unittest.TestCase):
    def test_requires_supplied_knowledge_engine(self):
        with self.assertRaises(ValueError):
            ChatEngine(None)

    def test_uses_supplied_knowledge_engine(self):
        engine = FakeKnowledgeEngine()
        chat = ChatEngine(engine)
        self.assertIs(chat.engine, engine)

    @patch("chatEngine.generate", return_value=f"{PDF_SECTION_HEADING}\n\nBig Data means large datasets.\n\n{GENERAL_SECTION_HEADING}\n\nNot needed - the PDF covers this question.")
    def test_chat_uses_rag_generation(self, mock_generate):
        engine = FakeKnowledgeEngine()
        chat = ChatEngine(engine)

        answer = chat.chat("What is Big Data?")

        self.assertEqual(engine.retrieve_calls, ["What is Big Data?"])
        self.assertEqual(mock_generate.call_count, 1)
        prompt = mock_generate.call_args.args[0]
        self.assertIn("Big Data refers to large and complex datasets.", prompt)
        self.assertIn("What is Big Data?", prompt)
        self.assertIn(PDF_SECTION_HEADING, prompt)
        self.assertIn(GENERAL_SECTION_HEADING, prompt)
        self.assertIn(GENERAL_DISCLAIMER, prompt)
        self.assertEqual(engine.semantic_warmed, 1)
        self.assertIn("Big Data means large datasets.", answer)
        self.assertIn(PDF_SECTION_HEADING, answer)
        self.assertEqual(mock_generate.call_args.kwargs["options"]["num_predict"], 600)
        self.assertIn("Not needed - the PDF covers this question.", prompt)
        self.assertNotIn("OVERRIDE:", prompt)

    def test_detects_explicit_general_knowledge_request(self):
        self.assertTrue(
            requests_external_knowledge(
                "using general knowledge apart from the pdf give me the examples"
            )
        )
        self.assertFalse(requests_external_knowledge("tell me the examples of big data"))

    @patch("chatEngine.generate", return_value="ok")
    def test_explicit_external_request_overrides_not_needed_rule(self, mock_generate):
        chat = ChatEngine(FakeKnowledgeEngine())
        chat.chat(
            "using general knowledge apart from the pdf give me the examples, "
            "with each example in a different line"
        )
        prompt = mock_generate.call_args.args[0]
        self.assertIn("OVERRIDE:", prompt)
        self.assertIn("Do NOT write \"Not needed - the PDF covers this question.\"", prompt)
        self.assertIn("Honor any formatting the student requested", prompt)

    @patch("chatEngine.generate", return_value="ok")
    def test_concise_mode_sets_num_predict_300(self, mock_generate):
        chat = ChatEngine(FakeKnowledgeEngine())
        chat.chat("What is Big Data?", mode="concise")
        self.assertEqual(mock_generate.call_args.kwargs["options"]["num_predict"], 300)

    @patch("chatEngine.generate", return_value="ok")
    def test_unconstrained_mode_omits_num_predict(self, mock_generate):
        chat = ChatEngine(FakeKnowledgeEngine())
        chat.chat("What is Big Data?", mode="unconstrained")
        self.assertNotIn("num_predict", mock_generate.call_args.kwargs["options"])

    @patch("chatEngine.generate_stream", return_value=iter(["From", " the PDF"]))
    def test_chat_stream_yields_tokens(self, mock_stream):
        chat = ChatEngine(FakeKnowledgeEngine())
        pieces = list(chat.chat_stream("What is Big Data?", mode="standard"))
        self.assertEqual("".join(pieces), "From the PDF")
        self.assertEqual(mock_stream.call_args.kwargs["options"]["num_predict"], 600)
        self.assertEqual(chat.last_retrieval, ["Big Data"])

    @patch("chatEngine.generate_stream", return_value=iter(["ok"]))
    def test_chat_stream_num_predict_override(self, mock_stream):
        chat = ChatEngine(FakeKnowledgeEngine())
        list(chat.chat_stream("What is Big Data?", mode="unconstrained", num_predict=4096))
        self.assertEqual(mock_stream.call_args.kwargs["options"]["num_predict"], 4096)

    @patch("chatEngine.generate", return_value=f"{PDF_SECTION_HEADING}\n\nHadoop is mentioned as storage.\n\n{GENERAL_SECTION_HEADING}\n\n{GENERAL_DISCLAIMER}\nHadoop is a distributed system.")
    def test_chat_with_history(self, mock_generate):
        engine = FakeKnowledgeEngine()
        chat = ChatEngine(engine)
        history = [
            {"role": "user", "content": "What is Big Data?"},
            {"role": "assistant", "content": "It means large datasets."},
        ]

        chat.chat("How does Hadoop relate?", history=history)

        prompt = mock_generate.call_args.args[0]
        self.assertIn("Student: What is Big Data?", prompt)
        self.assertIn("Assistant: It means large datasets.", prompt)
        self.assertIn("How does Hadoop relate?", prompt)
        self.assertEqual(MAX_HISTORY_MESSAGES, 4)

    @patch("chatEngine.generate", return_value=f"{PDF_SECTION_HEADING}\n\n{NOT_FOUND_MESSAGE}\n\n{GENERAL_SECTION_HEADING}\n\n{GENERAL_DISCLAIMER}\nMachine learning finds patterns in data.")
    def test_missing_document_context_still_generates_labeled_answer(self, mock_generate):
        engine = FakeKnowledgeEngine(context={"found": False, "topics": [], "content": ""})
        chat = ChatEngine(engine)

        answer = chat.chat("What is machine learning?")

        prompt = mock_generate.call_args.args[0]
        self.assertIn("no matching passages", prompt)
        self.assertIn("What is machine learning?", prompt)
        self.assertIn(NOT_FOUND_MESSAGE, answer)
        self.assertIn(GENERAL_DISCLAIMER, answer)

    @patch("chatEngine.generate", side_effect=LLMGenerationError("empty"))
    def test_generation_failure_falls_back_to_labeled_pdf_text(self, mock_generate):
        chat = ChatEngine(FakeKnowledgeEngine())
        answer = chat.chat("Explain Big Data")
        self.assertIn(PDF_SECTION_HEADING, answer)
        self.assertIn("large and complex datasets", answer)
        self.assertIn(GENERAL_SECTION_HEADING, answer)
        self.assertIn(GENERAL_DISCLAIMER, answer)

    def test_parse_response_adds_headings_when_model_omits_them(self):
        chat = ChatEngine(FakeKnowledgeEngine())
        answer = chat.parse_response(
            "Big Data is large.",
            context={"content": "Big Data refers to large and complex datasets."},
        )
        self.assertIn(PDF_SECTION_HEADING, answer)
        self.assertIn("Big Data is large.", answer)

    def test_empty_model_response_fallback(self):
        chat = ChatEngine(FakeKnowledgeEngine())
        self.assertIn(
            "large and complex datasets",
            chat.parse_response("", context={"content": "Big Data refers to large and complex datasets."}),
        )
        self.assertIn(NOT_FOUND_MESSAGE, chat.parse_response(None, context={}))

    def test_does_not_import_or_construct_knowledge_engine(self):
        import chatEngine as module

        self.assertFalse(hasattr(module, "KnowledgeEngine"))
        engine = FakeKnowledgeEngine()
        chat = ChatEngine(engine)
        self.assertIs(chat.engine, engine)


if __name__ == "__main__":
    unittest.main()
