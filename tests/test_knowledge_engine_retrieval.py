"""Unit tests for KnowledgeEngine semantic retrieval."""

from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from knowledgeEngine import CHAT_RETRIEVAL_TOP_K, KnowledgeEngine
from semantic_context import (
    DocumentSemanticSession,
    IndexedChunk,
    SearchResult,
    SemanticChunk,
    SemanticContext,
    SemanticIndex,
)


class CountingEmbedder:
    def __init__(self):
        self.calls = []

    def __call__(self, input):
        texts = [input] if isinstance(input, str) else list(input)
        self.calls.append(texts)
        return [[1.0, 0.0, 0.0] for _ in texts]


def _sample_chunk(
    chunk_id="c000001",
    text="Hadoop stores large datasets efficiently.",
    heading="Big Data Storage",
    order=1,
):
    return SemanticChunk(
        chunk_id=chunk_id,
        text=text,
        page_start=1,
        page_end=1,
        document_start_order=order,
        document_end_order=order + 1,
        block_ids=("b000001",),
        line_ids=("l000001",),
        heading_id="h000001",
        heading_text=heading,
    )


def _engine_with_chunks(chunks, embedder=None):
    embedder = embedder or CountingEmbedder()
    entries = [IndexedChunk(chunk=chunk, embedding=[1.0, 0.0, 0.0]) for chunk in chunks]
    context = SemanticContext(SemanticIndex(entries), embed_fn=embedder)
    knowledge = KnowledgeEngine()
    knowledge.attach_semantic_context(context, source_key="test-doc")
    return knowledge, context, embedder


class KnowledgeEngineRetrievalTests(unittest.TestCase):
    def test_semantic_retrieval_returns_relevant_context(self):
        knowledge, _, _ = _engine_with_chunks([_sample_chunk()])

        retrieved = knowledge.retrieve_context("Hadoop datasets")

        self.assertTrue(retrieved["found"])
        self.assertIn("DOCUMENT CONTEXT", retrieved["content"])
        self.assertIn("Hadoop stores large datasets efficiently.", retrieved["content"])
        self.assertEqual(retrieved["topics"][0]["topic"], "Big Data Storage")

    def test_top_k_context_is_bounded(self):
        chunks = [
            _sample_chunk(
                chunk_id=f"c{i:06d}",
                text=f"Chunk text {i}",
                heading=f"Heading {i}",
                order=i,
            )
            for i in range(1, 21)
        ]
        knowledge, _, _ = _engine_with_chunks(chunks)

        retrieved = knowledge.retrieve_context("chunk query")

        self.assertTrue(retrieved["found"])
        self.assertEqual(len(retrieved["topics"]), CHAT_RETRIEVAL_TOP_K)
        self.assertEqual(retrieved["content"].count("chunk: c"), CHAT_RETRIEVAL_TOP_K)

    def test_document_embeddings_are_reused(self):
        embedder = CountingEmbedder()
        layout, headings = self._layout_with_headings()
        session = DocumentSemanticSession()

        first = session.get_or_build(layout, headings=headings, embed_fn=embedder)
        second = session.get_or_build(layout, headings=headings, embed_fn=embedder)

        self.assertIs(first, second)
        self.assertEqual(len(embedder.calls), 1)

    def test_query_embedding_skipped_when_lexical_hits_persisted_chunks(self):
        embedder = CountingEmbedder()
        knowledge, _, _ = _engine_with_chunks([_sample_chunk()], embedder=embedder)

        knowledge.retrieve_context("Hadoop datasets")
        knowledge.retrieve_context("Hadoop datasets")

        query_calls = [call for call in embedder.calls if call == ["Hadoop datasets"]]
        self.assertEqual(len(query_calls), 0)

    def test_semantic_failure_falls_back_to_existing_retrieval(self):
        knowledge = KnowledgeEngine()
        knowledge.data = {
            "sections": [
                {
                    "topic": "Big Data",
                    "content": "Big Data refers to large and complex datasets.",
                    "pages": [1],
                }
            ],
            "topics": [],
            "hierarchy": [],
            "clusters": [],
            "subsections": [],
        }
        knowledge.topic_names = ["Big Data"]
        knowledge.build_lookup_tables()

        def failing_embed(_input):
            raise RuntimeError("embedding unavailable")

        chunk = _sample_chunk()
        index = SemanticIndex([IndexedChunk(chunk=chunk, embedding=None, embedding_error="failed")])
        context = SemanticContext(index, embed_fn=failing_embed)
        knowledge.attach_semantic_context(context, source_key="test-doc")

        retrieved = knowledge.retrieve_context("Big Data")

        self.assertTrue(retrieved["found"])
        self.assertIn("large and complex datasets", retrieved["content"])
        self.assertEqual(retrieved["topics"], ["Big Data"])

    def test_no_hit_semantic_retrieval_falls_back(self):
        knowledge = KnowledgeEngine()
        knowledge.data = {
            "sections": [
                {
                    "topic": "Machine Learning",
                    "content": "Machine learning uses data to learn patterns.",
                    "pages": [2],
                }
            ],
            "topics": [],
            "hierarchy": [],
            "clusters": [],
            "subsections": [],
        }
        knowledge.topic_names = ["Machine Learning"]
        knowledge.build_lookup_tables()

        unrelated = _sample_chunk(text="Unrelated geology content.")
        knowledge.attach_semantic_context(
            SemanticContext(
                SemanticIndex([IndexedChunk(chunk=unrelated, embedding=[0.0, 1.0, 0.0])]),
                embed_fn=CountingEmbedder(),
            ),
            source_key="test-doc",
        )

        with patch.object(
            KnowledgeEngine,
            "retrieve_semantic_results",
            return_value=[],
        ):
            retrieved = knowledge.retrieve_context("Machine Learning")

        self.assertTrue(retrieved["found"])
        self.assertIn("learn patterns", retrieved["content"])
        self.assertEqual(retrieved["topics"], ["Machine Learning"])

    def test_retrieve_context_preserves_public_contract(self):
        knowledge, _, _ = _engine_with_chunks([_sample_chunk()])

        retrieved = knowledge.retrieve_context("Hadoop datasets")

        self.assertIn("found", retrieved)
        self.assertIn("topics", retrieved)
        self.assertIn("content", retrieved)
        self.assertIsInstance(retrieved["found"], bool)
        self.assertIsInstance(retrieved["topics"], list)
        self.assertIsInstance(retrieved["content"], str)

    def test_retrieved_context_contains_source_material(self):
        source_text = "Structured data fits neatly into tables and schemas."
        knowledge, _, _ = _engine_with_chunks([
            _sample_chunk(text=source_text, heading="Structured Data"),
        ])

        retrieved = knowledge.retrieve_context("structured tables")

        self.assertIn(source_text, retrieved["content"])

    def test_entire_document_is_not_returned(self):
        chunks = [
            _sample_chunk(
                chunk_id=f"c{i:06d}",
                text=f"Section {i} " + ("x" * 500),
                heading=f"Topic {i}",
                order=i,
            )
            for i in range(1, 51)
        ]
        knowledge, _, _ = _engine_with_chunks(chunks)

        retrieved = knowledge.retrieve_context("section content")

        self.assertTrue(retrieved["found"])
        self.assertLess(len(retrieved["content"]), sum(len(chunk.text) for chunk in chunks))

    def test_repeated_query_uses_query_cache(self):
        embedder = CountingEmbedder()
        knowledge, context, _ = _engine_with_chunks([_sample_chunk()], embedder=embedder)

        context.search("cached question", top_k=3)
        context.search("cached question", top_k=3)

        query_calls = [call for call in embedder.calls if call == ["cached question"]]
        self.assertEqual(len(query_calls), 1)

        knowledge.retrieve_context("cached question")
        knowledge.retrieve_context("cached question")
        query_calls = [call for call in embedder.calls if call == ["cached question"]]
        self.assertEqual(len(query_calls), 1)

    def test_no_semantic_context_and_no_topic_match_returns_not_found(self):
        knowledge = KnowledgeEngine()
        knowledge.data = {
            "sections": [],
            "topics": [],
            "hierarchy": [],
            "clusters": [],
            "subsections": [],
        }
        knowledge.topic_names = []
        knowledge.build_lookup_tables()

        retrieved = knowledge.retrieve_context("unknown topic")

        self.assertFalse(retrieved["found"])
        self.assertEqual(retrieved["topics"], [])
        self.assertEqual(retrieved["content"], "")

    @staticmethod
    def _layout_with_headings():
        blocks = [
            {"id": "b000001", "order": 1, "page": 1, "text": "Types of Digital Data intro"},
            {"id": "b000002", "order": 2, "page": 1, "text": "Structured data details"},
        ]
        lines = [
            {"id": "l000001", "block_id": "b000001", "order": 1, "page": 1, "text": "Types of Digital Data intro"},
        ]
        headings = [
            {
                "id": "h000001",
                "index": 0,
                "text": "Types of Digital Data",
                "block_id": "b000001",
                "page": 1,
                "score": 6,
            },
        ]
        return {"blocks": blocks, "lines": lines, "page_count": 1}, headings


if __name__ == "__main__":
    unittest.main()
