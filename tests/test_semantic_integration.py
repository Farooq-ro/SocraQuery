"""Integration tests for semantic-context reuse across SocraQuery."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from knowledgeEngine import KnowledgeEngine
from semantic_context import (
    DocumentSemanticSession,
    IndexedChunk,
    SearchResult,
    SemanticChunk,
    SemanticContext,
    SemanticIndex,
    format_llm_document_context,
    index_chunks,
)


class FakeEmbedder:
    def __call__(self, input):
        texts = [input] if isinstance(input, str) else list(input)
        return [[1.0, 0.0, 0.0] for _ in texts]


def _sample_chunk(chunk_id="c000001", text="Types of Digital Data", heading="Types of Digital Data"):
    return SemanticChunk(
        chunk_id=chunk_id,
        text=text,
        page_start=1,
        page_end=1,
        document_start_order=1,
        document_end_order=2,
        block_ids=("b000001",),
        line_ids=("l000001",),
        heading_id="h000001",
        heading_text=heading,
    )


class SemanticIntegrationTests(unittest.TestCase):
    def test_document_semantic_session_reuses_context(self):
        layout, headings = self._layout_with_headings()
        session = DocumentSemanticSession()

        first = session.get_or_build(layout, headings=headings, embed_fn=FakeEmbedder())
        second = session.get_or_build(layout, headings=headings, embed_fn=FakeEmbedder())

        self.assertIs(first, second)
        self.assertTrue(session.available)

    def test_knowledge_engine_reuses_attached_session(self):
        session = DocumentSemanticSession()
        knowledge = KnowledgeEngine(semantic_session=session)
        chunk = _sample_chunk()
        index = SemanticIndex([IndexedChunk(chunk=chunk, embedding=[1.0, 0.0, 0.0])])
        context = SemanticContext(index, embed_fn=FakeEmbedder())

        knowledge.attach_semantic_context(context, source_key="test-doc")
        self.assertIs(knowledge.ensure_semantic_context(), context)

    def test_format_llm_document_context_preserves_metadata(self):
        result = SearchResult.from_chunk(_sample_chunk(), 0.95)
        formatted = format_llm_document_context([result])

        self.assertIn("DOCUMENT CONTEXT", formatted)
        self.assertIn("heading: Types of Digital Data", formatted)
        self.assertIn("blocks: b000001", formatted)
        self.assertIn("Types of Digital Data", formatted)

    def test_embedding_failure_preserves_chunks_in_session(self):
        layout, headings = self._layout_with_headings()

        def failing_embed(_input):
            raise RuntimeError("embedding unavailable")

        session = DocumentSemanticSession()
        context = session.get_or_build(layout, headings=headings, embed_fn=failing_embed)

        self.assertGreaterEqual(len(context.all_chunks()), 2)
        self.assertEqual(
            len(context.index.failed_embeddings()),
            len(context.all_chunks()),
        )
        with self.assertRaises(RuntimeError):
            context.search("Types of Digital Data")

    def test_knowledge_engine_retrieve_context_uses_semantic_results(self):
        knowledge = KnowledgeEngine()
        chunk = _sample_chunk(text="Hadoop stores large datasets efficiently.")
        index = SemanticIndex([IndexedChunk(chunk=chunk, embedding=[1.0, 0.0, 0.0])])
        knowledge.attach_semantic_context(
            SemanticContext(index, embed_fn=FakeEmbedder()),
            source_key="test-doc",
        )

        retrieved = knowledge.retrieve_context("Hadoop datasets")

        self.assertTrue(retrieved["found"])
        self.assertIn("DOCUMENT CONTEXT", retrieved["content"])
        self.assertIn("Hadoop stores large datasets efficiently.", retrieved["content"])

    @staticmethod
    def _layout_with_headings():
        blocks = [
            {"id": "b000000", "order": 0, "page": 1, "text": "Title page"},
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
