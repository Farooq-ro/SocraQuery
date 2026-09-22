"""Unit tests for the semantic context layer."""

from pathlib import Path
import sys
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from semantic_context import (
    SemanticContext,
    build_document_chunks,
    build_semantic_context,
    cosine_similarity,
    index_chunks,
)


def _layout_with_headings():
    blocks = [
        {"id": "b000000", "order": 0, "page": 1, "text": "Title page"},
        {"id": "b000001", "order": 1, "page": 1, "text": "Types of Digital Data intro"},
        {"id": "b000002", "order": 2, "page": 1, "text": "Structured data details"},
        {"id": "b000003", "order": 3, "page": 2, "text": "Semi-structured data details"},
        {"id": "b000004", "order": 4, "page": 2, "text": "Evolution of Big Data intro"},
        {"id": "b000005", "order": 5, "page": 3, "text": "Hadoop timeline"},
    ]
    lines = [
        {"id": "l000001", "block_id": "b000001", "order": 1, "page": 1, "text": "Types of Digital Data intro"},
        {"id": "l000002", "block_id": "b000002", "order": 2, "page": 1, "text": "Structured data details"},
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
        {
            "id": "h000002",
            "index": 1,
            "text": "Evolution of Big Data",
            "block_id": "b000004",
            "page": 2,
            "score": 6,
        },
    ]
    return {"blocks": blocks, "lines": lines, "page_count": 3}, headings


class FakeEmbedder:
    def __init__(self):
        self.calls = []

    def __call__(self, input):
        if isinstance(input, str):
            texts = [input]
        else:
            texts = list(input)
        self.calls.append(texts)
        return [_vector_for_text(text) for text in texts]


def _vector_for_text(text: str) -> list[float]:
    lowered = text.lower()
    if "digital data" in lowered:
        return [1.0, 0.0, 0.0]
    if "big data" in lowered or "hadoop" in lowered:
        return [0.0, 1.0, 0.0]
    if "structured" in lowered:
        return [0.8, 0.1, 0.0]
    return [0.1, 0.1, 0.1]


class SemanticChunkingTests(unittest.TestCase):
    def test_heading_boundaries_create_multiple_chunks(self):
        layout, headings = _layout_with_headings()
        chunks = build_document_chunks(layout, headings)

        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual(chunks[0].page_start, 1)
        self.assertIn("b000000", chunks[0].block_ids)
        self.assertEqual(chunks[1].heading_text, "Types of Digital Data")
        self.assertIn("b000001", chunks[1].block_ids)
        self.assertIn("b000002", chunks[1].block_ids)
        self.assertEqual(chunks[-1].heading_text, "Evolution of Big Data")

    def test_metadata_preserves_document_order(self):
        layout, headings = _layout_with_headings()
        chunks = build_document_chunks(layout, headings)

        orders = [chunk.document_start_order for chunk in chunks]
        self.assertEqual(orders, sorted(orders))
        for chunk in chunks:
            self.assertLessEqual(chunk.document_start_order, chunk.document_end_order)
            self.assertGreaterEqual(chunk.page_end, chunk.page_start)

    def test_large_section_splits_without_dropping_blocks(self):
        layout, headings = _layout_with_headings()
        long_text = "x" * 5000
        layout["blocks"][2]["text"] = long_text
        chunks = build_document_chunks(layout, headings, max_chars=1200, overlap_chars=100)

        covered = {block_id for chunk in chunks for block_id in chunk.block_ids}
        self.assertIn("b000002", covered)
        self.assertGreater(len(chunks), 3)


class SemanticRetrievalTests(unittest.TestCase):
    def test_search_returns_relevant_heading_section(self):
        layout, headings = _layout_with_headings()
        embedder = FakeEmbedder()
        context = build_semantic_context(
            layout,
            headings=headings,
            embed_fn=embedder,
        )

        results = context.search("Types of Digital Data", top_k=2)
        self.assertGreaterEqual(len(results), 1)
        self.assertGreater(results[0].similarity_score, 0.5)
        self.assertIn("Digital Data", results[0].text)

    def test_search_in_document_order_sorts_by_position(self):
        layout, headings = _layout_with_headings()
        context = build_semantic_context(
            layout,
            headings=headings,
            embed_fn=FakeEmbedder(),
        )

        results = context.search_in_document_order("data", top_k=3)
        orders = [item.document_start_order for item in results]
        self.assertEqual(orders, sorted(orders))

    def test_failed_embedding_preserves_chunks(self):
        layout, headings = _layout_with_headings()
        chunks = build_document_chunks(layout, headings)

        def failing_embed(_input):
            raise RuntimeError("embedding unavailable")

        index = index_chunks(chunks, embed_fn=failing_embed)
        self.assertEqual(len(index.all_chunks()), len(chunks))
        self.assertEqual(len(index.failed_embeddings()), len(chunks))
        self.assertEqual(len(index.embedded_entries()), 0)

        context = SemanticContext(index, embed_fn=FakeEmbedder())
        self.assertEqual(context.search("Types of Digital Data"), [])

    def test_embedding_cache_avoids_repeat_calls(self):
        layout, headings = _layout_with_headings()
        chunks = build_document_chunks(layout, headings)
        embedder = FakeEmbedder()
        cache: dict[str, list[float]] = {}

        index_chunks(chunks, embed_fn=embedder, embedding_cache=cache)
        first_call_count = len(embedder.calls)
        index_chunks(chunks, embed_fn=embedder, embedding_cache=cache)
        self.assertEqual(len(embedder.calls), first_call_count)


class UtilityTests(unittest.TestCase):
    def test_cosine_similarity_identical_vectors(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 2.0], [1.0, 2.0]), 1.0)

    def test_cosine_similarity_orthogonal_vectors(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)


if __name__ == "__main__":
    unittest.main()
