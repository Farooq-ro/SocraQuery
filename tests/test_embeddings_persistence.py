"""Tests for persisted semantic embeddings during ingestion and chat load."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
import sys
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from knowledgeEngine import KnowledgeEngine
from knowledge_builder import build_knowledge_artifacts
from semantic_context import (
    IndexedChunk,
    SemanticChunk,
    SemanticContext,
    SemanticIndex,
    build_embeddings_artifact,
)
from structure_store import StructureStore


class FakeEmbedder:
    def __call__(self, input):
        texts = [input] if isinstance(input, str) else list(input)
        return [[float(index + 1), 0.0, 0.0] for index, _ in enumerate(texts)]


def _layout_with_headings():
    blocks = [
        {
            "id": "b000001",
            "order": 1,
            "page": 1,
            "text": "Types of Digital Data intro",
            "coordinates": {"x0": 0.0, "y0": 0.0, "x1": 100.0, "y1": 12.0},
        },
        {
            "id": "b000002",
            "order": 2,
            "page": 1,
            "text": "Structured data details",
            "coordinates": {"x0": 0.0, "y0": 20.0, "x1": 100.0, "y1": 32.0},
        },
    ]
    lines = [
        {
            "id": "l000001",
            "block_id": "b000001",
            "order": 1,
            "page": 1,
            "text": "Types of Digital Data intro",
        },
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


def _resolved_hierarchy():
    return [
        {
            "topic": "Types of Digital Data",
            "start_heading": "Types of Digital Data",
            "start_page": 1,
            "start_y": 10.0,
            "start_index": 0,
            "start_block_id": "b000001",
            "subtopics": [],
        }
    ]


class EmbeddingsPersistenceTests(unittest.TestCase):
    def test_semantic_index_round_trip(self):
        chunk = SemanticChunk(
            chunk_id="c000001",
            text="Types of Digital Data intro",
            page_start=1,
            page_end=1,
            document_start_order=1,
            document_end_order=2,
            block_ids=("b000001",),
            line_ids=("l000001",),
            heading_id="h000001",
            heading_text="Types of Digital Data",
        )
        index = SemanticIndex([IndexedChunk(chunk=chunk, embedding=[1.0, 0.0, 0.0])])

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "embeddings.json"
            index.save_to_file(path)
            restored = SemanticIndex.load_from_file(path)

        self.assertEqual(len(restored.all_entries()), 1)
        self.assertEqual(restored.all_entries()[0].chunk.text, chunk.text)
        self.assertEqual(restored.all_entries()[0].embedding, [1.0, 0.0, 0.0])

    def test_semantic_context_round_trip(self):
        chunk = SemanticChunk(
            chunk_id="c000001",
            text="Hadoop stores large datasets efficiently.",
            page_start=1,
            page_end=1,
            document_start_order=1,
            document_end_order=1,
            block_ids=("b000001",),
        )
        context = SemanticContext(
            SemanticIndex([IndexedChunk(chunk=chunk, embedding=[1.0, 0.0, 0.0])]),
            embed_fn=FakeEmbedder(),
        )

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "embeddings.json"
            context.save_to_file(path)
            restored = SemanticContext.load_from_file(path, embed_fn=FakeEmbedder())

        self.assertEqual(len(restored.all_chunks()), 1)
        results = restored.search("Hadoop datasets", top_k=1)
        self.assertEqual(len(results), 1)

    def test_build_knowledge_artifacts_includes_embeddings(self):
        layout, headings = _layout_with_headings()
        resolved = _resolved_hierarchy()

        with patch("knowledge_builder.enrich_topics", return_value=[]), patch(
            "knowledge_builder.build_clusters",
            return_value={"clusters": []},
        ), patch(
            "knowledge_builder.build_embeddings_artifact",
            return_value={"version": 1, "entries": []},
        ) as mock_embeddings:
            artifacts = build_knowledge_artifacts(
                "unused.pdf",
                headings,
                [{"topic": "Types of Digital Data", "subtopics": []}],
                resolved,
                layout=layout,
            )

        mock_embeddings.assert_called_once_with(layout, headings)
        self.assertIn("embeddings.json", artifacts)

    def test_structure_store_writes_optional_embeddings(self):
        layout, headings = _layout_with_headings()
        artifact = build_embeddings_artifact(
            layout,
            headings,
            embed_fn=FakeEmbedder(),
        )

        with tempfile.TemporaryDirectory() as tmp:
            store = StructureStore(tmp)
            artifacts = {
                "headings.json": headings,
                "hierarchy.json": [{"topic": "Types of Digital Data", "subtopics": []}],
                "resolved_hierarchy.json": _resolved_hierarchy(),
                "sections.json": {"sections": []},
                "subsections.json": {"subsections": []},
                "topics.json": {"topics": []},
                "clusters.json": {"clusters": []},
                "embeddings.json": artifact,
            }
            version = store.write_version(artifacts, pipeline="A", note="test")
            store.activate_version(version, status="ready", pipeline="A")

            active_path = Path(tmp) / "embeddings.json"
            version_path = store.version_path(version) / "embeddings.json"
            self.assertTrue(version_path.is_file())
            self.assertTrue(active_path.is_file())

            loaded = json.loads(active_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["version"], 1)
            self.assertGreaterEqual(len(loaded["entries"]), 1)

    def test_knowledge_engine_loads_embeddings_from_disk(self):
        layout, headings = _layout_with_headings()
        artifact = build_embeddings_artifact(
            layout,
            headings,
            embed_fn=FakeEmbedder(),
        )

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            embeddings_path = data_dir / "embeddings.json"
            embeddings_path.write_text(
                json.dumps(artifact, ensure_ascii=False),
                encoding="utf-8",
            )

            knowledge = KnowledgeEngine(data_manager=type(
                "DM",
                (),
                {
                    "data_directory": data_dir,
                    "get_path": lambda self, name: data_dir / name,
                    "load_json": lambda self, name: json.loads((data_dir / name).read_text()),
                },
            )())

            with patch.object(knowledge.store, "get_source_pdf", side_effect=FileNotFoundError):
                context = knowledge.ensure_semantic_context()

            self.assertIsNotNone(context)
            self.assertGreaterEqual(len(context.all_chunks()), 1)

    def test_knowledge_engine_falls_back_when_embeddings_missing(self):
        knowledge = KnowledgeEngine()
        knowledge.dm = type(
            "DM",
            (),
            {
                "get_path": lambda self, name: Path("missing") / name,
            },
        )()

        with patch.object(
            knowledge.semantic_session,
            "get_or_build",
            return_value=SemanticContext(SemanticIndex(), embed_fn=FakeEmbedder()),
        ) as mock_build:
            mock_build.return_value = SemanticContext(
                SemanticIndex(
                    [
                        IndexedChunk(
                            chunk=SemanticChunk(
                                chunk_id="c000001",
                                text="fallback",
                                page_start=1,
                                page_end=1,
                                document_start_order=1,
                                document_end_order=1,
                                block_ids=("b000001",),
                            ),
                            embedding=[1.0, 0.0, 0.0],
                        )
                    ]
                ),
                embed_fn=FakeEmbedder(),
            )
            context = knowledge.ensure_semantic_context()

        self.assertIsNotNone(context)
        mock_build.assert_called_once()


class ArtifactFlagTests(unittest.TestCase):
    def test_skip_enrich_and_reuse_embeddings(self):
        layout, headings = _layout_with_headings()
        resolved = _resolved_hierarchy()
        with patch("knowledge_builder.enrich_topics") as enrich:
            with patch("knowledge_builder.build_clusters", return_value=[{"cluster": "General", "topics": []}]):
                with patch("knowledge_builder.build_embeddings_artifact") as embed_build:
                    artifacts = build_knowledge_artifacts(
                        "unused.pdf",
                        headings,
                        [{"topic": "Types of Digital Data", "subtopics": []}],
                        resolved,
                        layout=layout,
                        skip_enrich_llm=True,
                        skip_cluster_llm=True,
                        embeddings_artifact={"version": 1, "entries": []},
                        topic_metadata=[{"topic": "Types of Digital Data", "importance": 5, "difficulty": 5, "prerequisites": []}],
                    )
        enrich.assert_not_called()
        embed_build.assert_not_called()
        self.assertEqual(artifacts["embeddings.json"]["version"], 1)


class StructureFingerprintTests(unittest.TestCase):
    def test_matches_stored_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = StructureStore(tmp)
            pdf_path = Path(tmp) / "doc.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 test")
            store.remember_source_pdf(pdf_path)
            self.assertTrue(store.matches_stored_source(pdf_path))
            other = Path(tmp) / "other.pdf"
            other.write_bytes(b"%PDF-1.4 other")
            self.assertFalse(store.matches_stored_source(other))


if __name__ == "__main__":
    unittest.main()
