"""Fallback ingest order, Pipeline B compact draft, and embedding mapping."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from heading_signals import (
    analyze_heading_signals,
    draft_weak_hierarchy,
    is_phrase_fragment,
    select_outline_headings,
)
from llm import LLMGenerationError
from pipeline import (
    DocumentProcessor,
    fallback_pipeline_order,
)
from pipeline_selector import PIPELINE_A, PIPELINE_B, PIPELINE_C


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
    return {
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
        "index": order,
    }


class FallbackOrderTests(unittest.TestCase):
    def test_selected_a_tries_a_then_b_then_c(self):
        self.assertEqual(fallback_pipeline_order(PIPELINE_A), ["A", "B", "C"])

    def test_selected_b_skips_a(self):
        self.assertEqual(fallback_pipeline_order(PIPELINE_B), ["B", "C"])

    def test_selected_c_is_c_only(self):
        self.assertEqual(fallback_pipeline_order(PIPELINE_C), ["C"])


class WeakDraftTests(unittest.TestCase):
    def test_upper_font_topic_groups_numbered_children(self):
        lines = [_line(index, f"Body copy {index}", font=12.0) for index in range(12)]
        lines.append(_line(12, "UNIT-1", font=18.0, bold=True))
        profile = analyze_heading_signals({"lines": lines})
        candidates = [
            _candidate(1, "UNIT-1", font=18.0, bold=True, cues=["larger_font"]),
            _candidate(2, "1. Structured Data", font=12.0, cues=["numbering"]),
            _candidate(3, "2. Semi-Structured Data", font=12.0, cues=["numbering"]),
        ]
        draft = draft_weak_hierarchy(candidates, profile)
        self.assertEqual(draft[0]["topic"], "UNIT-1")
        self.assertEqual(
            draft[0]["subtopics"],
            ["1. Structured Data", "2. Semi-Structured Data"],
        )

    def test_compact_b_set_drops_fragments_and_respects_cap(self):
        lines = [_line(index, f"Body copy {index}", font=12.0) for index in range(20)]
        lines.append(_line(20, "Major Section Title", font=18.0, bold=True))
        profile = analyze_heading_signals({"lines": lines})
        candidates = [
            _candidate(1, "by", cues=["short"]),
            _candidate(2, "and", cues=["short"]),
            _candidate(3, "Major Section Title", font=18.0, bold=True, cues=["larger_font"]),
        ]
        compact = select_outline_headings(
            candidates,
            profile,
            mode_offset=1,
            max_items=60,
        )
        texts = [item["text"] for item in compact]
        self.assertIn("Major Section Title", texts)
        self.assertNotIn("by", texts)
        self.assertNotIn("and", texts)
        self.assertTrue(all(not is_phrase_fragment(text) or text == "Major Section Title" for text in texts))
        self.assertLessEqual(len(compact), 60)


class DocumentProcessorFallbackTests(unittest.TestCase):
    def _processor(self):
        return DocumentProcessor(data_manager=None)

    def test_a_failure_falls_back_to_b(self):
        processor = self._processor()
        fake_artifacts = {"subsections.json": {"subsections": []}}
        processor._run_pipeline_a = lambda *args, **kwargs: (_ for _ in ()).throw(
            ValueError("Could not resolve a starting PDF heading")
        )
        processor._run_pipeline_b = lambda *args, **kwargs: fake_artifacts
        processor._run_pipeline_c = lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("C should not run")
        )

        with patch("pipeline.extract_document_layout", return_value={"blocks": [], "lines": []}):
            with patch("pipeline.detect_headings", return_value=[]):
                with patch("pipeline.select_pipeline", return_value=PIPELINE_A):
                    with patch.object(Path, "is_file", return_value=True):
                        result = processor.process("doc.pdf")

        self.assertEqual(result["pipeline"], PIPELINE_B)
        self.assertEqual(result["preferred_pipeline"], PIPELINE_A)
        self.assertEqual(result["artifacts"], fake_artifacts)

    def test_a_and_b_failure_falls_back_to_c(self):
        processor = self._processor()
        fake_artifacts = {"subsections.json": {"subsections": []}}
        processor._run_pipeline_a = lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("A failed"))
        processor._run_pipeline_b = lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("B failed"))
        processor._run_pipeline_c = lambda *args, **kwargs: fake_artifacts

        with patch("pipeline.extract_document_layout", return_value={"blocks": [], "lines": []}):
            with patch("pipeline.detect_headings", return_value=[]):
                with patch("pipeline.select_pipeline", return_value=PIPELINE_A):
                    with patch.object(Path, "is_file", return_value=True):
                        result = processor.process("doc.pdf")

        self.assertEqual(result["pipeline"], PIPELINE_C)
        self.assertEqual(result["artifacts"], fake_artifacts)

    def test_all_pipelines_fail_last_resort_does_not_raise(self):
        processor = self._processor()
        last = {"topics.json": {"topics": [{"topic": "Document"}]}}
        processor._run_pipeline_a = lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("A failed"))
        processor._run_pipeline_b = lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("B failed"))
        processor._run_pipeline_c = lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("C failed"))
        processor._last_resort_artifacts = lambda *args, **kwargs: last

        with patch("pipeline.extract_document_layout", return_value={"blocks": [], "lines": []}):
            with patch("pipeline.detect_headings", return_value=[]):
                with patch("pipeline.select_pipeline", return_value=PIPELINE_A):
                    with patch.object(Path, "is_file", return_value=True):
                        result = processor.process("doc.pdf")

        self.assertEqual(result["pipeline"], PIPELINE_C)
        self.assertEqual(result["artifacts"], last)


class PipelineBEmbeddingTests(unittest.TestCase):
    def test_pipeline_b_sends_snippets_and_maps_all_headings(self):
        headings = [
            _candidate(1, "UNIT-1", font=18.0, bold=True),
            _candidate(2, "1. Structured Data", cues=["numbering"]),
        ]
        layout = {
            "lines": [
                _line(0, "UNIT-1", font=18.0, bold=True),
                *[_line(index, f"Body copy {index}", font=12.0) for index in range(1, 12)],
            ],
            "blocks": [
                {"id": "b000001", "page": 1, "text": "UNIT-1", "coordinates": {"y0": 1}},
                {"id": "b000002", "page": 1, "text": "Structured data is organized in tables.", "coordinates": {"y0": 2}},
            ],
        }
        compact = [dict(headings[0]), dict(headings[1])]
        compact[0]["document_strength"] = 5
        compact[1]["document_strength"] = 4
        captured = {}

        def fake_improve(candidates, draft_hierarchy=None, model=None, blocks=None):
            captured["candidates"] = candidates
            captured["blocks"] = blocks
            return [{"topic": "UNIT-1", "topic_id": "h000001", "subtopics": []}], []

        def fake_map(hierarchy, canonical, *, embedding_fn=None, all_raw_blocks=None):
            captured["canonical"] = canonical
            captured["embedding_fn"] = embedding_fn
            captured["blocks"] = all_raw_blocks
            return [
                {
                    "topic": "UNIT-1",
                    "start_page": 1,
                    "start_y": 1,
                    "start_block_id": "b000001",
                    "subtopics": [],
                }
            ]

        processor = DocumentProcessor(data_manager=None)
        with patch("pipeline.analyze_heading_signals", return_value={"trust": {}}):
            with patch("pipeline.select_outline_headings", return_value=compact):
                with patch("pipeline.draft_weak_hierarchy", return_value=[{"topic": "UNIT-1", "subtopics": []}]):
                    with patch("pipeline.improve_weak_hierarchy", side_effect=fake_improve):
                        with patch("pipeline.map_hierarchy", side_effect=fake_map):
                            with patch(
                                "pipeline.build_knowledge_artifacts",
                                return_value={"subsections.json": {"subsections": []}},
                            ):
                                artifacts = processor._run_pipeline_b(
                                    "doc.pdf",
                                    layout,
                                    headings,
                                )

        self.assertIsNotNone(artifacts)
        self.assertIs(captured["canonical"], headings)
        self.assertIsNone(captured["embedding_fn"])
        self.assertTrue(any("snippet" in item for item in captured["candidates"]))

    def test_pipeline_a_does_not_call_classifier(self):
        headings = [_candidate(1, "UNIT-1", font=18.0, bold=True)]
        layout = {
            "lines": [_line(0, "UNIT-1", font=18.0, bold=True)],
            "blocks": [{"id": "b000001", "page": 1, "text": "UNIT-1", "coordinates": {"y0": 1}}],
        }
        outline = [dict(headings[0], document_strength=5)]
        processor = DocumentProcessor(data_manager=None)
        with patch("pipeline.analyze_heading_signals", return_value={"trust": {}}):
            with patch("pipeline.select_outline_headings", return_value=outline):
                with patch("pipeline.pre_map_headings", return_value=outline):
                    with patch(
                        "pipeline.draft_weak_hierarchy",
                        return_value=[{"topic": "UNIT-1", "subtopics": []}],
                    ):
                        with patch(
                            "pipeline.cleanup_structured_hierarchy",
                            return_value=([{"topic": "UNIT-1", "subtopics": []}], None),
                        ) as cleanup:
                            with patch(
                                "pipeline.map_hierarchy",
                                return_value=[
                                    {
                                        "topic": "UNIT-1",
                                        "start_page": 1,
                                        "start_y": 1,
                                        "start_block_id": "b000001",
                                        "subtopics": [],
                                    }
                                ],
                            ):
                                with patch(
                                    "pipeline.build_knowledge_artifacts",
                                    return_value={"subsections.json": {"subsections": []}},
                                ):
                                    processor._run_pipeline_a("doc.pdf", layout, headings)
        cleanup.assert_called()


class PipelineLLMFallbackTests(unittest.TestCase):
    def test_pipeline_a_uses_draft_when_cleanup_llm_empty(self):
        headings = [_candidate(1, "UNIT-1", font=18.0, bold=True)]
        layout = {
            "lines": [_line(0, "UNIT-1", font=18.0, bold=True)],
            "blocks": [{"id": "b000001", "page": 1, "text": "UNIT-1", "coordinates": {"y0": 1}}],
        }
        outline = [dict(headings[0], document_strength=5)]
        draft = [{"topic": "UNIT-1", "subtopics": ["Intro"]}]
        processor = DocumentProcessor(data_manager=None)
        with patch("pipeline.analyze_heading_signals", return_value={"trust": {}}):
            with patch("pipeline.select_outline_headings", return_value=outline):
                with patch("pipeline.pre_map_headings", return_value=outline):
                    with patch("pipeline.draft_weak_hierarchy", return_value=draft):
                        with patch(
                            "pipeline.cleanup_structured_hierarchy",
                            side_effect=LLMGenerationError("empty"),
                        ):
                            with patch(
                                "pipeline.map_hierarchy",
                                return_value=[
                                    {
                                        "topic": "UNIT-1",
                                        "start_page": 1,
                                        "start_y": 1,
                                        "start_block_id": "b000001",
                                        "subtopics": [],
                                    }
                                ],
                            ):
                                with patch(
                                    "pipeline.build_knowledge_artifacts",
                                    return_value={"subsections.json": {"subsections": []}},
                                ) as build:
                                    processor._run_pipeline_a("doc.pdf", layout, headings)
        build.assert_called_once()
        self.assertEqual(build.call_args[0][2], draft)

    def test_pipeline_b_uses_draft_when_improve_llm_empty(self):
        headings = [
            _candidate(1, "UNIT-1", font=18.0, bold=True),
            _candidate(2, "1. Structured Data", cues=["numbering"]),
        ]
        layout = {
            "lines": [_line(0, "UNIT-1", font=18.0, bold=True)],
            "blocks": [
                {"id": "b000001", "page": 1, "text": "UNIT-1", "coordinates": {"y0": 1}},
                {"id": "b000002", "page": 1, "text": "Tables.", "coordinates": {"y0": 2}},
            ],
        }
        compact = [dict(headings[0]), dict(headings[1])]
        draft = [{"topic": "UNIT-1", "subtopics": ["1. Structured Data"]}]
        processor = DocumentProcessor(data_manager=None)
        with patch("pipeline.analyze_heading_signals", return_value={"trust": {}}):
            with patch("pipeline.select_outline_headings", return_value=compact):
                with patch("pipeline.pre_map_headings", return_value=compact):
                    with patch("pipeline.attach_heading_snippets", return_value=compact):
                        with patch("pipeline.draft_weak_hierarchy", return_value=draft):
                            with patch(
                                "pipeline.improve_weak_hierarchy",
                                side_effect=LLMGenerationError("empty"),
                            ):
                                with patch(
                                    "pipeline.map_hierarchy",
                                    return_value=[
                                        {
                                            "topic": "UNIT-1",
                                            "start_page": 1,
                                            "start_y": 1,
                                            "start_block_id": "b000001",
                                            "subtopics": [],
                                        }
                                    ],
                                ):
                                    with patch(
                                        "pipeline.build_knowledge_artifacts",
                                        return_value={"subsections.json": {"subsections": []}},
                                    ) as build:
                                        processor._run_pipeline_b("doc.pdf", layout, headings)
        build.assert_called_once()
        self.assertEqual(build.call_args[0][2], draft)


if __name__ == "__main__":
    unittest.main()
