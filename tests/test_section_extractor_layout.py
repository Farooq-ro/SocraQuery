"""Regression tests for layout-aware section extraction."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pdfprocess import extract_document_layout
from sectionextractor import extract_sections, extract_subsections


PDF_PATH = PROJECT_ROOT / "data" / "source" / "document.pdf"
RESOLVED_PATH = PROJECT_ROOT / "data" / "resolved_hierarchy.json"


class SectionExtractorLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not PDF_PATH.is_file():
            raise unittest.SkipTest(f"Source PDF not found: {PDF_PATH}")
        if not RESOLVED_PATH.is_file():
            raise unittest.SkipTest(f"Resolved hierarchy not found: {RESOLVED_PATH}")

        cls.pdf_path = PDF_PATH
        cls.layout = extract_document_layout(PDF_PATH)
        with RESOLVED_PATH.open(encoding="utf-8") as handle:
            cls.resolved_hierarchy = json.load(handle)

    def test_layout_path_matches_pdf_path_for_sections(self):
        from_pdf = extract_sections(self.pdf_path, self.resolved_hierarchy)
        from_layout = extract_sections(
            self.pdf_path,
            self.resolved_hierarchy,
            layout=self.layout,
        )
        self.assertEqual(from_layout, from_pdf)

    def test_layout_path_matches_pdf_path_for_subsections(self):
        from_pdf = extract_subsections(self.pdf_path, self.resolved_hierarchy)
        from_layout = extract_subsections(
            self.pdf_path,
            self.resolved_hierarchy,
            layout=self.layout,
        )
        self.assertEqual(from_layout, from_pdf)

    def test_layout_skips_pdf_open(self):
        with patch("sectionextractor.extract_document_blocks") as mock_blocks:
            sections = extract_sections(
                self.pdf_path,
                self.resolved_hierarchy,
                layout=self.layout,
            )
            mock_blocks.assert_not_called()

        self.assertTrue(sections)
        section = sections[0]
        self.assertIn("topic", section)
        self.assertIn("start_block_id", section)
        self.assertIn("block_ids", section)
        self.assertIn("blocks", section)
        self.assertIn("content", section)

    def test_layout_requires_blocks_key(self):
        with self.assertRaises(ValueError):
            extract_sections(self.pdf_path, self.resolved_hierarchy, layout={})


if __name__ == "__main__":
    unittest.main()
