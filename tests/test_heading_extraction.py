"""Unit tests for typography-aware heading extraction rules."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from headingdirectory import (
    _collect_eligible_scored_candidates,
    _is_index_item,
    _is_paragraph_wrap,
    _passes_geometry_filters,
    resolve_heading_occurrences,
)


def _line(
    index: int,
    text: str,
    *,
    page: int = 1,
    font: float = 12.0,
    bold: bool = False,
    y0: float | None = None,
    color: tuple[int, int, int] = (0, 0, 0),
) -> dict:
    y0 = y0 if y0 is not None else float(index) * 20.0
    y1 = y0 + font
    return {
        "id": f"l{index:06d}",
        "block_id": f"b{index:06d}",
        "order": index,
        "page": page,
        "x": 60.0,
        "y": y0,
        "text": text,
        "font": font,
        "bold": bold,
        "color": color,
        "coordinates": {"x0": 60.0, "y0": y0, "x1": 400.0, "y1": y1},
    }


class HeadingExtractionRuleTests(unittest.TestCase):
    def test_heading_without_body_below_is_allowed(self):
        lines = [
            _line(0, "UNIT-1", font=18.0, bold=True, y0=40.0),
            _line(1, "1. Structured Data", font=16.0, bold=True, y0=80.0),
        ]
        layout = {"lines": lines}
        candidates = _collect_eligible_scored_candidates(layout)
        texts = [item["text"] for item in candidates]
        self.assertIn("UNIT-1", texts)
        self.assertIn("1. Structured Data", texts)

    def test_paragraph_wrap_is_rejected(self):
        lines = [
            _line(0, "This is a long sentence without terminal punctuation", y0=100.0),
            _line(1, "and this continues on the next line", y0=112.0),
        ]
        self.assertTrue(_is_paragraph_wrap(1, lines))
        self.assertFalse(_passes_geometry_filters(lines[1], 1, lines))

    def test_index_item_detection(self):
        self.assertTrue(_is_index_item("Introduction to Big Data .......... 12"))
        self.assertTrue(_is_index_item("Shared Label    42"))
        self.assertFalse(_is_index_item("Chapter 1"))
        self.assertFalse(_is_index_item("Section 2024"))
        self.assertFalse(_is_index_item("Shared Label 42"))

    def test_duplicate_headings_are_preserved(self):
        lines = [
            _line(0, "Introduction", font=16.0, bold=True, y0=40.0, page=1),
            _line(1, "Introduction", font=16.0, bold=True, y0=40.0, page=2),
        ]
        raw = _collect_eligible_scored_candidates({"lines": lines})
        resolved = resolve_heading_occurrences(raw, {"lines": lines})
        self.assertEqual([item["text"] for item in resolved], ["Introduction", "Introduction"])
        self.assertEqual([item["page"] for item in resolved], [1, 2])

    def test_coordinates_preserved_on_candidates(self):
        lines = [_line(0, "UNIT-1", font=18.0, bold=True, y0=30.0)]
        candidates = _collect_eligible_scored_candidates({"lines": lines})
        self.assertEqual(candidates[0]["coordinates"]["y0"], 30.0)
        self.assertEqual(candidates[0]["y"], 30.0)

    def test_toc_density_page_is_excluded(self):
        lines = []
        for index in range(8):
            y0 = 20.0 + index * 22.0
            lines.append(
                _line(index, f"Topic {index}", font=14.0, bold=True, y0=y0)
            )
        lines.append(_line(8, "Only body copy on this page", font=12.0, y0=200.0))
        candidates = _collect_eligible_scored_candidates({"lines": lines})
        self.assertEqual(candidates, [])


if __name__ == "__main__":
    unittest.main()
