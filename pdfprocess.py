"""Deterministic PDF layout extraction shared by the processing pipeline."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import fitz


def _line_text(line: Mapping[str, Any]) -> str:
    return "".join(span["text"] for span in line["spans"]).strip()


def _rgb_from_color(value: Any) -> tuple[int, int, int] | None:
    """Normalize PyMuPDF span colors to 8-bit RGB tuples."""

    if value is None:
        return None
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        parts = []
        for channel in value[:3]:
            try:
                channel_value = float(channel)
            except (TypeError, ValueError):
                return None
            parts.append(int(channel_value * 255) if channel_value <= 1.0 else int(channel_value))
        return tuple(parts)
    try:
        packed = int(value)
    except (TypeError, ValueError):
        return None
    return ((packed >> 16) & 255, (packed >> 8) & 255, packed & 255)


def _span_metadata(spans: Sequence[Mapping[str, Any]]) -> tuple[float, bool, bool, tuple[int, int, int] | None]:
    """Return average font size, bold flag, italic flag, and dominant RGB color."""

    significant = [span for span in spans if str(span.get("text") or "").strip()]
    if not significant:
        return 0.0, False, False, None

    font_size = sum(float(span.get("size") or 0) for span in significant) / len(significant)
    is_bold = any(
        "bold" in str(span.get("font") or "").lower()
        or int(span.get("flags") or 0) & 16
        for span in significant
    )
    is_italic = any(
        "italic" in str(span.get("font") or "").lower()
        or "oblique" in str(span.get("font") or "").lower()
        or int(span.get("flags") or 0) & 2
        for span in significant
    )
    colors = [_rgb_from_color(span.get("color")) for span in significant]
    colors = [color for color in colors if color is not None]
    dominant_color = colors[0] if colors else None
    return round(font_size, 2), is_bold, is_italic, dominant_color


def _freeze_bbox(bbox: Sequence[float]) -> dict[str, float]:
    """Snapshot bounding box coordinates at extraction time."""

    return {
        "x0": round(float(bbox[0]), 2),
        "y0": round(float(bbox[1]), 2),
        "x1": round(float(bbox[2]), 2),
        "y1": round(float(bbox[3]), 2),
    }


def normalize_page_filter(
    *,
    start_page: int | None = None,
    end_page: int | None = None,
    excluded_pages: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Normalize 1-based inclusive page-range options for the document loader."""

    excluded: set[int] = set()
    for value in excluded_pages or []:
        try:
            page = int(value)
        except (TypeError, ValueError):
            continue
        if page > 0:
            excluded.add(page)

    start = int(start_page) if start_page is not None else None
    end = int(end_page) if end_page is not None else None
    if start is not None and start < 1:
        start = 1
    if end is not None and end < 1:
        end = 1
    if start is not None and end is not None and end < start:
        start, end = end, start

    return {
        "start_page": start,
        "end_page": end,
        "excluded_pages": sorted(excluded),
    }


def page_is_included(page_number: int, page_filter: Mapping[str, Any] | None) -> bool:
    """Return True when a 1-based page should enter the preprocessing stream."""

    if not page_filter:
        return True
    start = page_filter.get("start_page")
    end = page_filter.get("end_page")
    excluded = set(page_filter.get("excluded_pages") or [])
    if start is not None and page_number < int(start):
        return False
    if end is not None and page_number > int(end):
        return False
    if page_number in excluded:
        return False
    return True


def _table_to_markdown(rows: Sequence[Sequence[Any]]) -> str:
    cleaned: list[list[str]] = []
    width = 0
    for row in rows:
        cells = [re.sub(r"\s+", " ", str(cell or "")).strip() for cell in (row or [])]
        width = max(width, len(cells))
        cleaned.append(cells)
    if not cleaned or width < 2:
        return ""
    for row in cleaned:
        while len(row) < width:
            row.append("")
    header = cleaned[0]
    body = cleaned[1:] if len(cleaned) > 1 else []
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in body:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def table_rows_to_markdown(rows: Sequence[Sequence[Any]]) -> str:
    """Public helper used by Pipeline A table handlers."""

    return _table_to_markdown(rows)


def _extract_page_tables(page: Any, page_number: int) -> list[dict[str, Any]]:
    """Capture PyMuPDF table objects as markdown while they are still on the page."""

    try:
        finder = page.find_tables()
    except Exception:
        return []
    tables = getattr(finder, "tables", None) or []
    captured: list[dict[str, Any]] = []
    for table in tables:
        try:
            rows = table.extract()
        except Exception:
            continue
        markdown = _table_to_markdown(rows)
        bbox = getattr(table, "bbox", None)
        if bbox is None:
            continue
        captured.append({
            "kind": "table",
            "page": page_number,
            "coordinates": _freeze_bbox(bbox),
            "text": markdown or "\n".join(
                " | ".join(str(cell or "").strip() for cell in row)
                for row in rows
            ),
            "table_rows": rows,
        })
    return captured


def _extract_page_visuals(page: Any, page_number: int, raw_blocks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Collect image and drawing clusters as diagram blocks (no binary payloads)."""

    visuals: list[dict[str, Any]] = []
    for raw_block in raw_blocks:
        is_image = raw_block.get("type") == 1 or "image" in raw_block
        if not is_image or "lines" in raw_block:
            continue
        visuals.append({
            "kind": "diagram",
            "page": page_number,
            "coordinates": _freeze_bbox(raw_block["bbox"]),
            "text": "",
            "visual": {
                "type": "image",
                "width": raw_block.get("width"),
                "height": raw_block.get("height"),
            },
        })

    try:
        drawings = page.get_drawings() or []
    except Exception:
        drawings = []
    if len(drawings) >= 8:
        xs0, ys0, xs1, ys1 = [], [], [], []
        for drawing in drawings:
            rect = drawing.get("rect")
            if rect is None:
                continue
            xs0.append(float(rect.x0))
            ys0.append(float(rect.y0))
            xs1.append(float(rect.x1))
            ys1.append(float(rect.y1))
        if xs0:
            visuals.append({
                "kind": "diagram",
                "page": page_number,
                "coordinates": _freeze_bbox((min(xs0), min(ys0), max(xs1), max(ys1))),
                "text": "",
                "visual": {"type": "drawing", "item_count": len(drawings)},
            })
    return visuals


def extract_document_layout(
    pdf_path,
    *,
    start_page: int | None = None,
    end_page: int | None = None,
    excluded_pages: Sequence[Any] | None = None,
):
    """Return stable, ordered text, table, and visual blocks for a PDF.

    Optional ``start_page``, ``end_page``, and ``excluded_pages`` filter the
    stream before heading detection and pipeline selection. Original PDF page
    numbers are preserved. IDs are generated from document order rather than
    text, so duplicate headings remain independently addressable.
    """

    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    page_filter = normalize_page_filter(
        start_page=start_page,
        end_page=end_page,
        excluded_pages=excluded_pages,
    )

    document = fitz.open(path)
    page_count = len(document)
    blocks: list[dict[str, Any]] = []
    lines: list[dict[str, Any]] = []
    included_pages: list[int] = []
    block_order = 0
    line_order = 0
    visual_order = 0

    try:
        for page_number, page in enumerate(document, start=1):
            if not page_is_included(page_number, page_filter):
                continue
            included_pages.append(page_number)
            raw_blocks = page.get_text("dict")["blocks"]

            for table in _extract_page_tables(page, page_number):
                block_id = f"b{block_order:06d}"
                blocks.append({
                    "id": block_id,
                    "order": block_order,
                    "page": page_number,
                    "coordinates": table["coordinates"],
                    "text": table["text"],
                    "font": 0.0,
                    "bold": False,
                    "kind": "table",
                    "table_rows": table.get("table_rows") or [],
                })
                block_order += 1

            for visual in _extract_page_visuals(page, page_number, raw_blocks):
                block_id = f"v{visual_order:06d}"
                visual_order += 1
                blocks.append({
                    "id": block_id,
                    "order": block_order,
                    "page": page_number,
                    "coordinates": visual["coordinates"],
                    "text": visual.get("text") or "",
                    "font": 0.0,
                    "bold": False,
                    "kind": visual["kind"],
                    "visual": visual.get("visual") or {},
                })
                block_order += 1

            for raw_block in raw_blocks:
                if "lines" not in raw_block:
                    continue

                block_lines: list[str] = []
                block_font_sizes: list[float] = []
                block_is_bold = False
                block_id = f"b{block_order:06d}"
                block_bbox = _freeze_bbox(raw_block["bbox"])

                for raw_line in raw_block["lines"]:
                    text = _line_text(raw_line)
                    if not text:
                        continue

                    font_size, is_bold, is_italic, color = _span_metadata(raw_line["spans"])
                    line_bbox = _freeze_bbox(raw_line["bbox"])
                    line_id = f"l{line_order:06d}"
                    lines.append({
                        "id": line_id,
                        "block_id": block_id,
                        "order": line_order,
                        "page": page_number,
                        "x": line_bbox["x0"],
                        "y": line_bbox["y0"],
                        "coordinates": line_bbox,
                        "text": text,
                        "font": font_size,
                        "bold": is_bold,
                        "italic": is_italic,
                        "color": color,
                    })
                    block_lines.append(text)
                    block_font_sizes.append(font_size)
                    block_is_bold = block_is_bold or is_bold
                    line_order += 1

                if not block_lines:
                    continue

                blocks.append({
                    "id": block_id,
                    "order": block_order,
                    "page": page_number,
                    "coordinates": block_bbox,
                    "text": "\n".join(block_lines),
                    "font": round(
                        sum(block_font_sizes) / len(block_font_sizes), 2
                    ),
                    "bold": block_is_bold,
                    "kind": "text",
                })
                block_order += 1
    finally:
        document.close()

    blocks.sort(key=lambda item: (
        item.get("page") or 0,
        (item.get("coordinates") or {}).get("y0") or 0,
        item.get("order") or 0,
    ))
    for index, block in enumerate(blocks):
        block["order"] = index

    return {
        "page_count": page_count,
        "blocks": blocks,
        "lines": lines,
        "page_filter": {
            **page_filter,
            "included_pages": included_pages,
        },
    }


def extract_document_blocks(
    pdf_path,
    *,
    start_page: int | None = None,
    end_page: int | None = None,
    excluded_pages: Sequence[Any] | None = None,
):
    """Return the logical source blocks used for coverage and section ranges."""

    return extract_document_layout(
        pdf_path,
        start_page=start_page,
        end_page=end_page,
        excluded_pages=excluded_pages,
    )["blocks"]


def extxt(pdf_path):
    """Backwards-compatible full-text helper used by the legacy scripts."""

    return "\n".join(block["text"] for block in extract_document_blocks(pdf_path))
