"""High-recall, deterministic heading-candidate detection.

Shared flow:
    Extract layout lines (with frozen bounding boxes from PyMuPDF)
    → Geometry / wrap / ToC guards
    → Typography-aware scoring
    → Occurrence resolution (all candidates preserved)
    → Canonical heading objects
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Mapping, Sequence

NUMBERING_RE = re.compile(
    r"^\s*(?:chapter|unit|section)?\s*(?:\d+(?:\.\d+)*|[ivxlcdm]+)[.)\-:]?\s+",
    re.IGNORECASE,
)
_DECORATIVE_RE = re.compile(r"^[\W_]+$")
_SEPARATOR_RE = re.compile(r"^[.\-_=*·•]{2,}$")
_BULLET_ONLY_RE = re.compile(r"^[\s•·▪▫◦‣⁃\-–—*]+$", re.UNICODE)
_TERMINAL_PUNCT_RE = re.compile(r"[.?!:]\s*$")
_DOT_LEADER_RE = re.compile(r"(?:\.{2,}|(?:\.\s+){2,})")
_TRAILING_PAGE_NUM_RE = re.compile(r"(?:\.{2,}|\s{4,})\d{1,4}\s*$")

_MAX_TEXT_LENGTH = 100
_MAX_COLON_COUNT = 2
_SHORT_LINE_BONUS_LENGTH = 60
_TOC_PAGE_DENSITY_THRESHOLD = 0.70
_TOC_MIN_PAGE_LINES = 6
_PAGE_TOP_MARGIN_PT = 72.0
_SINGLE_LINE_HEIGHT_FACTOR = 1.8
_TIGHT_GAP_FACTOR = 0.35
_ISOLATION_GAP_FACTOR = 1.2

# Typography scoring weights
_FONT_SIZE_DIVERGENCE_WEIGHT = 1.5
_BOLD_BONUS = 2.0
_COLOR_DIVERGENCE_BONUS_MAX = 2.0
_ISOLATION_BONUS = 2.0
_SHORT_GEOMETRY_BONUS = 1.0
_NUMBERING_BONUS = 1.0
_UPPERCASE_BONUS = 1.0
_PENALTY_TRAILING_PERIOD = 1.0
_PENALTY_EXCESS_PUNCT = 1.0


def _title_case_ratio(text: str) -> float:
    words = [word for word in re.findall(r"[A-Za-z][A-Za-z'-]*", text) if len(word) > 1]
    if not words:
        return 0.0
    return sum(word[0].isupper() for word in words) / len(words)


def _excessive_punctuation(text: str) -> bool:
    punct_chars = sum(1 for char in text if char in "!?.,:;…")
    if punct_chars >= 2:
        return True
    if punct_chars > 0 and len(text) < 10:
        return True
    return False


def _is_skippable_line(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    if stripped.isdigit():
        return True
    if _SEPARATOR_RE.match(stripped):
        return True
    if _DECORATIVE_RE.match(stripped) and not re.search(r"[A-Za-z0-9]", stripped):
        return True
    return False


def _is_standalone_symbol(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    if _BULLET_ONLY_RE.match(stripped):
        return True
    if _SEPARATOR_RE.match(stripped):
        return True
    if _DECORATIVE_RE.match(stripped) and not re.search(r"[A-Za-z0-9]", stripped):
        return True
    return False


def _freeze_bbox(line: Mapping[str, Any]) -> dict[str, float]:
    """Copy bounding box coordinates from the extracted line snapshot."""

    coords = line.get("coordinates") or {}
    if coords:
        return {
            "x0": round(float(coords.get("x0", 0)), 2),
            "y0": round(float(coords.get("y0", 0)), 2),
            "x1": round(float(coords.get("x1", 0)), 2),
            "y1": round(float(coords.get("y1", 0)), 2),
        }
    return {
        "x0": round(float(line.get("x", 0)), 2),
        "y0": round(float(line.get("y", 0)), 2),
        "x1": round(float(line.get("x", 0)), 2),
        "y1": round(float(line.get("y", 0)), 2),
    }


def _line_height(line: Mapping[str, Any]) -> float:
    bbox = _freeze_bbox(line)
    height = bbox["y1"] - bbox["y0"]
    if height > 0:
        return height
    font = float(line.get("font") or 0)
    return font if font > 0 else 12.0


def _occupies_single_visual_line(line: Mapping[str, Any]) -> bool:
    height = _line_height(line)
    font_size = float(line.get("font") or 0)
    if font_size <= 0:
        return True
    return height <= font_size * _SINGLE_LINE_HEIGHT_FACTOR


def _previous_significant_line_on_page(
    line_index: int,
    lines: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    page = lines[line_index]["page"]
    for index in range(line_index - 1, -1, -1):
        candidate = lines[index]
        if candidate["page"] != page:
            break
        if _is_skippable_line(str(candidate.get("text") or "")):
            continue
        return candidate
    return None


def _gap_above(current: Mapping[str, Any], previous: Mapping[str, Any]) -> float:
    current_bbox = _freeze_bbox(current)
    previous_bbox = _freeze_bbox(previous)
    return current_bbox["y0"] - previous_bbox["y1"]


def _is_paragraph_wrap(line_index: int, lines: Sequence[Mapping[str, Any]]) -> bool:
    """Reject mid-sentence wraps: tight vertical gap and no terminal punctuation above."""

    previous = _previous_significant_line_on_page(line_index, lines)
    if previous is None:
        return False

    gap = _gap_above(lines[line_index], previous)
    line_height = _line_height(lines[line_index])
    if gap >= line_height * _TIGHT_GAP_FACTOR:
        return False

    previous_text = str(previous.get("text") or "").strip()
    return not _TERMINAL_PUNCT_RE.search(previous_text)


def _is_near_page_top(line: Mapping[str, Any]) -> bool:
    bbox = _freeze_bbox(line)
    return bbox["y0"] <= _PAGE_TOP_MARGIN_PT


def _has_spatial_isolation_above(
    line_index: int,
    lines: Sequence[Mapping[str, Any]],
) -> bool:
    line = lines[line_index]
    if _is_near_page_top(line):
        return True

    previous = _previous_significant_line_on_page(line_index, lines)
    if previous is None:
        return True

    gap_above = _gap_above(line, previous)
    line_height = _line_height(line)
    return gap_above >= line_height * _ISOLATION_GAP_FACTOR


def _passes_geometry_filters(
    line: Mapping[str, Any],
    line_index: int,
    lines: Sequence[Mapping[str, Any]],
) -> bool:
    text = str(line.get("text") or "").strip()
    if len(text) < 2:
        return False
    if not any(char.isalnum() for char in text):
        return False
    if _is_standalone_symbol(text):
        return False
    if not _occupies_single_visual_line(line):
        return False
    if len(text) > _MAX_TEXT_LENGTH:
        return False
    if text.count(":") > _MAX_COLON_COUNT:
        return False
    if _is_paragraph_wrap(line_index, lines):
        return False
    return True


def _is_index_item(text: str) -> bool:
    """Flag ToC/index rows via dot leaders or trailing page numbers."""

    if _DOT_LEADER_RE.search(text):
        return True
    if _TRAILING_PAGE_NUM_RE.search(text):
        return True
    return False


def _document_baseline(lines: Sequence[Mapping[str, Any]]) -> tuple[float, tuple[int, int, int] | None]:
    """Most common body font size and RGB color across all extracted lines."""

    font_counter: Counter[float] = Counter()
    color_counter: Counter[tuple[int, int, int]] = Counter()

    for line in lines:
        font = float(line.get("font") or 0)
        if font > 0:
            font_counter[round(font, 1)] += 1
        color = line.get("color")
        if isinstance(color, (list, tuple)) and len(color) == 3:
            color_counter[tuple(int(channel) for channel in color)] += 1

    body_font = font_counter.most_common(1)[0][0] if font_counter else 0.0
    body_color = color_counter.most_common(1)[0][0] if color_counter else None
    return body_font, body_color


def _color_distance(
    left: tuple[int, int, int] | None,
    right: tuple[int, int, int] | None,
) -> float:
    if left is None or right is None:
        return 0.0
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)))


def _color_divergence_bonus(
    candidate_color: Any,
    baseline_color: tuple[int, int, int] | None,
) -> float:
    if not isinstance(candidate_color, (list, tuple)) or len(candidate_color) != 3:
        return 0.0
    if baseline_color is None:
        return 0.0
    rgb = tuple(int(channel) for channel in candidate_color)
    normalized_distance = min(1.0, _color_distance(rgb, baseline_color) / 441.67)
    if normalized_distance <= 0.05:
        return 0.0
    return _COLOR_DIVERGENCE_BONUS_MAX * normalized_distance


def _score_heading_candidate(
    line: Mapping[str, Any],
    baseline_font: float,
    baseline_color: tuple[int, int, int] | None,
    line_index: int,
    lines: Sequence[Mapping[str, Any]],
) -> int:
    """Typography-aware score for geometry-eligible lines only."""

    text = str(line.get("text") or "").strip()
    score = 0.0
    font_size = float(line.get("font") or 0)

    if baseline_font > 0 and font_size > 0:
        divergence = font_size - baseline_font
        if divergence > 0:
            score += divergence * _FONT_SIZE_DIVERGENCE_WEIGHT

    if line.get("bold"):
        score += _BOLD_BONUS

    score += _color_divergence_bonus(line.get("color"), baseline_color)

    if _has_spatial_isolation_above(line_index, lines):
        score += _ISOLATION_BONUS

    if len(text) < _SHORT_LINE_BONUS_LENGTH and not text.endswith("."):
        score += _SHORT_GEOMETRY_BONUS

    if NUMBERING_RE.match(text):
        score += _NUMBERING_BONUS
    if text.isupper() and any(char.isalpha() for char in text):
        score += _UPPERCASE_BONUS

    if text.endswith("."):
        score -= _PENALTY_TRAILING_PERIOD
    if _excessive_punctuation(text):
        score -= _PENALTY_EXCESS_PUNCT

    return max(0, int(round(score)))


def _candidate_cues(
    line: Mapping[str, Any],
    baseline_font: float,
    line_index: int,
    lines: Sequence[Mapping[str, Any]],
) -> list[str]:
    text = str(line.get("text") or "").strip()
    cues: list[str] = []
    if NUMBERING_RE.match(text):
        cues.append("numbering")
    if baseline_font > 0 and float(line.get("font") or 0) >= baseline_font * 1.05:
        cues.append("larger_font")
    if line.get("bold"):
        cues.append("bold")
    if len(text) <= _MAX_TEXT_LENGTH:
        cues.append("short")
    if _title_case_ratio(text) >= 0.6:
        cues.append("title_case")
    if text.isupper() and any(char.isalpha() for char in text):
        cues.append("uppercase")
    if (
        text.endswith(":")
        and len(text) <= _MAX_TEXT_LENGTH
        and len(text.split()) <= 12
        and "title_case" not in cues
    ):
        cues.append("title_case")
    if _has_spatial_isolation_above(line_index, lines):
        cues.append("isolated_above")
    return cues


def _flag_toc_pages(
    lines: Sequence[Mapping[str, Any]],
    preliminary_indices: Sequence[int],
) -> set[int]:
    """Pages where heading-like line density exceeds 40% are treated as ToC/syllabus."""

    page_line_totals: Counter[int] = Counter()
    page_candidate_totals: Counter[int] = Counter()

    for index, line in enumerate(lines):
        page = int(line.get("page") or 1)
        if _is_skippable_line(str(line.get("text") or "")):
            continue
        page_line_totals[page] += 1

    for index in preliminary_indices:
        page = int(lines[index].get("page") or 1)
        page_candidate_totals[page] += 1

    toc_pages: set[int] = set()
    for page, total_lines in page_line_totals.items():
        if total_lines < _TOC_MIN_PAGE_LINES:
            continue
        density = page_candidate_totals[page] / total_lines
        if density > _TOC_PAGE_DENSITY_THRESHOLD:
            toc_pages.add(page)
    return toc_pages


def _is_heading_eligible(
    line: Mapping[str, Any],
    line_index: int,
    lines: Sequence[Mapping[str, Any]],
    toc_pages: set[int],
) -> bool:
    """Stage 1 eligibility — no requirement for body text below the candidate."""

    text = str(line.get("text") or "").strip()
    if int(line.get("page") or 0) in toc_pages:
        return False
    if _is_index_item(text):
        return False
    return _passes_geometry_filters(line, line_index, lines)


def _build_candidate(
    line: Mapping[str, Any],
    line_index: int,
    score: int,
    cues: list[str],
) -> dict[str, Any]:
    text = str(line.get("text") or "").strip()
    bbox = _freeze_bbox(line)
    return {
        "text": text,
        "score": score,
        "page": line["page"],
        "font": line.get("font"),
        "y": bbox["y0"],
        "x": bbox["x0"],
        "bold": line.get("bold"),
        "color": line.get("color"),
        "cues": cues,
        "block_id": line.get("block_id"),
        "line_id": line.get("id"),
        "order": line.get("order", line_index),
        "line_index": line_index,
        "coordinates": bbox,
    }


def _print_eligible_heading_candidates(candidates: Sequence[Mapping[str, Any]]) -> None:
    print("\n===== ELIGIBLE HEADING CANDIDATES =====\n")
    if not candidates:
        print("(none)")
    else:
        for item in candidates:
            print(
                f"[{item.get('order', '?')}] "
                f"{item['text']} (score={item.get('score', 0)})"
            )
    print("\n======================================\n")


def _collect_eligible_scored_candidates(layout: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Stage 1 geometry guards, ToC exclusion, then typography scoring."""

    lines = layout["lines"]
    baseline_font, baseline_color = _document_baseline(lines)

    preliminary_indices: list[int] = []
    for line_index, line in enumerate(lines):
        text = str(line.get("text") or "").strip()
        if not text or text.isdigit():
            continue
        if _passes_geometry_filters(line, line_index, lines):
            preliminary_indices.append(line_index)

    toc_pages = _flag_toc_pages(lines, preliminary_indices)

    candidates: list[dict[str, Any]] = []
    for line_index in preliminary_indices:
        line = lines[line_index]
        if not _is_heading_eligible(line, line_index, lines, toc_pages):
            continue

        cues = _candidate_cues(line, baseline_font, line_index, lines)
        score = _score_heading_candidate(
            line,
            baseline_font,
            baseline_color,
            line_index,
            lines,
        )
        candidates.append(_build_candidate(line, line_index, score, cues))

    return candidates


def _collect_heading_candidates(layout: Mapping[str, Any]) -> list[dict[str, Any]]:
    candidates = _collect_eligible_scored_candidates(layout)
    _print_eligible_heading_candidates(candidates)
    return candidates


def _document_sort_key(item: Mapping[str, Any]) -> tuple[int, float, int]:
    return (
        _safe_sort_int(item.get("page"), 0),
        _safe_sort_float(item.get("y"), 0.0),
        _safe_sort_int(item.get("order"), 0),
    )


def resolve_heading_occurrences(
    candidates: Sequence[Mapping[str, Any]],
    layout: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return all heading candidates in document order without text deduplication."""

    if not candidates:
        return []

    return sorted([dict(candidate) for candidate in candidates], key=_document_sort_key)


def _safe_sort_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_sort_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _assign_sequential_order(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(
        candidates,
        key=lambda item: (
            _safe_sort_int(item.get("page"), 0),
            _safe_sort_float(item.get("y"), 0.0),
        ),
    )
    for index, candidate in enumerate(ordered, start=1):
        candidate["order"] = index
    return ordered


def _create_heading_objects(canonical_candidates: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    ordered_candidates = _assign_sequential_order([dict(item) for item in canonical_candidates])
    headings: list[dict[str, Any]] = []
    for index, candidate in enumerate(ordered_candidates):
        bbox = candidate.get("coordinates") or {}
        headings.append({
            "id": f"h{index:06d}",
            "index": index,
            "order": candidate["order"],
            "text": candidate["text"],
            "score": candidate["score"],
            "page": candidate["page"],
            "font": candidate.get("font"),
            "y": candidate.get("y"),
            "x": candidate.get("x"),
            "bold": candidate.get("bold"),
            "color": candidate.get("color"),
            "cues": candidate.get("cues"),
            "block_id": candidate.get("block_id"),
            "line_id": candidate.get("line_id"),
            "coordinates": dict(bbox),
        })
    return headings


def detect_headings(pdf_path, layout=None):
    """Return canonical heading objects in document order."""

    if layout is None:
        from pdfprocess import extract_document_layout

        layout = extract_document_layout(pdf_path)
    raw_candidates = _collect_eligible_scored_candidates(layout)
    canonical_candidates = resolve_heading_occurrences(raw_candidates, layout)
    return _create_heading_objects(canonical_candidates)


get_headings = detect_headings
get_headin = get_headings
