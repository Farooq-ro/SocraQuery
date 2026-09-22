"""Deterministic selection of the document preprocessing pipeline.

This module never calls the LLM.  It inspects layout and heading-candidate
evidence, then returns one of:

    "A"  structured
    "B"  weakly structured
    "C"  unstructured
"""

from __future__ import annotations

from heading_signals import analyze_heading_signals, select_outline_headings

PIPELINE_A = "A"
PIPELINE_B = "B"
PIPELINE_C = "C"


def _strong_candidates(candidates, layout=None):
    """Heading evidence for pipeline choice, derived from this document.

    When layout is present, use trusted-signal outline selection.
    Without layout, keep numbered or longer title-like candidates only.
    """

    if layout is not None:
        profile = analyze_heading_signals(layout)
        return select_outline_headings(candidates, profile)

    selected = []
    for item in candidates:
        cues = item.get("cues") or []
        text = str(item.get("text") or "")
        words = text.split()
        if "numbering" in cues or 3 <= len(words) <= 12:
            selected.append(item)
    return selected


def _pages_with_candidates(candidates):
    return {item["page"] for item in candidates if item.get("page") is not None}


def _has_numbering(candidates):
    return any("numbering" in (item.get("cues") or []) for item in candidates)


def _font_tiers(candidates):
    """Count distinct font-size buckets among strong candidates."""

    sizes = sorted({round(item.get("font", 0), 1) for item in candidates if item.get("font")})
    if len(sizes) <= 1:
        return len(sizes)

    tiers = 1
    previous = sizes[0]
    for size in sizes[1:]:
        if size - previous >= 1.0:
            tiers += 1
            previous = size
    return tiers


def analyze_structure(candidates, layout=None):
    """Return deterministic structure metrics used by the selector."""

    page_count = 1
    block_count = 0
    if layout:
        page_count = max(1, layout.get("page_count") or 1)
        block_count = len(layout.get("blocks") or [])

    strong = _strong_candidates(candidates, layout)
    pages = _pages_with_candidates(strong if strong else candidates)
    total = len(candidates)
    strong_count = len(strong)

    return {
        "candidate_count": total,
        "strong_count": strong_count,
        "strong_ratio": (strong_count / total) if total else 0.0,
        "pages_with_headings": len(pages),
        "page_coverage": len(pages) / page_count,
        "has_numbering": _has_numbering(strong if strong else candidates),
        "font_tiers": _font_tiers(strong if strong else candidates),
        "candidates_per_page": total / page_count,
        "block_count": block_count,
        "page_count": page_count,
    }


def select_pipeline(candidates, layout=None):
    """Choose Pipeline A, B, or C from deterministic layout evidence.

    Philosophy:
    - Meaningful heading evidence → A (Python tree, fastest)
    - Partial but weak heading evidence → B (heading + paragraph LLM)
    - No meaningful heading evidence → C (embed then compact LLM)


    The selector makes a practical best-effort choice.  It does not require
    perfect structure; downstream validation and AI rebuild handle bad outcomes.
    """

    metrics = analyze_structure(candidates, layout)

    if metrics["candidate_count"] == 0 or metrics["strong_count"] == 0:
        return PIPELINE_C

    # Almost no reusable heading signal → unstructured.
    if (
        metrics["strong_count"] == 1
        and metrics["candidate_count"] <= 1
        and metrics["page_coverage"] < 0.2
        and not metrics["has_numbering"]
    ):
        return PIPELINE_C

    if metrics["strong_ratio"] < 0.1 and metrics["strong_count"] < 2:
        return PIPELINE_C

    # Multiple strong headings are enough on their own.
    if metrics["strong_count"] >= 3:
        return PIPELINE_A

    # Two strong headings plus any single supporting signal → structured path.
    if metrics["strong_count"] >= 2 and (
        metrics["strong_ratio"] >= 0.2
        or metrics["has_numbering"]
        or metrics["font_tiers"] >= 2
    ):
        return PIPELINE_A

    # Partial but useful heading structure → weakly structured.
    return PIPELINE_B
