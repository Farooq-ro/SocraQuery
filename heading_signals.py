"""Per-document heading-signal trust and outline selection.

Phase 1 inspects layout lines and marks cues trusted or untrusted.
Phase 2 scores candidates with trusted cues only, then cuts at this
document's strength knee.

Used by pipeline selection (shared evidence), Pipeline A outline building,
and Pipeline B's looser compact candidate set. Pipeline C does not select
headings.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Mapping, Sequence

NUMBERING_RE = re.compile(
    r"^\s*(?:chapter|unit|section)?\s*(?:\d+(?:\.\d+)*|[ivxlcdm]+)[.)\-:]?\s+",
    re.IGNORECASE,
)

UNIT_LABEL_RE = re.compile(
    r"^\s*(?:chapter|unit|section)\s*[-.:]?\s*(?:\d+|[ivxlcdm]+)\s*$",
    re.IGNORECASE,
)
_STOP_WORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "by",
    "for",
    "from",
    "in",
    "of",
    "on",
    "or",
    "post",
    "the",
    "to",
    "vs",
    "with",
}
_BOLD_TRUST_MAX_RATE = 0.35
_TITLE_CASE_TRUST_MAX_RATE = 0.45
_UPPERCASE_TRUST_MAX_RATE = 0.20
_UPPER_FONT_MAX_SHARE = 0.45
_FONT_TIER_GAP = 1.0


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _document_order_key(item: Mapping[str, Any]) -> tuple[int, int, float]:
    order = item.get("order")
    if order is None:
        order = item.get("index")
    return (
        _safe_int(order, 10**9),
        _safe_int(item.get("page"), 0),
        _safe_float(item.get("y"), 0.0),
    )


def _title_case_ratio(text):
    words = [word for word in re.findall(r"[A-Za-z][A-Za-z'-]*", text) if len(word) > 1]
    if not words:
        return 0.0
    return sum(word[0].isupper() for word in words) / len(words)


def _layout_lines(layout: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if not layout:
        return []
    lines = layout.get("lines") or []
    return [line for line in lines if isinstance(line, dict)]


def _rounded_font(value: Any) -> float | None:
    try:
        font = float(value or 0)
    except (TypeError, ValueError):
        return None
    if font <= 0:
        return None
    return round(font, 1)


def _font_tiers(sizes: Sequence[float], gap: float = _FONT_TIER_GAP) -> list[list[float]]:
    unique = sorted({round(size, 1) for size in sizes if size > 0})
    if not unique:
        return []
    tiers: list[list[float]] = [[unique[0]]]
    for size in unique[1:]:
        if size - tiers[-1][-1] >= gap:
            tiers.append([size])
        else:
            tiers[-1].append(size)
    return tiers


def _tier_index(font: float | None, tiers: Sequence[Sequence[float]]) -> int | None:
    if font is None:
        return None
    for index, tier in enumerate(tiers):
        if font in tier or any(abs(font - item) < 0.05 for item in tier):
            return index
    return None


_YEAR_PREFIX_RE = re.compile(r"^\s*(?:19|20)\d{2}\b")


def _is_structural_label(text: str) -> bool:
    stripped = str(text or "").strip()
    if not stripped:
        return False
    if UNIT_LABEL_RE.match(stripped):
        return True
    if _YEAR_PREFIX_RE.match(stripped):
        return False
    if NUMBERING_RE.match(stripped) and len(stripped.split()) <= 12:
        return True
    return False


def _is_numbered_text(text: str) -> bool:
    return _is_structural_label(text)


def is_phrase_fragment(text: str) -> bool:
    """True for incomplete or stopword-like labels that should not enter the outline."""

    stripped = str(text or "").strip()
    if not stripped:
        return True
    if _is_structural_label(stripped):
        return False
    if stripped.endswith(","):
        return True

    words = stripped.split()
    cleaned = [re.sub(r"[^a-z0-9]+", "", word.lower()) for word in words]
    cleaned = [word for word in cleaned if word]
    if not cleaned:
        return True
    if len(cleaned) <= 2 and all(word in _STOP_WORDS or len(word) <= 2 for word in cleaned):
        return True
    if len(cleaned) == 1:
        word = words[0]
        letters = re.sub(r"[^A-Za-z]", "", word)
        if len(letters) < 4:
            return True
        if word.islower():
            return True
    if len(cleaned) == 2 and all(word.islower() for word in words):
        return True
    return False


def analyze_heading_signals(layout: Mapping[str, Any] | None) -> dict[str, Any]:
    """Mark layout cues trusted or untrusted for this document."""

    lines = _layout_lines(layout)
    fonts = [_rounded_font(line.get("font")) for line in lines]
    fonts = [font for font in fonts if font is not None]
    font_counts = Counter(fonts)
    body_font = font_counts.most_common(1)[0][0] if font_counts else None
    tiers = _font_tiers(fonts)
    body_tier = _tier_index(body_font, tiers)
    upper_count = 0
    if body_tier is not None:
        for line in lines:
            font = _rounded_font(line.get("font"))
            index = _tier_index(font, tiers)
            if index is not None and index > body_tier:
                upper_count += 1
    line_count = max(1, len(lines))
    upper_share = upper_count / line_count
    bold_rate = sum(1 for line in lines if line.get("bold")) / line_count
    numbered_lines = sum(
        1 for line in lines if _is_numbered_text(str(line.get("text") or ""))
    )
    title_case_rate = sum(
        1
        for line in lines
        if _title_case_ratio(str(line.get("text") or "")) >= 0.6
    ) / line_count
    uppercase_rate = sum(
        1
        for line in lines
        if str(line.get("text") or "").isupper()
        and any(char.isalpha() for char in str(line.get("text") or ""))
    ) / line_count

    xs = [round(float(line.get("x") or 0), 0) for line in lines if line.get("x") is not None]
    x_counts = Counter(xs)
    dominant_x_share = (x_counts.most_common(1)[0][1] / len(xs)) if xs else 1.0

    font_trusted = (
        body_font is not None
        and len(tiers) >= 2
        and body_tier is not None
        and body_tier < len(tiers) - 1
        and 0 < upper_share <= _UPPER_FONT_MAX_SHARE
    )
    bold_trusted = 0 < bold_rate < _BOLD_TRUST_MAX_RATE
    numbering_trusted = numbered_lines >= 2
    title_case_trusted = 0 < title_case_rate < _TITLE_CASE_TRUST_MAX_RATE
    uppercase_trusted = 0 < uppercase_rate < _UPPERCASE_TRUST_MAX_RATE
    x_indent_trusted = bool(xs) and dominant_x_share < 0.85 and len(x_counts) >= 2

    trust = {
        "font": font_trusted,
        "bold": bold_trusted,
        "numbering": numbering_trusted,
        "title_case": title_case_trusted,
        "uppercase": uppercase_trusted,
        "x_indent": x_indent_trusted,
    }
    return {
        "trust": trust,
        "body_font": body_font,
        "font_tiers": tiers,
        "body_tier": body_tier,
        "upper_share": upper_share,
        "bold_rate": bold_rate,
        "numbered_lines": numbered_lines,
        "title_case_rate": title_case_rate,
        "uppercase_rate": uppercase_rate,
        "dominant_x_share": dominant_x_share,
        "line_count": len(lines),
    }


def print_heading_signal_profile(profile: Mapping[str, Any]) -> None:
    trust = profile.get("trust") or {}
    print("\n===== HEADING SIGNAL TRUST =====\n")
    print(
        f"font: {'trusted' if trust.get('font') else 'untrusted'} | "
        f"body={profile.get('body_font')} | "
        f"tiers={len(profile.get('font_tiers') or [])} | "
        f"upper_share={100 * float(profile.get('upper_share') or 0):.0f}%"
    )
    print(
        f"bold: {'trusted' if trust.get('bold') else 'untrusted'} | "
        f"bold_rate={100 * float(profile.get('bold_rate') or 0):.0f}%"
    )
    print(
        f"numbering: {'trusted' if trust.get('numbering') else 'untrusted'} | "
        f"numbered_lines={profile.get('numbered_lines', 0)}"
    )
    print(
        f"title_case: {'trusted' if trust.get('title_case') else 'untrusted'} | "
        f"rate={100 * float(profile.get('title_case_rate') or 0):.0f}%"
    )
    print(
        f"uppercase: {'trusted' if trust.get('uppercase') else 'untrusted'} | "
        f"rate={100 * float(profile.get('uppercase_rate') or 0):.0f}%"
    )
    print(
        f"x_indent: {'trusted' if trust.get('x_indent') else 'untrusted'} | "
        f"dominant_x_share={100 * float(profile.get('dominant_x_share') or 0):.0f}%"
    )
    print("\n================================\n")


def _is_upper_font_tier(candidate: Mapping[str, Any], profile: Mapping[str, Any]) -> bool:
    if not (profile.get("trust") or {}).get("font"):
        return False
    font = _rounded_font(candidate.get("font"))
    index = _tier_index(font, profile.get("font_tiers") or [])
    body_tier = profile.get("body_tier")
    return index is not None and body_tier is not None and index > body_tier


def document_heading_strength(candidate: Mapping[str, Any], profile: Mapping[str, Any]) -> int:
    """Score a candidate using only cues trusted for this document."""

    trust = profile.get("trust") or {}
    text = str(candidate.get("text") or "")
    strength = 0
    cues = set(candidate.get("cues") or [])

    if trust.get("numbering") and _is_structural_label(text):
        strength += 3

    if _is_upper_font_tier(candidate, profile):
        font = _rounded_font(candidate.get("font"))
        index = _tier_index(font, profile.get("font_tiers") or [])
        body_tier = profile.get("body_tier") or 0
        strength += 1 + max(1, (index or 0) - body_tier)

    if trust.get("bold") and (candidate.get("bold") or "bold" in cues):
        strength += 1

    if trust.get("title_case") and (
        "title_case" in cues or _title_case_ratio(text) >= 0.6
    ):
        strength += 1

    if trust.get("uppercase") and (
        "uppercase" in cues
        or (text.isupper() and any(char.isalpha() for char in text))
    ):
        strength += 1

    words = text.split()
    if 3 <= len(words) <= 12:
        strength += 1

    return strength


def select_outline_headings(
    candidates: Sequence[Mapping[str, Any]],
    profile: Mapping[str, Any],
    *,
    mode_offset: int = 2,
    max_items: int | None = None,
) -> list[dict[str, Any]]:
    """Keep outline headings for this document from trusted-signal strength.

    ``mode_offset`` is added to this document's modal strength. Pipeline A
    uses 2; Pipeline B uses 1 for a looser set. ``max_items`` caps B's LLM
    payload after ranking by strength.
    """

    scored: list[tuple[int, Mapping[str, Any]]] = []
    for candidate in candidates:
        text = str(candidate.get("text") or "")
        structural = _is_structural_label(text)
        if is_phrase_fragment(text) and not structural:
            continue
        strength = document_heading_strength(candidate, profile)
        if strength <= 0 and not (structural and (profile.get("trust") or {}).get("numbering")):
            continue
        scored.append((strength, candidate))

    if not scored:
        return []

    strengths = [strength for strength, _ in scored]
    mode = Counter(strengths).most_common(1)[0][0]
    cut = min(mode + mode_offset, max(strengths))
    numbering_trusted = bool((profile.get("trust") or {}).get("numbering"))
    selected: list[dict[str, Any]] = []
    for strength, candidate in scored:
        text = str(candidate.get("text") or "")
        structural = _is_structural_label(text)
        keep = (
            strength >= cut
            or (structural and numbering_trusted)
            or _is_upper_font_tier(candidate, profile)
        )
        if keep:
            item = dict(candidate)
            item["document_strength"] = strength
            selected.append(item)

    if max_items is not None and len(selected) > max_items:
        selected.sort(
            key=lambda item: (
                -_safe_int(item.get("document_strength"), 0),
                _document_order_key(item),
            )
        )
        selected = selected[:max_items]

    selected.sort(key=_document_order_key)
    return selected


def draft_weak_hierarchy(
    candidates: Sequence[Mapping[str, Any]],
    profile: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Python-only topic/subtopic draft for Pipeline B (no LLM).

    Unit/chapter boundary labels open an outline category (not a topic).
    Upper-font-tier lines open a new topic. Following compact candidates
    become subtopics of the current topic.
    """

    from document_outline_categories import is_outline_category_label

    hierarchy: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    current_category: str | None = None

    for candidate in candidates:
        text = str(candidate.get("text") or "").strip()
        if not text:
            continue
        if is_outline_category_label(text):
            if current is not None:
                hierarchy.append(current)
                current = None
            current_category = text
            continue
        opens_topic = bool(UNIT_LABEL_RE.match(text) or _is_upper_font_tier(candidate, profile))
        if current is None or opens_topic:
            if current is not None:
                hierarchy.append(current)
            current = {"topic": text, "subtopics": []}
            if current_category:
                current["category"] = current_category
            continue
        current["subtopics"].append(text)

    if current is not None:
        hierarchy.append(current)
    return hierarchy
