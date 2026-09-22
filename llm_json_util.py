"""Extract the first JSON value from LLM text (stops before trailing prose)."""

from __future__ import annotations

import json
import re
from typing import Any


def _strip_fences(text: str) -> str:
    stripped = text.strip()
    fenced = re.search(
        r"```(?:json)?\s*(.*?)\s*```",
        stripped,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fenced:
        return fenced.group(1).strip()
    return stripped.replace("```json", "").replace("```", "").strip()


def parse_llm_json_value(text: Any, *, stage: str = "LLM response") -> Any:
    """Parse the first JSON object or array, ignoring trailing explanation text."""

    if text is None or not str(text).strip():
        raise ValueError(f"{stage}: empty response")

    cleaned = _strip_fences(str(text))
    start_candidates = [index for index in (cleaned.find("{"), cleaned.find("[")) if index >= 0]
    if not start_candidates:
        raise ValueError(f"{stage}: no JSON object or array found")

    start = min(start_candidates)
    decoder = json.JSONDecoder()
    try:
        value, _end = decoder.raw_decode(cleaned, start)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{stage}: invalid JSON ({exc})") from exc
    return value
