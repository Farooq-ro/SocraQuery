"""Pipeline A content handlers for blocks that sit beneath outline headings.

Diagrams become Mermaid or JSON, tables become Markdown tables, and list/text
blocks become hierarchical Markdown. Other pipelines are unchanged.
"""

from __future__ import annotations

import json
import re
from typing import Any, Mapping, Sequence

_LIST_RE = re.compile(
    r"^\s*(?:[\-–—*•·▪▫◦‣⁃]|\(?[0-9ivxlcdm]+[.)]|[A-Za-z][.)])\s+\S",
    re.IGNORECASE,
)
_ARROW_RE = re.compile(r"\s*(?:->|→|⇒|➔|⟶)\s*")
_FLOW_WORDS = (
    "flowchart",
    "flow chart",
    "diagram",
    "architecture",
    "pipeline",
    "process flow",
)


def _block_kind(block: Mapping[str, Any]) -> str:
    kind = str(block.get("kind") or "").strip().lower()
    if kind in {"table", "diagram", "text"}:
        return kind
    if block.get("table_rows") or block.get("visual"):
        return "table" if block.get("table_rows") else "diagram"
    return "text"


def _is_list_text(text: str) -> bool:
    lines = [line for line in str(text or "").splitlines() if line.strip()]
    if len(lines) < 2:
        return bool(lines) and bool(_LIST_RE.match(lines[0]))
    matched = sum(1 for line in lines if _LIST_RE.match(line))
    return matched >= max(2, len(lines) // 2)


def _looks_like_diagram_text(text: str) -> bool:
    lowered = str(text or "").lower()
    if any(word in lowered for word in _FLOW_WORDS):
        return True
    return len(_ARROW_RE.findall(text or "")) >= 2


def classify_content_block(block: Mapping[str, Any]) -> str:
    """Route one source block to diagram, table, or list/text handling."""

    kind = _block_kind(block)
    if kind in {"table", "diagram"}:
        return kind
    text = str(block.get("text") or "")
    if _looks_like_diagram_text(text):
        return "diagram"
    if _is_list_text(text):
        return "list"
    return "text"


def render_markdown_table(block: Mapping[str, Any]) -> str:
    rows = block.get("table_rows")
    if isinstance(rows, list) and rows:
        from pdfprocess import table_rows_to_markdown

        markdown = table_rows_to_markdown(rows)
        if markdown:
            return markdown
    text = str(block.get("text") or "").strip()
    if text.startswith("|") and "\n|" in text:
        return text
    lines = [re.split(r"\s{2,}|\t+", line.strip()) for line in text.splitlines() if line.strip()]
    lines = [row for row in lines if len(row) >= 2]
    if len(lines) < 2:
        return text
    width = max(len(row) for row in lines)
    padded = [row + [""] * (width - len(row)) for row in lines]
    header = padded[0]
    body = padded[1:]
    rendered = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in body:
        rendered.append("| " + " | ".join(row) + " |")
    return "\n".join(rendered)


def render_list_markdown(text: str) -> str:
    lines = [line.rstrip() for line in str(text or "").splitlines() if line.strip()]
    if not lines:
        return ""
    bullets: list[str] = []
    for line in lines:
        stripped = line.strip()
        if _LIST_RE.match(stripped):
            cleaned = re.sub(
                r"^\s*(?:[\-–—*•·▪▫◦‣⁃]|\(?[0-9ivxlcdm]+[.)]|[A-Za-z][.)])\s+",
                "",
                stripped,
                flags=re.IGNORECASE,
            )
            indent = 0
            if line.startswith("    ") or line.startswith("\t"):
                indent = 1
            bullets.append(("  " * indent) + "- " + cleaned.strip())
        else:
            bullets.append("- " + stripped)
    return "\n".join(bullets)


def _mermaid_safe_id(index: int, label: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_") or f"n{index}"
    if slug[0].isdigit():
        slug = f"n_{slug}"
    return f"{slug}_{index}"


def render_diagram(block: Mapping[str, Any], nearby_text: str = "") -> str:
    """Turn visual/flow text into Mermaid, falling back to a JSON schema."""

    source = "\n".join(part for part in (str(block.get("text") or ""), nearby_text) if part).strip()
    parts = [part.strip() for part in _ARROW_RE.split(source) if part.strip()]
    if len(parts) >= 2:
        nodes = []
        seen: set[str] = set()
        for index, label in enumerate(parts):
            short = " ".join(label.split())[:48]
            node_id = _mermaid_safe_id(index, short)
            if node_id in seen:
                continue
            seen.add(node_id)
            nodes.append((node_id, short))
        if len(nodes) >= 2:
            lines = ["flowchart TD"]
            for node_id, label in nodes:
                safe = label.replace('"', "'")
                lines.append(f'    {node_id}["{safe}"]')
            for index in range(len(nodes) - 1):
                lines.append(f"    {nodes[index][0]} --> {nodes[index + 1][0]}")
            return "```mermaid\n" + "\n".join(lines) + "\n```"

    payload = {
        "type": "diagram",
        "format": "json",
        "page": block.get("page"),
        "block_id": block.get("id"),
        "visual": block.get("visual") or {},
        "nodes": [{"id": "content", "label": source[:120] or "Visual content"}],
        "edges": [],
    }
    return "```json\n" + json.dumps(payload, ensure_ascii=False, indent=2) + "\n```"


def render_content_block(block: Mapping[str, Any], *, nearby_text: str = "") -> str:
    kind = classify_content_block(block)
    if kind == "table":
        return render_markdown_table(block)
    if kind == "diagram":
        return render_diagram(block, nearby_text=nearby_text)
    text = str(block.get("text") or "").strip()
    if kind == "list" or _is_list_text(text):
        return render_list_markdown(text)
    return text


def apply_pipeline_a_content_handlers(
    artifacts: Mapping[str, Any],
    layout: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Rewrite Pipeline A section/subsection content with typed handlers."""

    blocks_by_id = {
        block["id"]: block
        for block in ((layout or {}).get("blocks") or [])
        if isinstance(block, Mapping) and block.get("id")
    }
    updated = dict(artifacts)
    sections_payload = dict(updated.get("sections.json") or {})
    sections = []
    for section in sections_payload.get("sections") or []:
        sections.append(_rewrite_section(section, blocks_by_id))
    sections_payload["sections"] = sections
    updated["sections.json"] = sections_payload

    subsections_payload = dict(updated.get("subsections.json") or {})
    subsections = []
    for subsection in subsections_payload.get("subsections") or []:
        subsections.append(_rewrite_section(subsection, blocks_by_id, content_key="content"))
    subsections_payload["subsections"] = subsections
    updated["subsections.json"] = subsections_payload
    return updated


def _rewrite_section(
    section: Mapping[str, Any],
    blocks_by_id: Mapping[str, Mapping[str, Any]],
    *,
    content_key: str = "content",
) -> dict[str, Any]:
    rewritten = dict(section)
    block_ids = section.get("block_ids") or [
        item.get("id") for item in (section.get("blocks") or []) if item.get("id")
    ]
    heading_id = section.get("start_block_id")
    body_ids = [block_id for block_id in block_ids if block_id and block_id != heading_id]
    nearby = "\n".join(
        str(blocks_by_id[block_id].get("text") or "")
        for block_id in body_ids
        if block_id in blocks_by_id
    )
    rendered_parts: list[str] = []
    for block_id in body_ids:
        source = blocks_by_id.get(block_id)
        if source is None:
            continue
        rendered = render_content_block(source, nearby_text=nearby)
        if rendered:
            rendered_parts.append(rendered)

    content = "\n\n".join(rendered_parts).strip()
    if content:
        rewritten[content_key] = content
        if "full_topic_content" in rewritten:
            rewritten["full_topic_content"] = content
        if "intro_content" in rewritten and not rewritten.get("subtopics"):
            rewritten["intro_content"] = content

        nested = []
        for subtopic in rewritten.get("subtopics") or []:
            nested.append(_rewrite_section(subtopic, blocks_by_id, content_key="content"))
        if nested:
            rewritten["subtopics"] = nested
    return rewritten
