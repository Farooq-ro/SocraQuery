"""Runtime metrics and reports for preprocessing pipeline runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from pipeline_validation import validate_coverage, validate_hierarchy


@dataclass
class PipelineRunReport:
    """Serializable summary of one preprocessing execution."""

    requested_pipeline: str
    used_pipeline: str
    auto_selected_pipeline: str | None
    fell_back: bool
    elapsed_ms: int
    generation_calls: int = 0
    embedding_calls: int = 0
    eval_tokens: int = 0
    prompt_tokens: int = 0
    heading_count: int = 0
    topic_count: int = 0
    subsection_count: int = 0
    execution_profile: dict[str, Any] = field(default_factory=dict)
    validation: dict[str, Any] = field(default_factory=dict)
    debug_log: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_pipeline": self.requested_pipeline,
            "used_pipeline": self.used_pipeline,
            "auto_selected_pipeline": self.auto_selected_pipeline,
            "fell_back": self.fell_back,
            "elapsed_ms": self.elapsed_ms,
            "generation_calls": self.generation_calls,
            "embedding_calls": self.embedding_calls,
            "eval_tokens": self.eval_tokens,
            "prompt_tokens": self.prompt_tokens,
            "heading_count": self.heading_count,
            "topic_count": self.topic_count,
            "subsection_count": self.subsection_count,
            "execution_profile": dict(self.execution_profile),
            "validation": dict(self.validation),
            "debug_log": list(self.debug_log),
        }


def build_run_report(
    *,
    requested_pipeline: str,
    used_pipeline: str,
    auto_selected_pipeline: str | None,
    fell_back: bool,
    elapsed_ms: int,
    usage: Mapping[str, int],
    artifacts: Mapping[str, Any],
    headings: Sequence[Mapping[str, Any]],
    blocks: Sequence[Mapping[str, Any]],
    execution_profile: Mapping[str, Any],
    debug_log: Sequence[str],
) -> PipelineRunReport:
    hierarchy = artifacts.get("hierarchy.json") or []
    resolved = artifacts.get("resolved_hierarchy.json") or []
    sections = (artifacts.get("sections.json") or {}).get("sections") or []
    subsections = (artifacts.get("subsections.json") or {}).get("subsections") or []
    excluded = (artifacts.get("excluded_blocks.json") or {}).get("excluded_blocks") or []

    hierarchy_validation = validate_hierarchy(hierarchy, resolved, list(blocks))
    coverage_validation = validate_coverage(sections, list(blocks), excluded)

    return PipelineRunReport(
        requested_pipeline=requested_pipeline,
        used_pipeline=used_pipeline,
        auto_selected_pipeline=auto_selected_pipeline,
        fell_back=fell_back,
        elapsed_ms=elapsed_ms,
        generation_calls=int(usage.get("generation_calls") or 0),
        embedding_calls=int(usage.get("embedding_calls") or 0),
        eval_tokens=int(usage.get("eval_tokens") or 0),
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        heading_count=len(headings),
        topic_count=len(hierarchy),
        subsection_count=len(subsections),
        execution_profile=dict(execution_profile),
        validation={
            "hierarchy": hierarchy_validation,
            "coverage": coverage_validation,
        },
        debug_log=list(debug_log),
    )
