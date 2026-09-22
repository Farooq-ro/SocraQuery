"""Shared knowledge-base finalization for every preprocessing pipeline.

All pipelines produce the same downstream artifact contract:
headings, hierarchy, resolved_hierarchy, sections, subsections, topics, clusters,
optionally embeddings.json, and dual-mode section fields (full_topic_content,
intro_content, nested subtopics) when layout is available at ingest time.
"""

from __future__ import annotations

from clusterbuilder import build_clusters
from sectionextractor import extract_sections, extract_subsections
from semantic_context import build_embeddings_artifact
from topicenricher import enrich_topics

def validate_resolved_hierarchy(resolved_hierarchy):
    unresolved_topics = [
        item["topic"]
        for item in resolved_hierarchy
        if item.get("start_page") is None
        or item.get("start_y") is None
        or not item.get("start_block_id")
    ]
    if unresolved_topics:
        joined = ", ".join(unresolved_topics)
        raise ValueError(
            "Could not resolve a starting PDF heading for: " + joined
        )


def build_knowledge_artifacts(
    pdf_path,
    headings,
    hierarchy,
    resolved_hierarchy,
    *,
    layout=None,
    skip_enrich_llm=False,
    skip_cluster_llm=False,
    embeddings_artifact=None,
    topic_metadata=None,
):
    """Run the shared post-hierarchy stages and return identical artifact shapes."""

    validate_resolved_hierarchy(resolved_hierarchy)

    sections = extract_sections(pdf_path, resolved_hierarchy, layout=layout)
    subsections = extract_subsections(pdf_path, resolved_hierarchy, layout=layout)
    if topic_metadata:
        topics = topic_metadata
    else:
        topics = enrich_topics(resolved_hierarchy, use_llm=not skip_enrich_llm)
    clusters = build_clusters(topics, use_llm=not skip_cluster_llm)

    artifacts = {
        "headings.json": headings,
        "hierarchy.json": hierarchy,
        "resolved_hierarchy.json": resolved_hierarchy,
        "sections.json": {"sections": sections},
        "subsections.json": {"subsections": subsections},
        "topics.json": {"topics": topics},
        "clusters.json": clusters,
    }

    if embeddings_artifact is not None:
        artifacts["embeddings.json"] = embeddings_artifact
    elif layout is not None:
        try:
            artifacts["embeddings.json"] = build_embeddings_artifact(layout, headings)
        except Exception as exc:
            print(f"Embeddings skipped ({exc})")

    return artifacts
