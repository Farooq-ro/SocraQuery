"""Coordination layer for SocraQuery's permanent preprocessing architecture.

Shared stages:
    layout extraction → heading detection → occurrence resolution
    → pipeline selection → pre-map → hierarchy strategy (A / B / C)
    → post-map → section extraction → enrich → cluster → save

Only the hierarchy-generation strategy differs between pipelines.
If the preferred pipeline fails, ingest falls back A → B → C, then a
last-resort anchored topic so upload does not abort.

Embed and generate never run at the same time.
"""

from pathlib import Path
import io
import time
from contextlib import redirect_stdout
from typing import Any

from content_handlers import apply_pipeline_a_content_handlers
from data_manager import DataManager
from heading_mapper import (
    attach_heading_snippets,
    map_hierarchy,
    pre_map_headings,
)
from headingdirectory import detect_headings
from heading_signals import (
    analyze_heading_signals,
    draft_weak_hierarchy,
    print_heading_signal_profile,
    select_outline_headings,
)
from hierarchy_strategies import (
    PIPELINE_A_CLEANUP_MAX,
    HierarchyStrategyError,
    build_hierarchy_from_semantic_index,
    cleanup_structured_hierarchy,
    improve_weak_hierarchy,
)
from document_outline_categories import (
    finalize_outline_hierarchy,
    finalize_outline_with_resolved,
    nest_hierarchy_groups,
    normalize_outline_category_mode,
    sync_categories_to_resolved,
)
from knowledge_builder import build_knowledge_artifacts
from llm import embed, LLMGenerationError, get_usage_counters, reset_usage_counters
from pdfprocess import extract_document_layout
from pipeline_run_report import build_run_report
from pipeline_selector import PIPELINE_A, PIPELINE_B, PIPELINE_C, select_pipeline
from pipeline_accumulator import AccumulatorError, context_chunks_from_blocks

PIPELINE_TRY_ORDER = (PIPELINE_A, PIPELINE_B, PIPELINE_C)
_LLM_HIERARCHY_ERRORS = (HierarchyStrategyError, LLMGenerationError, AccumulatorError)


def fallback_pipeline_order(selected):
    """Preferred pipeline first, then remaining A → B → C. Never retry A after B."""

    if selected not in PIPELINE_TRY_ORDER:
        selected = PIPELINE_C
    start = PIPELINE_TRY_ORDER.index(selected)
    return list(PIPELINE_TRY_ORDER[start:])


def _topic_is_resolved(item):
    return (
        item.get("start_page") is not None
        and item.get("start_y") is not None
        and bool(item.get("start_block_id"))
    )


def _has_unresolved(resolved_hierarchy):
    return any(not _topic_is_resolved(item) for item in resolved_hierarchy)


def _public_hierarchy(flat_hierarchy):
    """Build nested hierarchy.json payload from finalized flat topic rows."""

    rows = []
    for item in flat_hierarchy:
        subtopics = []
        for sub in item.get("subtopics") or []:
            if isinstance(sub, dict):
                text = str(sub.get("text") or sub.get("title") or "").strip()
            else:
                text = str(sub).strip()
            if text:
                subtopics.append(text)
        row = {"topic": item.get("topic"), "subtopics": subtopics}
        if item.get("category"):
            row["category"] = item["category"]
        rows.append(row)
    return nest_hierarchy_groups(rows)


def _python_draft_hierarchy(
    candidates,
    profile,
    headings,
    layout,
    *,
    use_embeddings=False,
):
    """Build hierarchy from Python rules when LLM steps fail."""

    draft = draft_weak_hierarchy(candidates, profile)
    if not draft:
        raise ValueError("Python draft produced no topics.")
    resolved = _post_map_hierarchy(
        draft,
        headings or candidates,
        layout=layout,
        use_embeddings=use_embeddings,
    )
    return draft, resolved


def _post_map_hierarchy(
    hierarchy,
    headings,
    *,
    layout=None,
    use_embeddings=False,
):
    """Token two-pointer first; embeddings only afterward if leftovers remain."""

    resolved = map_hierarchy(hierarchy, headings)
    if use_embeddings and layout and _has_unresolved(resolved):
        try:
            resolved = map_hierarchy(
                hierarchy,
                headings,
                all_raw_blocks=layout.get("blocks"),
                embedding_fn=embed,
            )
        except Exception as embed_exc:
            err = str(embed_exc).lower()
            if any(token in err for token in ("embedding", "ollama", "connectex", "connection")):
                print(f"Post-map embedding skipped ({embed_exc}); using token matches")
            else:
                raise
    return resolved


def _finalize_hierarchy_rows(processor, hierarchy):
    return finalize_outline_hierarchy(
        hierarchy,
        processor._outline_category_mode,
        processor._outline_category_hint,
    )


class DocumentProcessor:
    """Orchestrate preprocessing without owning strategy implementations."""

    def __init__(self, data_manager=None):
        self.data_manager = data_manager if data_manager is not None else DataManager()
        self.last_execution_profile: dict[str, Any] = {}
        self._outline_category_mode = "auto"
        self._outline_category_hint: str | None = None
        self._context_chunks: list[Any] = []

    def process(
        self,
        pdf_path,
        *,
        persist=False,
        forced_pipeline=None,
        allow_fallback=True,
        start_page=None,
        end_page=None,
        excluded_pages=None,
        outline_category_mode: str = "auto",
        outline_category_hint: str | None = None,
        category_id: str | None = None,
        category_name: str | None = None,
        doc_id: str | None = None,
        doc_name: str | None = None,
        seed_context_state: str | None = None,
    ):
        """Build knowledge artifacts for ``pdf_path``.

        When ``forced_pipeline`` is set (A/B/C), that pipeline is requested first.
        ``allow_fallback`` controls whether later pipelines run after a failure.
        Optional ``start_page``, ``end_page``, and ``excluded_pages`` filter the
        document before heading detection and pipeline selection.
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.is_file():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        reset_usage_counters()
        self.last_execution_profile = {}
        self._context_chunks = []
        self._outline_category_mode = normalize_outline_category_mode(outline_category_mode)
        self._outline_category_hint = (
            str(outline_category_hint).strip() if outline_category_hint else None
        )
        debug_buffer = io.StringIO()
        start = time.perf_counter()

        with redirect_stdout(debug_buffer):
            layout = extract_document_layout(
                pdf_path,
                start_page=start_page,
                end_page=end_page,
                excluded_pages=excluded_pages,
            )
            headings = detect_headings(pdf_path, layout)
            self._context_chunks = context_chunks_from_blocks(
                layout.get("blocks") or [],
                headings=headings,
                category_id=category_id,
                category_name=category_name,
                doc_id=doc_id,
                doc_name=doc_name or pdf_path.name,
                seed_context_state=seed_context_state,
            )
            auto_selected = select_pipeline(headings, layout)
            requested = forced_pipeline or auto_selected
            if requested not in PIPELINE_TRY_ORDER:
                requested = PIPELINE_C

            if allow_fallback:
                order = fallback_pipeline_order(requested)
            else:
                order = [requested]

            print(f"Requested preprocessing pipeline: {requested}")
            if forced_pipeline:
                print(f"Auto-detected pipeline (reference only): {auto_selected}")
            if order != [requested]:
                print(f"Fallback order: {' -> '.join(order)}")

            artifacts = None
            used = requested
            last_resort = False
            for index, name in enumerate(order):
                try:
                    artifacts = self._run_named_pipeline(name, pdf_path, layout, headings)
                    used = name
                    break
                except Exception as exc:
                    nxt = order[index + 1] if index + 1 < len(order) else None
                    if nxt:
                        print(f"Pipeline {name} failed ({exc}); falling back to {nxt}")
                    else:
                        print(f"Pipeline {name} failed ({exc}); using last-resort structure")

            if artifacts is None:
                artifacts = self._last_resort_artifacts(pdf_path, layout, headings)
                used = PIPELINE_C
                last_resort = True
                self.last_execution_profile = {
                    "pipeline": PIPELINE_C,
                    "strategy": "last_resort_single_topic",
                    "last_resort": True,
                }

        elapsed_ms = int((time.perf_counter() - start) * 1000)
        debug_log = [
            line for line in debug_buffer.getvalue().splitlines() if line.strip()
        ]
        fell_back = used != requested or last_resort

        run_report = build_run_report(
            requested_pipeline=requested,
            used_pipeline=used,
            auto_selected_pipeline=auto_selected,
            fell_back=fell_back,
            elapsed_ms=elapsed_ms,
            usage=get_usage_counters(),
            artifacts=artifacts,
            headings=headings,
            blocks=layout.get("blocks") or [],
            execution_profile=self.last_execution_profile,
            debug_log=debug_log,
        )

        result = {
            "artifacts": artifacts,
            "pipeline": used,
            "headings": headings,
            "preferred_pipeline": requested,
            "auto_selected_pipeline": auto_selected,
            "run_report": run_report.to_dict(),
            "outline_category_mode": self._outline_category_mode,
            "outline_category_hint": self._outline_category_hint,
            "context_chunks": self._context_chunks,
        }
        if persist and self.data_manager is not None:
            self.data_manager.save_json_batch(artifacts)
        return result

    def rebuild_with_ai(
        self,
        pdf_path,
        *,
        start_page=None,
        end_page=None,
        excluded_pages=None,
        outline_category_mode: str = "auto",
        outline_category_hint: str | None = None,
    ):
        """Force Pipeline C (AI reconstruction) without changing the active store."""
        pdf_path = Path(pdf_path)
        if not pdf_path.is_file():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        print("AI rebuild: extracting document layout...")
        layout = extract_document_layout(
            pdf_path,
            start_page=start_page,
            end_page=end_page,
            excluded_pages=excluded_pages,
        )
        headings = detect_headings(pdf_path, layout)
        print(f"AI rebuild: {len(headings)} heading candidates detected")
        self._outline_category_mode = normalize_outline_category_mode(outline_category_mode)
        self._outline_category_hint = (
            str(outline_category_hint).strip() if outline_category_hint else None
        )
        try:
            artifacts = self._run_pipeline_c(pdf_path, layout, headings)
            pipeline = PIPELINE_C
        except Exception as exc:
            print(f"Pipeline C failed ({exc}); using last-resort structure")
            artifacts = self._last_resort_artifacts(pdf_path, layout, headings)
            pipeline = PIPELINE_C
        print("AI rebuild: structure artifacts built")
        return {
            "artifacts": artifacts,
            "pipeline": pipeline,
            "headings": headings,
        }

    def _run_named_pipeline(self, name, pdf_path, layout, headings):
        if name == PIPELINE_A:
            return self._run_pipeline_a(pdf_path, layout, headings)
        if name == PIPELINE_B:
            return self._run_pipeline_b(pdf_path, layout, headings)
        return self._run_pipeline_c(pdf_path, layout, headings)

    def _build_artifacts_from_hierarchy(
        self,
        pdf_path,
        headings,
        hierarchy,
        map_pool,
        layout,
        *,
        topic_metadata=None,
        embeddings_artifact=None,
    ):
        flat = _finalize_hierarchy_rows(self, hierarchy)
        resolved_hierarchy = _post_map_hierarchy(flat, map_pool)
        sync_categories_to_resolved(flat, resolved_hierarchy)
        return build_knowledge_artifacts(
            pdf_path,
            headings,
            _public_hierarchy(flat),
            resolved_hierarchy,
            layout=layout,
            skip_enrich_llm=True,
            skip_cluster_llm=True,
            topic_metadata=topic_metadata,
            embeddings_artifact=embeddings_artifact,
        )

    def _run_pipeline_a(self, pdf_path, layout, headings):
        """Structured documents: Python tree, optional id cleanup, token mapping."""

        profile = analyze_heading_signals(layout)
        print_heading_signal_profile(profile)
        outline = select_outline_headings(
            headings,
            profile,
        )
        outline = pre_map_headings(outline, headings)
        print(f"Pipeline A outline headings: {len(outline)}")
        if not outline:
            raise ValueError(
                "Pipeline A failed: no trusted outline headings for this document."
            )
        for item in outline:
            print(
                f"[{item.get('order', '?')}] {item.get('text')} "
                f"(strength={item.get('document_strength', 0)})"
            )

        draft = draft_weak_hierarchy(outline, profile)
        if not draft:
            raise ValueError("Pipeline A failed: Python outline produced no topics.")

        metadata = None
        hierarchy = draft
        cleanup_attempted = len(outline) <= PIPELINE_A_CLEANUP_MAX
        cleanup_used = False
        if cleanup_attempted:
            try:
                hierarchy, metadata = cleanup_structured_hierarchy(
                    outline,
                    draft,
                    outline_category_mode=self._outline_category_mode,
                    outline_category_hint=self._outline_category_hint,
                )
                cleanup_used = True
            except _LLM_HIERARCHY_ERRORS as exc:
                print(f"Pipeline A cleanup skipped ({exc}); using Python draft")
                hierarchy = draft

        artifacts = self._build_artifacts_from_hierarchy(
            pdf_path,
            headings,
            hierarchy,
            outline,
            layout,
            topic_metadata=metadata or None,
        )
        artifacts = apply_pipeline_a_content_handlers(artifacts, layout)
        topic_count = len(artifacts.get("resolved_hierarchy.json") or [])
        print(
            f"Pipeline A complete | topics={topic_count} | "
            f"subsections={len(artifacts['subsections.json']['subsections'])}"
        )
        self.last_execution_profile = {
            "pipeline": PIPELINE_A,
            "strategy": "outline_python_draft_token_map",
            "outline_heading_count": len(outline),
            "llm_cleanup_attempted": cleanup_attempted,
            "llm_cleanup_used": cleanup_used,
            "python_draft_only": not cleanup_used,
            "skip_enrich_llm": True,
            "skip_cluster_llm": True,
            "content_handlers": True,
            "llm_payload_chunk_chars": 5000,
        }
        return artifacts

    def _run_pipeline_b(self, pdf_path, layout, headings):
        """Weakly structured documents: heading + paragraph snippets, one LLM."""

        profile = analyze_heading_signals(layout)
        print_heading_signal_profile(profile)
        compact = select_outline_headings(
            headings,
            profile,
            mode_offset=1,
        )
        compact = pre_map_headings(compact, headings)
        compact = attach_heading_snippets(compact, layout.get("blocks"))
        print(f"Pipeline B compact headings: {len(compact)}")
        if not compact:
            raise ValueError(
                "Pipeline B failed: no compact heading candidates for this document."
            )

        draft = draft_weak_hierarchy(compact, profile)
        metadata = None
        llm_improve_failed = False
        try:
            hierarchy, extra = improve_weak_hierarchy(
                compact,
                draft_hierarchy=draft,
                blocks=layout.get("blocks"),
                outline_category_mode=self._outline_category_mode,
                outline_category_hint=self._outline_category_hint,
            )
            if isinstance(extra, dict):
                metadata = extra.get("topic_metadata")
                chunks = extra.get("context_chunks") or []
                if chunks:
                    self._context_chunks = chunks
            else:
                metadata = extra
        except _LLM_HIERARCHY_ERRORS as exc:
            if draft:
                print(f"Pipeline B LLM improve failed ({exc}); using Python draft")
                hierarchy = draft
                llm_improve_failed = True
            else:
                raise ValueError(f"Pipeline B failed: {exc}") from exc

        artifacts = self._build_artifacts_from_hierarchy(
            pdf_path,
            headings,
            hierarchy,
            headings,
            layout,
            topic_metadata=metadata or None,
        )
        topic_count = len(artifacts.get("resolved_hierarchy.json") or [])
        print(
            f"Pipeline B complete | topics={topic_count} | "
            f"subsections={len(artifacts['subsections.json']['subsections'])}"
        )
        self.last_execution_profile = {
            "pipeline": PIPELINE_B,
            "strategy": "accumulator_extract_then_synthesize",
            "compact_heading_count": len(compact),
            "snippet_enrichment": True,
            "llm_improve_failed": llm_improve_failed,
            "embedding_post_map": False,
            "topic_metadata_from_llm": bool(metadata),
            "accumulator_file": "pipeline_accumulator.txt",
            "llm_payload_chunk_tokens": 1500,
        }
        return artifacts

    def _run_pipeline_c(self, pdf_path, layout, headings):
        """Unstructured documents: semantic index + dynamic context, no Pipeline A headings."""

        print("Pipeline C: indexing raw text (no heading templates)...")
        embeddings_artifact = None
        embeddings_built = False
        try:
            result = build_hierarchy_from_semantic_index(
                layout,
                outline_category_mode=self._outline_category_mode,
                outline_category_hint=self._outline_category_hint,
            )
            embeddings_built = bool(result.get("embeddings_built"))
            strategy = result.get("strategy") or "semantic_index_dynamic_context"
        except _LLM_HIERARCHY_ERRORS as exc:
            raise ValueError(f"Pipeline C failed: {exc}") from exc

        resolved_hierarchy = [
            item
            for item in (result.get("resolved_hierarchy") or [])
            if _topic_is_resolved(item)
        ]
        if not resolved_hierarchy:
            raise ValueError("Pipeline C failed: no anchored topics.")

        raw_hierarchy = result.get("hierarchy") or [
            {"topic": item["topic"], "subtopics": []}
            for item in resolved_hierarchy
        ]
        flat, resolved_hierarchy = finalize_outline_with_resolved(
            raw_hierarchy,
            resolved_hierarchy,
            self._outline_category_mode,
            self._outline_category_hint,
        )
        artifacts = build_knowledge_artifacts(
            pdf_path,
            headings,
            _public_hierarchy(flat),
            resolved_hierarchy,
            layout=layout,
            skip_enrich_llm=True,
            skip_cluster_llm=True,
            embeddings_artifact=embeddings_artifact,
        )
        print(
            f"Pipeline C complete | topics={len(flat)} | "
            f"subsections={len(artifacts['subsections.json']['subsections'])}"
        )
        self.last_execution_profile = {
            "pipeline": PIPELINE_C,
            "strategy": strategy,
            "compact_heading_count": 0,
            "embeddings_built": embeddings_built,
            "heading_guided_attempted": False,
            "semantic_index": True,
            "llm_payload_chunk_tokens": 4096,
        }
        return artifacts

    def _last_resort_artifacts(self, pdf_path, layout, headings):
        """Always-valid structure: one topic anchored to the first heading or block."""

        resolved = [_synthetic_document_topic(layout, headings)]
        hierarchy = [
            {
                "topic": resolved[0]["topic"],
                "subtopics": [],
            }
        ]
        return build_knowledge_artifacts(
            pdf_path,
            headings,
            hierarchy,
            resolved,
            layout=layout,
            skip_enrich_llm=True,
            skip_cluster_llm=True,
        )


def _synthetic_document_topic(layout, headings):
    if headings:
        heading = headings[0]
        title = str(heading.get("text") or "").strip() or "Document"
        return {
            "topic": title,
            "start_heading": title,
            "start_page": heading.get("page") if heading.get("page") is not None else 1,
            "start_y": heading.get("y") if heading.get("y") is not None else 0,
            "start_font": heading.get("font"),
            "start_score": heading.get("score"),
            "start_index": heading.get("index") or heading.get("order") or 0,
            "start_block_id": heading.get("block_id") or "b000000",
            "subtopics": [],
        }

    blocks = (layout or {}).get("blocks") or []
    if blocks:
        block = blocks[0]
        coordinates = block.get("coordinates") or {}
        title = str(block.get("text") or "").strip() or "Document"
        if len(title) > 80:
            title = title[:77] + "..."
        return {
            "topic": title,
            "start_heading": title,
            "start_page": block.get("page") if block.get("page") is not None else 1,
            "start_y": round(float(coordinates.get("y0") or 0), 2),
            "start_font": block.get("font"),
            "start_score": 0,
            "start_index": 0,
            "start_block_id": block.get("id") or "b000000",
            "subtopics": [],
        }

    return {
        "topic": "Document",
        "start_heading": "Document",
        "start_page": 1,
        "start_y": 0,
        "start_font": 0,
        "start_score": 0,
        "start_index": 0,
        "start_block_id": "b000000",
        "subtopics": [],
    }


if __name__ == "__main__":
    print("Starting pipeline...")

    processor = DocumentProcessor()
    processor.process("sample.pdf", persist=True)

    print("Pipeline finished.")
