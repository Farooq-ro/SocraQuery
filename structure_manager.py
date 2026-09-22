"""Active-structure management and Pipeline A validation decisions.

This layer never generates hierarchies.  Preprocessing builds structures.
This module decides whether a built structure becomes / remains active, and
when an AI rebuild should replace it.
"""

from __future__ import annotations

import traceback
from threading import Lock, Thread

from document_outline_categories import normalize_outline_category_mode
from pipeline import DocumentProcessor
from structure_store import (
    STATUS_PENDING_VALIDATION,
    STATUS_READY,
    STATUS_REBUILDING,
)


class StructureManager:
    """Own the lifecycle of active document structures."""

    def __init__(self, knowledge_engine, store=None, processor=None):
        self.knowledge = knowledge_engine
        self.store = store or knowledge_engine.store
        self.processor = processor or DocumentProcessor()
        self._lock = Lock()
        self._rebuild_error = None
        self._rebuild_thread = None
        self._rebuild_stage = None
        self._status_before_rebuild = STATUS_READY

    # -------------------------------------------------
    # Ingest preprocessing results
    # -------------------------------------------------

    def ingest(self, result, source_pdf_path):
        """Register a newly built structure and activate it according to pipeline.

        Pipeline A → active + pending_validation (user must confirm or rebuild)
        Pipeline B/C → active + ready (validation bypassed)
        """

        artifacts = result["artifacts"]
        pipeline = result["pipeline"]

        self.store.remember_source_pdf(source_pdf_path)
        version = self.store.write_version(
            artifacts,
            pipeline=pipeline,
            note="initial_preprocess",
        )

        status = STATUS_PENDING_VALIDATION if pipeline == "A" else STATUS_READY
        self.store.activate_version(version, status=status, pipeline=pipeline)
        mode = normalize_outline_category_mode(result.get("outline_category_mode"))
        hint = result.get("outline_category_hint")
        self.store.set_outline_category_prefs(mode, hint)
        self.knowledge.reload_active()
        return {
            "version": version,
            "pipeline": pipeline,
            "status": status,
        }

    # -------------------------------------------------
    # Validation decisions (Pipeline A only)
    # -------------------------------------------------

    def accept_active_structure(self):
        """User chose to continue with the current Pipeline A structure."""

        meta = self.store.load_meta()
        if meta.get("status") != STATUS_PENDING_VALIDATION:
            return meta
        return self.store.set_status(STATUS_READY)

    def validation_required(self):
        meta = self.store.load_meta()
        return (
            meta.get("status") == STATUS_PENDING_VALIDATION
            and meta.get("pipeline") == "A"
        )

    # -------------------------------------------------
    # AI rebuild
    # -------------------------------------------------

    def is_rebuilding(self):
        return self.store.load_meta().get("status") == STATUS_REBUILDING

    def get_rebuild_error(self):
        return self._rebuild_error

    def get_rebuild_stage(self):
        return self._rebuild_stage or ""

    def request_ai_rebuild(self, *, background=True):
        """Start AI reconstruction into a new version without disturbing active data.

        The active structure remains usable until a successful rebuild switches it.
        Failed rebuilds leave the previous active structure unchanged.
        """

        with self._lock:
            meta = self.store.load_meta()
            if meta.get("status") == STATUS_REBUILDING:
                return meta
            if meta.get("active_version") is None:
                raise ValueError("No active structure is available to rebuild.")

            self._status_before_rebuild = meta.get("status") or STATUS_READY
            if self._status_before_rebuild == STATUS_REBUILDING:
                self._status_before_rebuild = STATUS_READY

            self._rebuild_error = None
            self._rebuild_stage = "Starting AI rebuild"
            self.store.set_status(STATUS_REBUILDING)
            self.knowledge.set_structure_status(STATUS_REBUILDING)

            if background:
                self._rebuild_thread = Thread(
                    target=self._rebuild_worker,
                    daemon=True,
                )
                self._rebuild_thread.start()
                return self.store.load_meta()

            self._rebuild_worker()
            return self.store.load_meta()

    def _rebuild_worker(self):
        try:
            self._rebuild_stage = "Loading source PDF"
            source_pdf = self.store.get_source_pdf()
            self._rebuild_stage = "Reconstructing hierarchy (Pipeline C)"
            result = self.processor.rebuild_with_ai(source_pdf)
            self._rebuild_stage = "Saving new structure version"
            version = self.store.write_version(
                result["artifacts"],
                pipeline="C",
                note="ai_rebuild",
            )
            with self._lock:
                self.store.activate_version(
                    version,
                    status=STATUS_READY,
                    pipeline="C",
                )
                self.knowledge.reload_active()
                self._rebuild_error = None
                self._rebuild_stage = None
        except Exception as exc:
            self._rebuild_error = str(exc)
            self._rebuild_stage = None
            traceback.print_exc()
            with self._lock:
                self.store.set_status(self._status_before_rebuild)
                self.knowledge.set_structure_status(self._status_before_rebuild)

    def poll_rebuild(self):
        """If rebuilding finished, ensure KnowledgeEngine mirrors the active store."""

        thread = self._rebuild_thread
        if thread is not None and not thread.is_alive():
            thread.join(timeout=0.001)

        meta = self.store.load_meta()
        knowledge_status = self.knowledge.get_structure_status()
        if meta.get("status") != STATUS_REBUILDING and knowledge_status == STATUS_REBUILDING:
            self.knowledge.reload_active()
        elif meta.get("status") == STATUS_READY and knowledge_status != STATUS_READY:
            if meta.get("active_version") is not None:
                self.knowledge.reload_active()
        return meta

    # -------------------------------------------------
    # Queries for UI
    # -------------------------------------------------

    def get_meta(self):
        return self.store.load_meta()

    def get_active_hierarchy(self):
        return self.knowledge.get_hierarchy_overview()
