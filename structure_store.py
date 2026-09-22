"""Versioned storage for document knowledge structures.

Preprocessing builds artifact sets.  This store versions them and exposes
exactly one active set for KnowledgeEngine to load.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


ARTIFACT_FILES = (
    "headings.json",
    "hierarchy.json",
    "resolved_hierarchy.json",
    "sections.json",
    "subsections.json",
    "topics.json",
    "clusters.json",
)

OPTIONAL_ARTIFACT_FILES = (
    "embeddings.json",
)

ALL_ARTIFACT_FILES = ARTIFACT_FILES + OPTIONAL_ARTIFACT_FILES

STATUS_EMPTY = "empty"
STATUS_PENDING_VALIDATION = "pending_validation"
STATUS_READY = "ready"
STATUS_REBUILDING = "rebuilding"


def fingerprint_pdf(pdf_path) -> str:
    """Stable content hash for detecting an already-processed source PDF."""

    path = Path(pdf_path)
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class StructureStore:
    """Persist structure versions under ``data/versions`` and mirror the active set."""

    def __init__(self, data_directory="data"):
        self.root = Path(data_directory)
        self.versions_dir = self.root / "versions"
        self.meta_path = self.root / "structure_meta.json"
        self.source_dir = self.root / "source"
        self.source_pdf_path = self.source_dir / "document.pdf"

    def ensure_directories(self):
        self.root.mkdir(exist_ok=True)
        self.versions_dir.mkdir(exist_ok=True)
        self.source_dir.mkdir(exist_ok=True)

    def load_meta(self):
        if not self.meta_path.exists():
            return {
                "active_version": None,
                "status": STATUS_EMPTY,
                "pipeline": None,
                "source_pdf": None,
                "versions": [],
            }
        with open(self.meta_path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    def save_meta(self, meta):
        self.ensure_directories()
        with open(self.meta_path, "w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=4, ensure_ascii=False)

    def next_version_id(self):
        meta = self.load_meta()
        versions = meta.get("versions") or []
        if not versions:
            return 1
        return max(int(item["version"]) for item in versions) + 1

    def version_path(self, version):
        return self.versions_dir / f"v{int(version)}"

    def write_version(self, artifacts, *, pipeline, note=""):
        """Write a new immutable version directory and register it in metadata."""

        self.ensure_directories()
        version = self.next_version_id()
        target = self.version_path(version)
        target.mkdir(parents=True, exist_ok=True)

        for filename in ARTIFACT_FILES:
            if filename not in artifacts:
                raise ValueError(f"Missing artifact for version write: {filename}")
            path = target / filename
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(artifacts[filename], handle, indent=4, ensure_ascii=False)

        for filename in OPTIONAL_ARTIFACT_FILES:
            if filename not in artifacts:
                continue
            path = target / filename
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(artifacts[filename], handle, indent=4, ensure_ascii=False)

        meta = self.load_meta()
        record = {
            "version": version,
            "pipeline": pipeline,
            "note": note,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        meta.setdefault("versions", []).append(record)
        self.save_meta(meta)
        return version

    def activate_version(self, version, *, status=None, pipeline=None):
        """Copy a version into the active flat ``data/*.json`` files."""

        source = self.version_path(version)
        if not source.is_dir():
            raise FileNotFoundError(f"Structure version v{version} does not exist.")

        self.ensure_directories()
        for filename in ARTIFACT_FILES:
            src = source / filename
            if not src.exists():
                raise FileNotFoundError(f"{filename} missing from version v{version}.")
            dst = self.root / filename
            shutil.copy2(src, dst)

        for filename in OPTIONAL_ARTIFACT_FILES:
            src = source / filename
            dst = self.root / filename
            if src.exists():
                shutil.copy2(src, dst)
            elif dst.exists():
                dst.unlink(missing_ok=True)

        meta = self.load_meta()
        meta["active_version"] = int(version)
        if status is not None:
            meta["status"] = status
        if pipeline is not None:
            meta["pipeline"] = pipeline
        else:
            for item in meta.get("versions", []):
                if int(item["version"]) == int(version):
                    meta["pipeline"] = item.get("pipeline")
                    break
        self.save_meta(meta)
        return meta

    def set_status(self, status):
        meta = self.load_meta()
        meta["status"] = status
        self.save_meta(meta)
        return meta

    def set_outline_category_prefs(self, mode, hint=None):
        meta = self.load_meta()
        meta["outline_category_mode"] = mode
        if hint:
            meta["outline_category_hint"] = hint
        else:
            meta.pop("outline_category_hint", None)
        self.save_meta(meta)
        return meta

    def remember_source_pdf(self, pdf_path):
        """Keep a durable copy of the source document for later rebuilds."""

        self.ensure_directories()
        pdf_path = Path(pdf_path)
        if not pdf_path.is_file():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        shutil.copy2(pdf_path, self.source_pdf_path)
        meta = self.load_meta()
        meta["source_pdf"] = str(self.source_pdf_path)
        meta["source_fingerprint"] = fingerprint_pdf(pdf_path)
        self.save_meta(meta)
        return self.source_pdf_path

    def get_source_pdf(self):
        meta = self.load_meta()
        path = Path(meta["source_pdf"]) if meta.get("source_pdf") else self.source_pdf_path
        if not path.is_file():
            raise FileNotFoundError("No source PDF is stored for rebuilding.")
        return path

    def has_active_structure(self):
        meta = self.load_meta()
        if meta.get("active_version") is None:
            return False
        return all((self.root / filename).exists() for filename in ARTIFACT_FILES)

    def matches_stored_source(self, pdf_path):
        meta = self.load_meta()
        stored = meta.get("source_fingerprint")
        if not stored:
            return False
        try:
            return fingerprint_pdf(pdf_path) == stored
        except OSError:
            return False
