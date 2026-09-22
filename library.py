"""On-disk category → document library roots (nested StructureStore folders)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from data_manager import DataManager
from knowledgeEngine import KnowledgeEngine

PROJECT_ROOT = Path(__file__).resolve().parent
LIBRARY_ROOT = PROJECT_ROOT / "data" / "library"

_knowledge_cache: dict[str, KnowledgeEngine] = {}


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_library_root() -> Path:
    LIBRARY_ROOT.mkdir(parents=True, exist_ok=True)
    return LIBRARY_ROOT


def category_dir(category_id: str) -> Path:
    return ensure_library_root() / str(category_id)


def document_dir(category_id: str, doc_id: str) -> Path:
    return category_dir(category_id) / str(doc_id)


def write_category_meta(category_id: str, name: str) -> Path:
    folder = category_dir(category_id)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "category.json"
    payload = {
        "category_id": category_id,
        "name": name,
        "created_at": utcnow(),
    }
    if path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
            payload["created_at"] = existing.get("created_at") or payload["created_at"]
        except (OSError, json.JSONDecodeError):
            pass
        payload["name"] = name
    path.write_text(json.dumps(payload, indent=4, ensure_ascii=False), encoding="utf-8")
    return path


def read_category_meta(category_id: str) -> dict | None:
    path = category_dir(category_id) / "category.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def store_key(store_path: Path) -> str:
    return str(Path(store_path).resolve())


def forget_store(store_path: Path) -> None:
    _knowledge_cache.pop(store_key(store_path), None)


def knowledge_for_store(store_path: Path) -> KnowledgeEngine:
    """Load (and cache) a KnowledgeEngine from an existing StructureStore root."""

    path = Path(store_path)
    key = store_key(path)
    cached = _knowledge_cache.get(key)
    if cached is not None:
        return cached
    knowledge = KnowledgeEngine(DataManager(path))
    if knowledge.store.has_active_structure():
        knowledge.reload_active()
    _knowledge_cache[key] = knowledge
    return knowledge


def category_thread_id(category_id: str) -> str:
    """SQLite chat_messages key for category-wide (all PDFs) threads."""

    return f"cat:{category_id}"
