"""Library folder layout and path-bound KnowledgeEngine loading."""

from pathlib import Path
import sys
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_manager import DataManager
from knowledgeEngine import KnowledgeEngine
import library
from library import (
    category_dir,
    category_thread_id,
    document_dir,
    forget_store,
    knowledge_for_store,
    write_category_meta,
)
from structure_store import StructureStore


class LibraryLayoutTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._original_root = library.LIBRARY_ROOT
        library.LIBRARY_ROOT = self.root / "library"
        library._knowledge_cache.clear()

    def tearDown(self):
        library.LIBRARY_ROOT = self._original_root
        library._knowledge_cache.clear()
        self._tmp.cleanup()

    def test_nested_category_and_document_dirs(self):
        write_category_meta("cat-1", "Big Data")
        doc_path = document_dir("cat-1", "doc-1")
        doc_path.mkdir(parents=True, exist_ok=True)
        self.assertTrue((category_dir("cat-1") / "category.json").is_file())
        self.assertEqual(doc_path, library.LIBRARY_ROOT / "cat-1" / "doc-1")
        self.assertEqual(category_thread_id("cat-1"), "cat:cat-1")

    def test_knowledge_for_store_uses_folder_not_global_data(self):
        store_path = document_dir("cat-1", "doc-1")
        store_path.mkdir(parents=True, exist_ok=True)
        store = StructureStore(store_path)
        store.ensure_directories()
        artifacts = {
            "headings.json": {"headings": []},
            "hierarchy.json": [],
            "resolved_hierarchy.json": [],
            "sections.json": {"sections": []},
            "subsections.json": {"subsections": []},
            "topics.json": {"topics": []},
            "clusters.json": [],
        }
        version = store.write_version(artifacts, pipeline="C", note="test")
        store.activate_version(version, status="ready", pipeline="C")

        engine = knowledge_for_store(store_path)
        self.assertEqual(Path(engine.dm.data_directory).resolve(), store_path.resolve())
        self.assertIs(knowledge_for_store(store_path), engine)
        forget_store(store_path)
        self.assertIsNot(knowledge_for_store(store_path), engine)

    def test_structure_manager_uses_knowledge_store(self):
        from structure_manager import StructureManager

        store_path = self.root / "custom-store"
        knowledge = KnowledgeEngine(DataManager(store_path))
        manager = StructureManager(knowledge)
        self.assertEqual(manager.store.root.resolve(), Path(store_path).resolve())


if __name__ == "__main__":
    unittest.main()
