"""SQLite helpers for the local chat API."""

from pathlib import Path
import sys
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend import database


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        database.DB_PATH = Path(self._tmp.name) / "app_data.db"
        database.UPLOADS_DIR = Path(self._tmp.name) / "uploads"
        database.init_db()

    def tearDown(self):
        self._tmp.cleanup()

    def test_document_and_messages(self):
        database.insert_document("doc-1", "notes.pdf")
        self.assertEqual(database.get_document("doc-1")["filename"], "notes.pdf")
        database.insert_message("doc-1", "user", "hello", sources="")
        database.insert_message("doc-1", "assistant", "hi", sources='["T"]')
        rows = database.list_messages("doc-1")
        self.assertEqual([row["role"] for row in rows], ["user", "assistant"])
        self.assertEqual(database.delete_messages("doc-1"), 2)
        self.assertEqual(database.list_messages("doc-1"), [])

    def test_categories_and_document_store_path(self):
        database.insert_category("cat-1", "Stats")
        self.assertEqual(database.get_category("cat-1")["name"], "Stats")
        database.insert_document(
            "doc-2",
            "a.pdf",
            category_id="cat-1",
            store_path="/tmp/library/cat-1/doc-2",
        )
        row = database.get_document("doc-2")
        self.assertEqual(row["category_id"], "cat-1")
        self.assertEqual(row["store_path"], "/tmp/library/cat-1/doc-2")
        listed = database.list_documents("cat-1")
        self.assertEqual(len(listed), 1)
        self.assertEqual(database.get_category_by_name("stats")["category_id"], "cat-1")


if __name__ == "__main__":
    unittest.main()
