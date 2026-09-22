"""Library catalog and upload FastAPI endpoints."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient

from backend import database
import library
from backend.main import app


def _fake_process_payload(doc_id="doc-1", category_id="cat-1"):
    return {
        "doc_id": doc_id,
        "filename": "sample.pdf",
        "category_id": category_id,
        "store_path": str(library.document_dir(category_id, doc_id)),
        "pipeline": "A",
        "requested_pipeline": "A",
        "used_pipeline": "A",
        "fell_back": False,
        "run_report": {
            "requested_pipeline": "A",
            "used_pipeline": "A",
            "fell_back": False,
            "elapsed_ms": 10,
            "topic_count": 1,
        },
        "structure": {
            "status": "pending_validation",
            "pipeline": "A",
            "active_version": 1,
            "validation_required": True,
            "hierarchy": [{"topic": "Intro", "subtopics": []}],
            "rebuild_stage": "",
            "rebuild_error": None,
            "is_rebuilding": False,
        },
    }


class LibraryApiTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        database.DB_PATH = Path(self._tmp.name) / "app_data.db"
        database.UPLOADS_DIR = Path(self._tmp.name) / "uploads"
        database.STAGING_DIR = database.UPLOADS_DIR / "staging"
        library.LIBRARY_ROOT = Path(self._tmp.name) / "library"
        library._knowledge_cache.clear()
        database.init_db()
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()
        library._knowledge_cache.clear()
        self._tmp.cleanup()

    def test_deprecated_upload_returns_400(self):
        response = self.client.post("/api/upload")
        self.assertEqual(response.status_code, 400)

    def test_stage_upload_requires_pdf(self):
        response = self.client.post(
            "/api/upload/stage",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        self.assertEqual(response.status_code, 400)

    def test_stage_and_process_upload(self):
        created = self.client.post("/api/categories", json={"name": "Physics"}).json()
        staged = self.client.post(
            "/api/upload/stage",
            data={"category_id": created["category_id"]},
            files={"file": ("sample.pdf", b"%PDF-1.4 sample", "application/pdf")},
        )
        self.assertEqual(staged.status_code, 200, staged.text)
        upload_id = staged.json()["upload_id"]

        with patch("backend.main._process_pdf_at_path", return_value=_fake_process_payload(category_id=created["category_id"])):
            processed = self.client.post(
                f"/api/upload/{upload_id}/process",
                json={"pipeline": "A"},
            )
        self.assertEqual(processed.status_code, 200, processed.text)
        body = processed.json()
        self.assertEqual(body["pipeline"], "A")
        self.assertIn("run_report", body)
        self.assertTrue(body["structure"]["validation_required"])

    def test_process_unknown_staged_upload(self):
        response = self.client.post(
            "/api/upload/missing/process",
            json={"pipeline": "B"},
        )
        self.assertEqual(response.status_code, 404)

    def test_process_invalid_pipeline(self):
        staged = self.client.post(
            "/api/upload/stage",
            files={"file": ("sample.pdf", b"%PDF-1.4 sample", "application/pdf")},
        ).json()
        response = self.client.post(
            f"/api/upload/{staged['upload_id']}/process",
            json={"pipeline": "Z"},
        )
        self.assertEqual(response.status_code, 422)

    def test_structure_get_unknown_document(self):
        response = self.client.get("/api/documents/missing/structure")
        self.assertEqual(response.status_code, 404)

    def test_structure_accept_requires_validation(self):
        category = self.client.post("/api/categories", json={"name": "Bio"}).json()
        database.insert_document(
            "doc-1",
            "notes.pdf",
            category_id=category["category_id"],
            store_path=str(library.document_dir(category["category_id"], "doc-1")),
        )
        knowledge = MagicMock()
        knowledge.get_structure_info.return_value = {"status": "ready", "pipeline": "B"}
        manager = MagicMock()
        manager.validation_required.return_value = False
        manager.poll_rebuild.return_value = {"status": "ready", "pipeline": "B"}
        manager.get_active_hierarchy.return_value = []
        manager.get_rebuild_stage.return_value = ""
        manager.get_rebuild_error.return_value = None
        manager.is_rebuilding.return_value = False

        with patch("backend.main._manager_for_document", return_value=(knowledge, manager)):
            response = self.client.post("/api/documents/doc-1/structure/accept")
        self.assertEqual(response.status_code, 400)

    def test_reprocess_unknown_document(self):
        response = self.client.post(
            "/api/documents/missing/reprocess",
            json={"pipeline": "C"},
        )
        self.assertEqual(response.status_code, 404)

    def test_create_and_list_categories(self):
        created = self.client.post("/api/categories", json={"name": "Networks"})
        self.assertEqual(created.status_code, 200, created.text)
        body = created.json()
        self.assertEqual(body["name"], "Networks")
        self.assertTrue((library.category_dir(body["category_id"]) / "category.json").is_file())

        listed = self.client.get("/api/categories")
        self.assertEqual(listed.status_code, 200)
        names = [item["name"] for item in listed.json()["categories"]]
        self.assertIn("Networks", names)

        detail = self.client.get(f"/api/categories/{body['category_id']}")
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(detail.json()["documents"], [])

    def test_category_chat_requires_documents(self):
        created = self.client.post("/api/categories", json={"name": "Empty"}).json()
        response = self.client.post(
            "/api/chat/stream",
            json={
                "prompt": "Hello",
                "scope": "category",
                "category_id": created["category_id"],
            },
        )
        self.assertEqual(response.status_code, 400)

    def test_study_unknown_document(self):
        response = self.client.get("/api/study/missing-doc")
        self.assertEqual(response.status_code, 404)

    def test_quiz_unknown_document(self):
        response = self.client.post(
            "/api/quiz/missing-doc/generate",
            json={"topic": "Intro", "questions": 5, "difficulty": "Easy"},
        )
        self.assertEqual(response.status_code, 404)

    def test_quiz_grade_unknown_id(self):
        response = self.client.post(
            "/api/quiz/grade",
            json={"quiz_id": "nope", "answers": [0]},
        )
        self.assertEqual(response.status_code, 404)

    def test_statistics_unknown_document(self):
        response = self.client.get("/api/statistics/missing-doc")
        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
