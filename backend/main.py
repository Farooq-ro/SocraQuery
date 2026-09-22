"""FastAPI app for PDF ingest and SSE chat streaming."""

from __future__ import annotations

import json
import shutil
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.database import (  # noqa: E402
    STAGING_DIR,
    UPLOADS_DIR,
    delete_messages,
    delete_staged_upload,
    get_category,
    get_category_by_name,
    get_category_context_state,
    get_document,
    get_staged_upload,
    init_db,
    insert_category,
    insert_document,
    insert_message,
    insert_staged_upload,
    list_categories,
    list_documents,
    list_messages,
    replace_document_chunks,
    set_category_context_state,
)
from category_knowledge import CategoryKnowledge  # noqa: E402
from chatEngine import ChatEngine  # noqa: E402
from data_manager import DataManager  # noqa: E402
from knowledgeEngine import KnowledgeEngine  # noqa: E402
from library import (  # noqa: E402
    category_thread_id,
    document_dir,
    forget_store,
    knowledge_for_store,
    write_category_meta,
)
from pipeline import DocumentProcessor  # noqa: E402
from pipeline_selector import PIPELINE_A, PIPELINE_B, PIPELINE_C  # noqa: E402
from structure_manager import StructureManager  # noqa: E402
from quiz_engine import QuizEngine  # noqa: E402
from studyengine import StudyEngine, format_page_range  # noqa: E402

API_MODE_CAPS = {
    "Concise": ("concise", 300),
    "Standard": ("standard", 600),
    "Unrestrained": ("unconstrained", 4096),
}
DEFAULT_CATEGORY_NAME = "Default"
VALID_PIPELINES = {PIPELINE_A, PIPELINE_B, PIPELINE_C}


OutlineCategoryMode = Literal["auto", "none", "single", "multiple"]


class UploadProcessRequest(BaseModel):
    pipeline: Literal["A", "B", "C"]
    category_id: str | None = None
    start_page: int | None = None
    end_page: int | None = None
    excluded_pages: list[int] | None = None
    outline_category_mode: OutlineCategoryMode = "auto"
    outline_category_hint: str | None = None


class ReprocessRequest(BaseModel):
    pipeline: Literal["A", "B", "C"]
    start_page: int | None = None
    end_page: int | None = None
    excluded_pages: list[int] | None = None
    outline_category_mode: OutlineCategoryMode = "auto"
    outline_category_hint: str | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(title="SocraQuery Local API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://[::1]:5173",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CategoryCreateRequest(BaseModel):
    name: str


class ChatStreamRequest(BaseModel):
    prompt: str
    mode: Literal["Concise", "Standard", "Unrestrained"] = "Standard"
    doc_id: str | None = None
    category_id: str | None = None
    scope: Literal["document", "category"] = "document"


class QuizGenerateRequest(BaseModel):
    topic: str
    questions: Literal[5, 10, 15, 20] = 5
    difficulty: Literal["Easy", "Medium", "Hard"] = "Medium"


class QuizGradeRequest(BaseModel):
    quiz_id: str
    answers: list[int]


_quiz_store: dict[str, dict] = {}
_last_quiz_results: dict[str, dict] = {}


def _history_for_engine(thread_id: str) -> list[dict[str, str]]:
    return [
        {"role": row["role"], "content": row["content"]}
        for row in list_messages(thread_id)
        if row.get("role") in {"user", "assistant"}
    ]


def _get_or_create_default_category() -> dict:
    existing = get_category_by_name(DEFAULT_CATEGORY_NAME)
    if existing:
        write_category_meta(existing["category_id"], existing["name"])
        return existing
    category_id = str(uuid.uuid4())
    write_category_meta(category_id, DEFAULT_CATEGORY_NAME)
    return insert_category(category_id, DEFAULT_CATEGORY_NAME)


def _resolve_category_id(category_id: str | None) -> str:
    if category_id:
        category = get_category(category_id)
        if category is None:
            raise HTTPException(status_code=404, detail="Unknown category.")
        return category_id
    category = _get_or_create_default_category()
    return category["category_id"]


def _staged_pdf_path(upload_id: str) -> Path:
    return STAGING_DIR / f"{upload_id}.pdf"


def _manager_for_document(doc_id: str) -> tuple[KnowledgeEngine, StructureManager]:
    knowledge = _knowledge_for_document(doc_id)
    return knowledge, StructureManager(knowledge)


def _structure_payload(knowledge: KnowledgeEngine, manager: StructureManager) -> dict:
    info = knowledge.get_structure_info()
    meta = manager.poll_rebuild()
    return {
        "status": meta.get("status") or info.get("status"),
        "pipeline": meta.get("pipeline") or info.get("pipeline"),
        "active_version": meta.get("active_version") or info.get("active_version"),
        "source_document": info.get("source_document"),
        "validation_required": manager.validation_required(),
        "hierarchy": manager.get_active_hierarchy(),
        "rebuild_stage": manager.get_rebuild_stage(),
        "rebuild_error": manager.get_rebuild_error(),
        "is_rebuilding": manager.is_rebuilding(),
        "outline_category_mode": info.get("outline_category_mode"),
        "outline_category_hint": info.get("outline_category_hint"),
    }


def _normalize_pipeline(pipeline: str) -> str:
    code = str(pipeline or "").strip().upper()
    if code not in VALID_PIPELINES:
        raise HTTPException(status_code=400, detail="pipeline must be A, B, or C.")
    return code


def _ingest_context_chunks(result: dict, *, doc_id: str, category_id: str, filename: str) -> None:
    """Embed GlobalContextChunker output into the SQLite vector store."""

    from llm import DEFAULT_EMBEDDING_MODEL, embed

    raw_chunks = list(result.get("context_chunks") or [])
    payloads = []
    for chunk in raw_chunks:
        if hasattr(chunk, "to_dict"):
            payload = chunk.to_dict()
        elif isinstance(chunk, dict):
            payload = dict(chunk)
        else:
            continue
        payload["category_id"] = category_id
        payload.setdefault("metadata", {})
        if isinstance(payload["metadata"], dict):
            payload["metadata"].setdefault("doc_id", doc_id)
            payload["metadata"].setdefault("doc_name", filename)
            payload["metadata"].setdefault("category_id", category_id)
        payloads.append(payload)

    texts = [
        str(item.get("enriched_text") or item.get("raw_text") or "").strip()
        for item in payloads
    ]
    vectors: list[list[float] | None] = [None] * len(payloads)
    batch_size = 16
    pending_indexes = [index for index, text in enumerate(texts) if text]
    for start in range(0, len(pending_indexes), batch_size):
        batch_indexes = pending_indexes[start : start + batch_size]
        batch_texts = [texts[index] for index in batch_indexes]
        try:
            embedded = embed(batch_texts, model=DEFAULT_EMBEDDING_MODEL)
        except Exception:
            embedded = []
        for offset, index in enumerate(batch_indexes):
            if offset < len(embedded):
                vectors[index] = embedded[offset]

    stored = []
    for payload, vector in zip(payloads, vectors):
        row = dict(payload)
        row["embedding"] = json.dumps(vector) if vector is not None else None
        stored.append(row)
    replace_document_chunks(doc_id, stored, category_id=category_id)
    if payloads:
        set_category_context_state(category_id, payloads[-1].get("context_state") or "")


def _process_pdf_at_path(
    pdf_path: Path,
    *,
    filename: str,
    category_id: str,
    pipeline: str,
    start_page: int | None = None,
    end_page: int | None = None,
    excluded_pages: list[int] | None = None,
    outline_category_mode: str = "auto",
    outline_category_hint: str | None = None,
) -> dict:
    doc_id = str(uuid.uuid4())
    dest = UPLOADS_DIR / f"{doc_id}.pdf"
    store_path = document_dir(category_id, doc_id)
    try:
        shutil.copy2(pdf_path, dest)
        store_path.mkdir(parents=True, exist_ok=True)
        processor = DocumentProcessor()
        category_row = get_category(category_id)
        result = processor.process(
            dest,
            persist=False,
            forced_pipeline=pipeline,
            allow_fallback=True,
            start_page=start_page,
            end_page=end_page,
            excluded_pages=excluded_pages,
            outline_category_mode=outline_category_mode,
            outline_category_hint=outline_category_hint,
            category_id=category_id,
            category_name=(category_row or {}).get("name"),
            doc_id=doc_id,
            doc_name=filename,
            seed_context_state=get_category_context_state(category_id),
        )
        knowledge = KnowledgeEngine(DataManager(store_path))
        manager = StructureManager(knowledge)
        ingest_info = manager.ingest(result, dest)
        _ingest_context_chunks(result, doc_id=doc_id, category_id=category_id, filename=filename)
        forget_store(store_path)
        knowledge = knowledge_for_store(store_path)
        manager = StructureManager(knowledge)
        insert_document(
            doc_id,
            filename,
            category_id=category_id,
            store_path=str(store_path.resolve()),
        )
    except Exception as exc:
        dest.unlink(missing_ok=True)
        if store_path.exists():
            shutil.rmtree(store_path, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"PDF processing failed: {exc}") from exc

    run_report = result.get("run_report") or {}
    used_pipeline = result.get("pipeline") or ingest_info.get("pipeline")
    requested = pipeline
    return {
        "doc_id": doc_id,
        "filename": filename,
        "category_id": category_id,
        "store_path": str(store_path),
        "pipeline": used_pipeline,
        "requested_pipeline": requested,
        "used_pipeline": run_report.get("used_pipeline") or used_pipeline,
        "fell_back": bool(run_report.get("fell_back")),
        "run_report": run_report,
        "structure": _structure_payload(knowledge, manager),
    }


def _knowledge_for_document(doc_id: str) -> KnowledgeEngine:
    row = get_document(doc_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Unknown document.")
    store = row.get("store_path")
    if not store:
        raise HTTPException(
            status_code=409,
            detail="Document has no library store path. Re-upload into a category.",
        )
    path = Path(store)
    if not path.is_dir():
        raise HTTPException(status_code=404, detail="Stored knowledge folder is missing.")
    return knowledge_for_store(path)


def _chat_for_document(doc_id: str) -> ChatEngine:
    return ChatEngine(_knowledge_for_document(doc_id))


def _chat_for_category(category_id: str) -> ChatEngine:
    if get_category(category_id) is None:
        raise HTTPException(status_code=404, detail="Unknown category.")
    members = []
    for row in list_documents(category_id):
        store = row.get("store_path")
        if not store:
            continue
        path = Path(store)
        if not path.is_dir():
            continue
        members.append(
            (row["doc_id"], row["filename"], knowledge_for_store(path))
        )
    if not members:
        raise HTTPException(
            status_code=400,
            detail="Category has no processed documents to chat over.",
        )
    return ChatEngine(CategoryKnowledge(members))


def _sse_chat(chat: ChatEngine, prompt: str, thread_id: str, mode: str):
    engine_mode, num_predict = API_MODE_CAPS[mode]
    history = _history_for_engine(thread_id)

    def events():
        assembled: list[str] = []
        try:
            for piece in chat.chat_stream(
                prompt,
                history=history,
                mode=engine_mode,
                num_predict=num_predict,
            ):
                text = str(piece or "")
                if not text:
                    continue
                assembled.append(text)
                yield f"data: {json.dumps({'token': text})}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"
        answer = "".join(assembled)
        sources = json.dumps(getattr(chat, "last_retrieval", []) or [])
        insert_message(thread_id, "user", prompt, sources="")
        insert_message(thread_id, "assistant", answer, sources=sources)
        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/categories")
def create_category(body: CategoryCreateRequest):
    name = str(body.name or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="name is required.")
    existing = get_category_by_name(name)
    if existing:
        raise HTTPException(status_code=409, detail="A category with that name already exists.")
    category_id = str(uuid.uuid4())
    write_category_meta(category_id, name)
    return insert_category(category_id, name)


@app.get("/api/categories")
def get_categories():
    items = []
    for category in list_categories():
        docs = list_documents(category["category_id"])
        items.append({**category, "documents": docs})
    return {"categories": items}


@app.get("/api/categories/{category_id}")
def get_category_detail(category_id: str):
    category = get_category(category_id)
    if category is None:
        raise HTTPException(status_code=404, detail="Unknown category.")
    return {**category, "documents": list_documents(category_id)}


@app.post("/api/upload")
def upload_pdf_deprecated():
    raise HTTPException(
        status_code=400,
        detail="Use POST /api/upload/stage then POST /api/upload/{upload_id}/process with pipeline A, B, or C.",
    )


@app.post("/api/upload/stage")
def stage_upload(
    file: UploadFile = File(...),
    category_id: str | None = Form(None),
):
    filename = Path(file.filename or "document.pdf").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    resolved_category_id = _resolve_category_id(category_id)
    upload_id = str(uuid.uuid4())
    dest = _staged_pdf_path(upload_id)
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    try:
        dest.write_bytes(file.file.read())
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not save upload: {exc}") from exc

    if not dest.is_file() or dest.stat().st_size == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded PDF is empty.")

    insert_staged_upload(upload_id, filename, resolved_category_id)
    return {
        "upload_id": upload_id,
        "filename": filename,
        "category_id": resolved_category_id,
    }


@app.post("/api/upload/{upload_id}/process")
def process_staged_upload(upload_id: str, body: UploadProcessRequest):
    staged = get_staged_upload(upload_id)
    if staged is None:
        raise HTTPException(status_code=404, detail="Unknown or expired staged upload.")

    pdf_path = _staged_pdf_path(upload_id)
    if not pdf_path.is_file():
        delete_staged_upload(upload_id)
        raise HTTPException(status_code=404, detail="Staged PDF file is missing.")

    pipeline = _normalize_pipeline(body.pipeline)
    category_id = staged["category_id"]
    if body.category_id:
        category_id = _resolve_category_id(body.category_id)

    try:
        payload = _process_pdf_at_path(
            pdf_path,
            filename=staged["filename"],
            category_id=category_id,
            pipeline=pipeline,
            start_page=body.start_page,
            end_page=body.end_page,
            excluded_pages=body.excluded_pages,
            outline_category_mode=body.outline_category_mode,
            outline_category_hint=body.outline_category_hint,
        )
    finally:
        pdf_path.unlink(missing_ok=True)
        delete_staged_upload(upload_id)

    return payload


@app.get("/api/documents/{doc_id}/structure")
def get_document_structure(doc_id: str):
    if get_document(doc_id) is None:
        raise HTTPException(status_code=404, detail="Unknown document.")
    knowledge, manager = _manager_for_document(doc_id)
    return _structure_payload(knowledge, manager)


@app.post("/api/documents/{doc_id}/structure/accept")
def accept_document_structure(doc_id: str):
    if get_document(doc_id) is None:
        raise HTTPException(status_code=404, detail="Unknown document.")
    knowledge, manager = _manager_for_document(doc_id)
    if not manager.validation_required():
        raise HTTPException(status_code=400, detail="No structure is awaiting validation.")
    manager.accept_active_structure()
    return _structure_payload(knowledge, manager)


@app.post("/api/documents/{doc_id}/structure/rebuild")
def rebuild_document_structure(doc_id: str):
    if get_document(doc_id) is None:
        raise HTTPException(status_code=404, detail="Unknown document.")
    knowledge, manager = _manager_for_document(doc_id)
    if manager.is_rebuilding():
        return _structure_payload(knowledge, manager)
    try:
        manager.request_ai_rebuild(background=True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _structure_payload(knowledge, manager)


@app.get("/api/documents/{doc_id}/structure/rebuild")
def poll_document_structure_rebuild(doc_id: str):
    if get_document(doc_id) is None:
        raise HTTPException(status_code=404, detail="Unknown document.")
    knowledge, manager = _manager_for_document(doc_id)
    return _structure_payload(knowledge, manager)


@app.post("/api/documents/{doc_id}/reprocess")
def reprocess_document(doc_id: str, body: ReprocessRequest):
    row = get_document(doc_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Unknown document.")
    pdf_path = UPLOADS_DIR / f"{doc_id}.pdf"
    if not pdf_path.is_file():
        raise HTTPException(status_code=404, detail="Stored PDF is missing for this document.")

    pipeline = _normalize_pipeline(body.pipeline)
    category_id = row.get("category_id")
    if not category_id:
        raise HTTPException(status_code=409, detail="Document has no category.")

    store_path = Path(row["store_path"]) if row.get("store_path") else document_dir(category_id, doc_id)
    if store_path.exists():
        shutil.rmtree(store_path, ignore_errors=True)
    store_path.mkdir(parents=True, exist_ok=True)

    try:
        processor = DocumentProcessor()
        category_row = get_category(category_id)
        result = processor.process(
            pdf_path,
            persist=False,
            forced_pipeline=pipeline,
            allow_fallback=True,
            start_page=body.start_page,
            end_page=body.end_page,
            excluded_pages=body.excluded_pages,
            outline_category_mode=body.outline_category_mode,
            outline_category_hint=body.outline_category_hint,
            category_id=category_id,
            category_name=(category_row or {}).get("name"),
            doc_id=doc_id,
            doc_name=row.get("filename"),
            seed_context_state=get_category_context_state(category_id),
        )
        knowledge = KnowledgeEngine(DataManager(store_path))
        manager = StructureManager(knowledge)
        manager.ingest(result, pdf_path)
        _ingest_context_chunks(
            result,
            doc_id=doc_id,
            category_id=category_id,
            filename=row.get("filename") or "",
        )
        forget_store(store_path)
        knowledge = knowledge_for_store(store_path)
        manager = StructureManager(knowledge)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PDF reprocessing failed: {exc}") from exc

    run_report = result.get("run_report") or {}
    used_pipeline = result.get("pipeline")
    return {
        "doc_id": doc_id,
        "filename": row.get("filename"),
        "category_id": category_id,
        "pipeline": used_pipeline,
        "requested_pipeline": pipeline,
        "used_pipeline": run_report.get("used_pipeline") or used_pipeline,
        "fell_back": bool(run_report.get("fell_back")),
        "run_report": run_report,
        "structure": _structure_payload(knowledge, manager),
    }


def _nested_subtopics(study: StudyEngine, knowledge: KnowledgeEngine, topic: str) -> list[dict]:
    nested = study.get_nested_subtopics(topic)
    if nested:
        items = nested
        title_key = "title"
    else:
        items = knowledge.get_subsection_content(topic) or []
        title_key = "subtopic"
    result = []
    for item in items:
        if not isinstance(item, dict):
            continue
        start_page = item.get("start_page")
        end_page = item.get("end_page")
        result.append(
            {
                "title": item.get(title_key) or item.get("title") or "Untitled",
                "start_page": start_page,
                "end_page": end_page,
                "content": item.get("content") or "",
                "pages": format_page_range(start_page=start_page, end_page=end_page),
            }
        )
    return result


@app.get("/api/study/{doc_id}")
def study_overview(doc_id: str):
    knowledge = _knowledge_for_document(doc_id)
    study = StudyEngine(knowledge)
    topics = knowledge.get_topics() or []
    recommended = None
    recs = study.recommend_topics(limit=1)
    if recs:
        rec = recs[0]
        recommended = {
            "topic": rec.get("topic"),
            "importance": rec.get("importance"),
            "difficulty": rec.get("difficulty"),
            "prerequisites": rec.get("prerequisites") or [],
        }
    return {"topics": topics, "recommended": recommended}


@app.get("/api/study/{doc_id}/summary")
def study_topic_summary(doc_id: str, topic: str):
    topic = str(topic or "").strip()
    if not topic:
        raise HTTPException(status_code=400, detail="topic is required.")
    knowledge = _knowledge_for_document(doc_id)
    if topic not in (knowledge.get_topics() or []):
        raise HTTPException(status_code=404, detail="Unknown topic.")
    study = StudyEngine(knowledge)
    summary_text = study.get_topic_content_summary(topic)
    if not summary_text:
        raise HTTPException(
            status_code=404,
            detail="No summary could be generated for this topic.",
        )
    card = study.get_study_card(topic)
    section = study.get_study_section(topic)
    return {
        "topic": topic,
        "summary": summary_text,
        "card": card,
        "pages": format_page_range(section) if section else format_page_range(pages=(card or {}).get("pages")),
    }


@app.get("/api/study/{doc_id}/material")
def study_material(doc_id: str, topic: str):
    topic = str(topic or "").strip()
    if not topic:
        raise HTTPException(status_code=400, detail="topic is required.")
    knowledge = _knowledge_for_document(doc_id)
    study = StudyEngine(knowledge)
    card = study.get_study_card(topic)
    if card is None:
        raise HTTPException(status_code=404, detail="Unknown topic.")
    section = study.get_study_section(topic)
    return {
        "card": card,
        "pages": format_page_range(section) if section else format_page_range(pages=card.get("pages")),
        "full_content": study.get_full_topic_content(topic) or "",
        "subtopics": _nested_subtopics(study, knowledge, topic),
    }


def _public_quiz(quiz_id: str, quiz: dict) -> dict:
    return {
        "quiz_id": quiz_id,
        "topics": quiz.get("topics") or [],
        "difficulty": quiz.get("difficulty"),
        "questions": [
            {
                "question": item.get("question") or "",
                "options": item.get("options") or [],
            }
            for item in quiz.get("questions") or []
        ],
    }


@app.post("/api/quiz/{doc_id}/generate")
def quiz_generate(doc_id: str, body: QuizGenerateRequest):
    topic = str(body.topic or "").strip()
    if not topic:
        raise HTTPException(status_code=400, detail="topic is required.")
    knowledge = _knowledge_for_document(doc_id)
    if topic not in (knowledge.get_topics() or []):
        raise HTTPException(status_code=404, detail="Unknown topic.")
    quiz_engine = QuizEngine(knowledge)
    try:
        quiz = quiz_engine.generate_quiz(
            [topic],
            questions=int(body.questions),
            difficulty=body.difficulty,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Quiz generation failed: {exc}") from exc
    quiz_id = str(uuid.uuid4())
    _quiz_store[quiz_id] = {"quiz": quiz, "doc_id": doc_id}
    return _public_quiz(quiz_id, quiz)


@app.post("/api/quiz/grade")
def quiz_grade(body: QuizGradeRequest):
    entry = _quiz_store.get(body.quiz_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Unknown or expired quiz.")
    quiz = entry.get("quiz") if "quiz" in entry else entry
    grader = QuizEngine.__new__(QuizEngine)
    grader.current_quiz = quiz
    grader.last_result = None
    try:
        result = QuizEngine.grade_quiz(grader, body.answers)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    doc_id = entry.get("doc_id")
    if doc_id:
        _last_quiz_results[doc_id] = result
    return result


@app.get("/api/statistics/{doc_id}")
def document_statistics(doc_id: str):
    row = get_document(doc_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Unknown document.")
    knowledge = _knowledge_for_document(doc_id)
    info = knowledge.get_structure_info()
    return {
        "filename": row.get("filename"),
        "structure": info,
        "topics": knowledge.get_topics() or [],
        "last_quiz": _last_quiz_results.get(doc_id),
    }


@app.get("/api/chat/history/category/{category_id}")
def category_chat_history(category_id: str):
    if get_category(category_id) is None:
        raise HTTPException(status_code=404, detail="Unknown category.")
    return {"messages": list_messages(category_thread_id(category_id))}


@app.delete("/api/chat/history/category/{category_id}")
def clear_category_chat_history(category_id: str):
    if get_category(category_id) is None:
        raise HTTPException(status_code=404, detail="Unknown category.")
    deleted = delete_messages(category_thread_id(category_id))
    return {"deleted": deleted}


@app.get("/api/chat/history/{doc_id}")
def chat_history(doc_id: str):
    if get_document(doc_id) is None:
        raise HTTPException(status_code=404, detail="Unknown document.")
    return {"messages": list_messages(doc_id)}


@app.delete("/api/chat/history/{doc_id}")
def clear_chat_history(doc_id: str):
    if get_document(doc_id) is None:
        raise HTTPException(status_code=404, detail="Unknown document.")
    deleted = delete_messages(doc_id)
    return {"deleted": deleted}


@app.post("/api/chat/stream")
def chat_stream(body: ChatStreamRequest):
    prompt = str(body.prompt or "").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="prompt is required.")

    if body.scope == "category":
        if not body.category_id:
            raise HTTPException(status_code=400, detail="category_id is required for category scope.")
        chat = _chat_for_category(body.category_id)
        thread_id = category_thread_id(body.category_id)
    else:
        if not body.doc_id:
            raise HTTPException(status_code=400, detail="doc_id is required for document scope.")
        chat = _chat_for_document(body.doc_id)
        thread_id = body.doc_id

    return _sse_chat(chat, prompt, thread_id, body.mode)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )
