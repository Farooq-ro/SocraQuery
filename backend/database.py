"""SQLite persistence for the local FastAPI chat UI and library catalog."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

BACKEND_DIR = Path(__file__).resolve().parent
DB_PATH = BACKEND_DIR / "app_data.db"
UPLOADS_DIR = BACKEND_DIR / "uploads"
STAGING_DIR = UPLOADS_DIR / "staging"

_lock = Lock()


def _connect() -> sqlite3.Connection:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, check_same_thread=False)
    connection.row_factory = sqlite3.Row
    return connection


def _column_names(connection: sqlite3.Connection, table: str) -> set[str]:
    rows = connection.execute(f"PRAGMA table_info({table})").fetchall()
    return {row[1] for row in rows}


def _ensure_column(connection: sqlite3.Connection, table: str, column: str, ddl: str) -> None:
    if column not in _column_names(connection, table):
        connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")


def init_db() -> None:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    with _lock:
        connection = _connect()
        try:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS categories (
                    category_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    created_at TIMESTAMP NOT NULL
                );

                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    created_at TIMESTAMP NOT NULL
                );

                CREATE TABLE IF NOT EXISTS staged_uploads (
                    upload_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    category_id TEXT NOT NULL,
                    created_at TIMESTAMP NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sources TEXT,
                    timestamp TIMESTAMP NOT NULL
                );
                """
            )
            _ensure_column(connection, "documents", "category_id", "TEXT")
            _ensure_column(connection, "documents", "store_path", "TEXT")
            _ensure_chunk_tables(connection)
            connection.commit()
        finally:
            connection.close()


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def insert_category(category_id: str, name: str) -> dict:
    created = utcnow()
    with _lock:
        connection = _connect()
        try:
            connection.execute(
                "INSERT INTO categories (category_id, name, created_at) VALUES (?, ?, ?)",
                (category_id, name, created),
            )
            connection.commit()
        finally:
            connection.close()
    return {"category_id": category_id, "name": name, "created_at": created}


def get_category(category_id: str) -> dict | None:
    with _lock:
        connection = _connect()
        try:
            row = connection.execute(
                "SELECT category_id, name, created_at FROM categories WHERE category_id = ?",
                (category_id,),
            ).fetchone()
            return dict(row) if row else None
        finally:
            connection.close()


def get_category_by_name(name: str) -> dict | None:
    with _lock:
        connection = _connect()
        try:
            row = connection.execute(
                "SELECT category_id, name, created_at FROM categories WHERE name = ? COLLATE NOCASE",
                (name,),
            ).fetchone()
            return dict(row) if row else None
        finally:
            connection.close()


def list_categories() -> list[dict]:
    with _lock:
        connection = _connect()
        try:
            rows = connection.execute(
                "SELECT category_id, name, created_at FROM categories ORDER BY created_at ASC"
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            connection.close()


def insert_document(
    doc_id: str,
    filename: str,
    category_id: str | None = None,
    store_path: str | None = None,
) -> None:
    with _lock:
        connection = _connect()
        try:
            connection.execute(
                """
                INSERT INTO documents (doc_id, filename, created_at, category_id, store_path)
                VALUES (?, ?, ?, ?, ?)
                """,
                (doc_id, filename, utcnow(), category_id, store_path),
            )
            connection.commit()
        finally:
            connection.close()


def get_document(doc_id: str) -> dict | None:
    with _lock:
        connection = _connect()
        try:
            row = connection.execute(
                """
                SELECT doc_id, filename, created_at, category_id, store_path
                FROM documents WHERE doc_id = ?
                """,
                (doc_id,),
            ).fetchone()
            return dict(row) if row else None
        finally:
            connection.close()


def list_documents(category_id: str | None = None) -> list[dict]:
    with _lock:
        connection = _connect()
        try:
            if category_id is None:
                rows = connection.execute(
                    """
                    SELECT doc_id, filename, created_at, category_id, store_path
                    FROM documents
                    ORDER BY created_at ASC
                    """
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT doc_id, filename, created_at, category_id, store_path
                    FROM documents
                    WHERE category_id = ?
                    ORDER BY created_at ASC
                    """,
                    (category_id,),
                ).fetchall()
            return [dict(row) for row in rows]
        finally:
            connection.close()


def list_messages(doc_id: str) -> list[dict]:
    with _lock:
        connection = _connect()
        try:
            rows = connection.execute(
                """
                SELECT id, doc_id, role, content, sources, timestamp
                FROM chat_messages
                WHERE doc_id = ?
                ORDER BY timestamp ASC, id ASC
                """,
                (doc_id,),
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            connection.close()


def insert_message(doc_id: str, role: str, content: str, sources: str = "") -> None:
    with _lock:
        connection = _connect()
        try:
            connection.execute(
                """
                INSERT INTO chat_messages (doc_id, role, content, sources, timestamp)
                VALUES (?, ?, ?, ?, ?)
                """,
                (doc_id, role, content, sources, utcnow()),
            )
            connection.commit()
        finally:
            connection.close()


def insert_staged_upload(upload_id: str, filename: str, category_id: str) -> dict:
    created = utcnow()
    with _lock:
        connection = _connect()
        try:
            connection.execute(
                """
                INSERT INTO staged_uploads (upload_id, filename, category_id, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (upload_id, filename, category_id, created),
            )
            connection.commit()
        finally:
            connection.close()
    return {
        "upload_id": upload_id,
        "filename": filename,
        "category_id": category_id,
        "created_at": created,
    }


def get_staged_upload(upload_id: str) -> dict | None:
    with _lock:
        connection = _connect()
        try:
            row = connection.execute(
                """
                SELECT upload_id, filename, category_id, created_at
                FROM staged_uploads
                WHERE upload_id = ?
                """,
                (upload_id,),
            ).fetchone()
            return dict(row) if row else None
        finally:
            connection.close()


def delete_staged_upload(upload_id: str) -> None:
    with _lock:
        connection = _connect()
        try:
            connection.execute(
                "DELETE FROM staged_uploads WHERE upload_id = ?",
                (upload_id,),
            )
            connection.commit()
        finally:
            connection.close()


def delete_messages(doc_id: str) -> int:
    with _lock:
        connection = _connect()
        try:
            cursor = connection.execute(
                "DELETE FROM chat_messages WHERE doc_id = ?",
                (doc_id,),
            )
            connection.commit()
            return int(cursor.rowcount or 0)
        finally:
            connection.close()


def _ensure_chunk_tables(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS document_chunks (
            chunk_id TEXT PRIMARY KEY,
            doc_id TEXT NOT NULL,
            category_id TEXT,
            raw_text TEXT NOT NULL,
            context_state TEXT,
            enriched_text TEXT NOT NULL,
            embedding TEXT,
            metadata TEXT,
            created_at TIMESTAMP NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_document_chunks_doc
            ON document_chunks (doc_id);
        CREATE INDEX IF NOT EXISTS idx_document_chunks_category
            ON document_chunks (category_id);

        CREATE TABLE IF NOT EXISTS category_context (
            category_id TEXT PRIMARY KEY,
            context_state TEXT,
            updated_at TIMESTAMP NOT NULL
        );
        """
    )


def get_category_context_state(category_id: str | None) -> str:
    if not category_id:
        return ""
    with _lock:
        connection = _connect()
        try:
            _ensure_chunk_tables(connection)
            row = connection.execute(
                "SELECT context_state FROM category_context WHERE category_id = ?",
                (category_id,),
            ).fetchone()
            return str(row["context_state"] or "") if row else ""
        finally:
            connection.close()


def set_category_context_state(category_id: str | None, context_state: str | None) -> None:
    if not category_id:
        return
    with _lock:
        connection = _connect()
        try:
            _ensure_chunk_tables(connection)
            connection.execute(
                """
                INSERT INTO category_context (category_id, context_state, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(category_id) DO UPDATE SET
                    context_state = excluded.context_state,
                    updated_at = excluded.updated_at
                """,
                (category_id, str(context_state or ""), utcnow()),
            )
            connection.commit()
        finally:
            connection.close()


def delete_document_chunks(doc_id: str) -> None:
    with _lock:
        connection = _connect()
        try:
            _ensure_chunk_tables(connection)
            connection.execute("DELETE FROM document_chunks WHERE doc_id = ?", (doc_id,))
            connection.commit()
        finally:
            connection.close()


def replace_document_chunks(
    doc_id: str,
    chunks: list[dict],
    *,
    category_id: str | None = None,
) -> int:
    """Replace stored vector chunks for one document."""

    with _lock:
        connection = _connect()
        try:
            _ensure_chunk_tables(connection)
            connection.execute("DELETE FROM document_chunks WHERE doc_id = ?", (doc_id,))
            created = utcnow()
            for chunk in chunks:
                connection.execute(
                    """
                    INSERT INTO document_chunks (
                        chunk_id, doc_id, category_id, raw_text, context_state,
                        enriched_text, embedding, metadata, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(chunk.get("chunk_id") or ""),
                        doc_id,
                        category_id or chunk.get("category_id"),
                        str(chunk.get("raw_text") or ""),
                        str(chunk.get("context_state") or ""),
                        str(chunk.get("enriched_text") or chunk.get("raw_text") or ""),
                        chunk.get("embedding"),
                        json.dumps(chunk.get("metadata") or {}, ensure_ascii=False),
                        created,
                    ),
                )
            connection.commit()
            return len(chunks)
        finally:
            connection.close()

