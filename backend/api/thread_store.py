"""Thread cache and SQLite persistence for chat threads."""

import json
import logging
import os
import re
import sqlite3
import threading
from pathlib import Path

from backend.api.content_utils import utc_now_iso

logger = logging.getLogger("geekcat.api.thread_store")

_ANON_USER_ID_PATTERN = re.compile(
    r"^anon_[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
    re.IGNORECASE,
)


class ThreadStore:
    """In-memory cache + SQLite persistence for chat threads."""

    def __init__(self) -> None:
        self._threads: dict[str, dict] = {}
        self._threads_lock = threading.Lock()
        db_path = os.getenv("DB_PATH", str(Path(__file__).resolve().parents[2] / "threads.db"))
        self._thread_db_path = Path(db_path)
        self._thread_db_conn: sqlite3.Connection | None = None
        self._thread_db_lock = threading.Lock()

    # ── DB connection ──

    def _get_conn(self) -> sqlite3.Connection:
        with self._thread_db_lock:
            if self._thread_db_conn is None:
                self._thread_db_path.parent.mkdir(parents=True, exist_ok=True)
                self._thread_db_conn = sqlite3.connect(self._thread_db_path, check_same_thread=False)
                self._thread_db_conn.row_factory = sqlite3.Row
                self._thread_db_conn.execute(
                    "CREATE TABLE IF NOT EXISTS chat_threads ("
                    "id TEXT PRIMARY KEY, user_id TEXT NOT NULL, title TEXT, "
                    "status TEXT NOT NULL, created_at TEXT NOT NULL, "
                    "updated_at TEXT NOT NULL, messages_json TEXT NOT NULL DEFAULT '[]')"
                )
                self._thread_db_conn.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS chat_threads_fts "
                    "USING fts5(thread_id UNINDEXED, user_id UNINDEXED, title, content)"
                )
                existing_columns = {
                    row[1]
                    for row in self._thread_db_conn.execute("PRAGMA table_info(chat_threads)").fetchall()
                }
                if "messages_json" not in existing_columns:
                    self._thread_db_conn.execute(
                        "ALTER TABLE chat_threads ADD COLUMN messages_json TEXT NOT NULL DEFAULT '[]'"
                    )
                self._thread_db_conn.execute("DELETE FROM chat_threads_fts")
                self._thread_db_conn.execute(
                    "INSERT INTO chat_threads_fts(thread_id, user_id, title, content) "
                    "SELECT id, user_id, COALESCE(title, ''), COALESCE(messages_json, '[]') "
                    "FROM chat_threads"
                )
                self._thread_db_conn.commit()
            return self._thread_db_conn

    # ── Serialization helpers ──

    @staticmethod
    def _serialize_messages(messages: list[dict] | None) -> str:
        return json.dumps(messages or [], ensure_ascii=False)

    @staticmethod
    def _messages_to_fts_text(messages: list[dict] | None) -> str:
        if not messages:
            return ""
        chunks: list[str] = []
        for message in messages:
            if not isinstance(message, dict):
                continue
            content = str(message.get("content") or "").strip()
            if content:
                chunks.append(content)
        return "\n".join(chunks)

    @staticmethod
    def _to_fts_query(text: str) -> str:
        tokens = [t for t in re.split(r"\s+", text.strip()) if t]
        if not tokens:
            return ""
        safe = [re.sub(r"[^\w\-]", "", t) for t in tokens]
        safe = [t for t in safe if t]
        return " AND ".join(f'"{t}"*' for t in safe)

    @staticmethod
    def _deserialize_messages(raw: str | None) -> list[dict]:
        if not raw:
            return []
        try:
            payload = json.loads(raw)
            return payload if isinstance(payload, list) else []
        except Exception:
            return []

    # ── In-memory cache ──

    def cache_get(self, thread_id: str) -> dict | None:
        with self._threads_lock:
            t = self._threads.get(thread_id)
            return dict(t) if t else None

    def cache_set(self, thread: dict) -> dict:
        with self._threads_lock:
            self._threads[thread["id"]] = dict(thread)
            return self._threads[thread["id"]]

    def cache_update(self, thread_id: str, updates: dict) -> dict:
        with self._threads_lock:
            thread = dict(self._threads.get(thread_id, {}))
            if not thread:
                db_thread = self.load(thread_id)
                if db_thread:
                    thread = db_thread
                else:
                    thread = {"id": thread_id}
            thread.update(updates)
            self._threads[thread_id] = thread
            return thread

    # ── Persistence ──

    def save(self, thread: dict) -> None:
        conn = self._get_conn()
        messages = thread.get("messages", [])
        conn.execute(
            "INSERT INTO chat_threads (id, user_id, title, status, created_at, updated_at, messages_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET "
            "user_id=excluded.user_id, title=excluded.title, status=excluded.status, "
            "created_at=excluded.created_at, updated_at=excluded.updated_at, "
            "messages_json=excluded.messages_json",
            (
                thread["id"], thread["user_id"], thread.get("title"),
                thread.get("status", "active"), thread["created_at"],
                utc_now_iso(), self._serialize_messages(messages),
            ),
        )
        conn.execute("DELETE FROM chat_threads_fts WHERE thread_id = ?", (thread["id"],))
        conn.execute(
            "INSERT INTO chat_threads_fts(thread_id, user_id, title, content) VALUES (?, ?, ?, ?)",
            (thread["id"], thread["user_id"], str(thread.get("title") or ""),
             self._messages_to_fts_text(messages)),
        )
        conn.commit()

    def load(self, thread_id: str, user_id: str | None = None) -> dict | None:
        conn = self._get_conn()
        if user_id:
            row = conn.execute(
                "SELECT id, user_id, title, status, created_at, updated_at, messages_json "
                "FROM chat_threads WHERE id = ? AND user_id = ?",
                (thread_id, user_id),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT id, user_id, title, status, created_at, updated_at, messages_json "
                "FROM chat_threads WHERE id = ?",
                (thread_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"], "user_id": row["user_id"], "title": row["title"],
            "status": row["status"], "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "messages": self._deserialize_messages(row["messages_json"]),
        }

    def list(self, user_id: str, query: str | None = None) -> list[dict]:
        conn = self._get_conn()
        q = (query or "").strip()
        if q:
            fts_query = self._to_fts_query(q)
            if not fts_query:
                return []
            rows = conn.execute(
                "SELECT ct.id, ct.user_id, ct.title, ct.status, ct.created_at, ct.updated_at, ct.messages_json "
                "FROM chat_threads AS ct "
                "JOIN chat_threads_fts AS fts ON fts.thread_id = ct.id "
                "WHERE ct.user_id = ? AND fts.user_id = ? AND chat_threads_fts MATCH ? "
                "ORDER BY bm25(chat_threads_fts), ct.updated_at DESC",
                (user_id, user_id, fts_query),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, user_id, title, status, created_at, updated_at, messages_json "
                "FROM chat_threads WHERE user_id = ? ORDER BY updated_at DESC",
                (user_id,),
            ).fetchall()
        return [
            {
                "id": r["id"], "user_id": r["user_id"], "title": r["title"],
                "status": r["status"], "created_at": r["created_at"],
                "updated_at": r["updated_at"],
                "messages": self._deserialize_messages(r["messages_json"]),
            }
            for r in rows
        ]

    def delete(self, thread_id: str, user_id: str) -> bool:
        conn = self._get_conn()
        row = conn.execute("SELECT id FROM chat_threads WHERE id = ? AND user_id = ?",
                           (thread_id, user_id)).fetchone()
        if row is None:
            return False
        conn.execute("DELETE FROM chat_threads WHERE id = ? AND user_id = ?",
                     (thread_id, user_id))
        conn.execute("DELETE FROM chat_threads_fts WHERE thread_id = ? AND user_id = ?",
                     (thread_id, user_id))
        conn.commit()
        with self._threads_lock:
            self._threads.pop(thread_id, None)
        return True

    def migrate_single_owner_to_user(self, user_id: str) -> bool:
        if not _ANON_USER_ID_PATTERN.match(user_id):
            return False
        conn = self._get_conn()
        owners = [r[0] for r in conn.execute("SELECT DISTINCT user_id FROM chat_threads").fetchall()]
        if len(owners) != 1 or owners[0] == user_id:
            return False
        source = owners[0]
        conn.execute("UPDATE chat_threads SET user_id = ? WHERE user_id = ?", (user_id, source))
        conn.execute("UPDATE chat_threads_fts SET user_id = ? WHERE user_id = ?", (user_id, source))
        conn.commit()
        with self._threads_lock:
            for tid, thread in list(self._threads.items()):
                if thread.get("user_id") == source:
                    updated = dict(thread)
                    updated["user_id"] = user_id
                    self._threads[tid] = updated
        logger.info("migrated threads from %s to %s", source, user_id)
        return True
