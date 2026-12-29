import json
import os
import sqlite3
import threading
from typing import Any


class MemoryStore:
    """Хранилище настроек чатов, истории сообщений и метаданных в SQLite."""

    def __init__(self, db_path: str = "data/bot_memory.db") -> None:
        self.db_path = db_path
        parent = os.path.dirname(db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        # WAL: надёжнее при обращении из нескольких потоков/задач
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chat_settings (
                    chat_id INTEGER PRIMARY KEY,
                    settings_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sender_id INTEGER,
                    sender_label TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_messages_chat_id
                    ON messages(chat_id, id);
                """
            )
            self._conn.commit()

    def get_meta(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM meta WHERE key = ?", (key,)
            ).fetchone()
            return str(row["value"]) if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO meta(key, value) VALUES(?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, value),
            )
            self._conn.commit()

    def get_settings(self, chat_id: int, defaults: dict[str, Any]) -> dict[str, Any]:
        merged = dict(defaults)
        with self._lock:
            row = self._conn.execute(
                "SELECT settings_json FROM chat_settings WHERE chat_id = ?", (chat_id,)
            ).fetchone()
        if row:
            try:
                saved = json.loads(row["settings_json"])
                if isinstance(saved, dict):
                    merged.update(saved)
            except json.JSONDecodeError:
                pass
        return merged

    def update_setting(
        self, chat_id: int, key: str, value: Any, defaults: dict[str, Any]
    ) -> dict[str, Any]:
        current = self.get_settings(chat_id, defaults)
        current[key] = value
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO chat_settings(chat_id, settings_json) VALUES(?, ?)
                ON CONFLICT(chat_id) DO UPDATE SET settings_json = excluded.settings_json
                """,
                (chat_id, json.dumps(current, ensure_ascii=False)),
            )
            self._conn.commit()
        return current

    def export_settings_json(self, chat_id: int, defaults: dict[str, Any]) -> str:
        return json.dumps(self.get_settings(chat_id, defaults), ensure_ascii=False, indent=2)

    def add_message(
        self,
        chat_id: int,
        role: str,
        content: str,
        sender_id: int | None = None,
        sender_label: str | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO messages(chat_id, role, content, sender_id, sender_label)
                VALUES(?, ?, ?, ?, ?)
                """,
                (chat_id, role, content, sender_id, sender_label),
            )
            self._conn.commit()

    def get_history(self, chat_id: int, limit: int = 20) -> list[dict[str, str]]:
        if limit <= 0:
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT role, content FROM messages
                WHERE chat_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (chat_id, limit),
            ).fetchall()
        return [{"role": str(r["role"]), "content": str(r["content"])} for r in reversed(rows)]

    def clear_history(self, chat_id: int) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
            self._conn.commit()
