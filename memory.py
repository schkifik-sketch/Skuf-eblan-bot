import json
import os
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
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
                CREATE INDEX IF NOT EXISTS idx_messages_created_at
                    ON messages(created_at);
                CREATE TABLE IF NOT EXISTS activity (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    direction TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_activity_created_at
                    ON activity(created_at);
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

    # --- Статистика для дашборда --------------------------------------------

    def count_total(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS c FROM messages").fetchone()
        return int(row["c"]) if row else 0

    def count_by_role(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT role, COUNT(*) AS c FROM messages GROUP BY role"
            ).fetchall()
        return {str(r["role"]): int(r["c"]) for r in rows}

    def count_by_chat(self, limit: int = 8) -> list[tuple[int, int]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT chat_id, COUNT(*) AS c FROM messages "
                "GROUP BY chat_id ORDER BY c DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [(int(r["chat_id"]), int(r["c"])) for r in rows]

    def per_hour(self, hours: int = 24) -> list[tuple[str, int]]:
        """Количество сообщений по часам за последние `hours` часов (UTC)."""
        hours = int(hours)
        if hours <= 0:
            return []
        with self._lock:
            rows = self._conn.execute(
                "SELECT strftime('%Y-%m-%d %H:00', created_at) AS h, COUNT(*) AS c "
                "FROM messages WHERE created_at >= datetime('now', ?) GROUP BY h",
                (f"-{hours} hours",),
            ).fetchall()
        counts = {str(r["h"]): int(r["c"]) for r in rows}
        now = datetime.now(timezone.utc)
        buckets: list[tuple[str, int]] = []
        for i in range(hours - 1, -1, -1):
            dt = now - timedelta(hours=i)
            label = dt.strftime("%Y-%m-%d %H:00")
            buckets.append((label, counts.get(label, 0)))
        return buckets

    def recent_messages(self, limit: int = 15) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, chat_id, role, content, sender_label, created_at "
                "FROM messages ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out: list[dict[str, Any]] = [
            {
                "id": int(r["id"]),
                "chat_id": int(r["chat_id"]),
                "role": str(r["role"]),
                "content": str(r["content"]),
                "sender_label": str(r["sender_label"] or ""),
                "created_at": str(r["created_at"]),
            }
            for r in rows
        ]
        out.reverse()
        return out

    # --- Общая активность Telegram-событий -----------------------------------
    # Отдельная таблица не смешивает все события с историей, которую bot
    # передаёт в LLM. Поэтому обычные сообщения не меняют его контекст.

    def record_activity(self, chat_id: int, direction: str) -> None:
        if direction not in {"incoming", "outgoing"}:
            raise ValueError(f"Неизвестное направление активности: {direction}")
        with self._lock:
            self._conn.execute(
                "INSERT INTO activity(chat_id, direction) VALUES(?, ?)",
                (chat_id, direction),
            )
            self._conn.commit()

    def activity_count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS c FROM activity").fetchone()
        return int(row["c"]) if row else 0

    def activity_by_chat(self, limit: int = 8) -> list[tuple[int, int]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT chat_id, COUNT(*) AS c FROM activity "
                "GROUP BY chat_id ORDER BY c DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [(int(r["chat_id"]), int(r["c"])) for r in rows]

    def activity_by_direction(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT direction, COUNT(*) AS c FROM activity GROUP BY direction"
            ).fetchall()
        return {str(r["direction"]): int(r["c"]) for r in rows}

    def activity_per_hour(self, hours: int = 24) -> list[tuple[str, int]]:
        hours = int(hours)
        if hours <= 0:
            return []
        with self._lock:
            rows = self._conn.execute(
                "SELECT strftime('%Y-%m-%d %H:00', created_at) AS h, COUNT(*) AS c "
                "FROM activity WHERE created_at >= datetime('now', ?) GROUP BY h",
                (f"-{hours} hours",),
            ).fetchall()
        counts = {str(r["h"]): int(r["c"]) for r in rows}
        now = datetime.now(timezone.utc)
        buckets: list[tuple[str, int]] = []
        for i in range(hours - 1, -1, -1):
            dt = now - timedelta(hours=i)
            label = dt.strftime("%Y-%m-%d %H:00")
            buckets.append((label, counts.get(label, 0)))
        return buckets
