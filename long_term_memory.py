"""
Phase 6: KAIN Long-Term Memory (Persistent SQLite Store)
========================================================
Complements memory.py (training ReplayBuffer) by giving KAIN persistent
long-term memory across restarts in KAIN_STATE/kain_memory.db:
- Facts & learned knowledge
- User preferences & decisions
- Session / conversation summaries
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "KAIN_STATE" / "kain_memory.db"


class LongTermMemory:
    """Persistent SQLite memory for facts, preferences, and summaries."""

    def __init__(self, db_path: str | Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a connection, commit on success, and always close it.

        Closing matters on Windows: an open handle keeps the database file
        locked, so the next process (or the next test) cannot touch it.
        """
        conn = sqlite3.connect(str(self.db_path))
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(category, key)
                )
                """
            )

    def remember(self, key: str, value: str, category: str = "fact") -> Dict[str, Any]:
        """Store or update a long-term memory item."""
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memories (category, key, value, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(category, key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (category.strip(), key.strip(), value.strip(), now, now),
            )
        return {"ok": True, "category": category, "key": key, "value": value}

    def recall(self, query: str, category: Optional[str] = None, limit: int = 10) -> List[Dict[str, Any]]:
        """Search memories by keyword across key and value."""
        q = f"%{query.strip()}%"
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            if category:
                rows = conn.execute(
                    "SELECT category, key, value, updated_at FROM memories WHERE category = ? AND (key LIKE ? OR value LIKE ?) ORDER BY updated_at DESC LIMIT ?",
                    (category.strip(), q, q, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT category, key, value, updated_at FROM memories WHERE key LIKE ? OR value LIKE ? ORDER BY updated_at DESC LIMIT ?",
                    (q, q, limit),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_exact(self, key: str, category: str = "fact") -> Optional[str]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM memories WHERE category = ? AND key = ?",
                (category.strip(), key.strip()),
            ).fetchone()
        return row[0] if row else None

    def count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])
