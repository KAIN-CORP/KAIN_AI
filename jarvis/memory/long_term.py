"""Local persistent memory with an optional Chroma backend and SQLite fallback."""

from __future__ import annotations

import hashlib
from contextlib import closing
from pathlib import Path
import sqlite3


class LongTermMemory:
    def __init__(self, path: Path, collection: str = "kain_memory") -> None:
        self.path, self.collection = path, collection
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._chroma = None
        try:
            import chromadb
            self._chroma = chromadb.PersistentClient(path=str(path.with_suffix(""))).get_or_create_collection(collection)
        except ImportError:
            with closing(sqlite3.connect(self.path)) as db:
                db.execute("CREATE TABLE IF NOT EXISTS memories (id TEXT PRIMARY KEY, text TEXT NOT NULL)")
                db.commit()

    def add(self, text: str) -> None:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if self._chroma is not None:
            self._chroma.upsert(ids=[digest], documents=[text])
        else:
            with closing(sqlite3.connect(self.path)) as db:
                db.execute("INSERT OR REPLACE INTO memories(id, text) VALUES(?, ?)", (digest, text))
                db.commit()

    def search(self, query: str, limit: int = 5) -> list[str]:
        if self._chroma is not None:
            found = self._chroma.query(query_texts=[query], n_results=limit)
            return found.get("documents", [[]])[0]
        words = set(query.casefold().split())
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT text FROM memories").fetchall()
        ranked = sorted(((len(words & set(text.casefold().split())), text) for (text,) in rows), reverse=True)
        return [text for score, text in ranked[:limit] if score]

