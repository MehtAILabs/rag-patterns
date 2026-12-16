"""A thin wrapper around LanceDB, an embedded, file-based vector database.

Each technique writes its chunks to its own LanceDB table under `.cache/lancedb/`.
Search uses cosine distance; we report *similarity* = 1 - distance, so higher is better.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import lancedb
import numpy as np

from rag_patterns.config import get_settings
from rag_patterns.core.types import Chunk, ScoredChunk

_DB_LOCK = threading.Lock()


class VectorStore:
    def __init__(self, table_name: str, db_path: Path | None = None):
        self.table_name = table_name
        self.db_path = db_path or (get_settings().cache_dir / "lancedb")
        self.db_path.mkdir(parents=True, exist_ok=True)
        self._db = lancedb.connect(str(self.db_path))
        self._table = None
        self._chunks: dict[str, Chunk] = {}

    def __len__(self) -> int:
        return len(self._chunks)

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        """(Re)create the table with these chunks and their vectors."""
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        rows = [
            {
                "id": c.id,
                "doc_id": c.doc_id,
                "title": c.title,
                "section": c.section,
                "text": c.text,
                "metadata": json.dumps(c.metadata, sort_keys=True),
                "vector": vec.astype(np.float32).tolist(),
            }
            for c, vec in zip(chunks, vectors)
        ]
        with _DB_LOCK:
            self._table = self._db.create_table(self.table_name, data=rows, mode="overwrite")
        self._chunks = {c.id: c for c in chunks}

    def search(self, query_vector: np.ndarray, k: int = 5, source: str = "vector") -> list[ScoredChunk]:
        if self._table is None:
            raise RuntimeError(f"Vector store '{self.table_name}' is empty: call add() first")
        hits = (
            self._table.search(query_vector.astype(np.float32).tolist())
            .distance_type("cosine")
            .limit(k)
            .to_list()
        )
        return [
            ScoredChunk(chunk=self._chunks[h["id"]], score=1.0 - float(h["_distance"]), rank=i + 1, source=source)
            for i, h in enumerate(hits)
        ]
