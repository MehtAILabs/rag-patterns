"""Local text embeddings with `BAAI/bge-small-en-v1.5` (runs on CPU, no API cost).

BGE models were trained with an instruction prefix for *queries* in short-query →
passage retrieval. Passages are embedded as-is. All vectors are L2-normalised, so the
dot product of two vectors equals their cosine similarity.

Embeddings are cached in a small SQLite file keyed by (model, prefix, text), so building
an index the second time takes seconds instead of minutes.
"""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

from rag_patterns.config import get_settings

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class EmbeddingCache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec BLOB)")
        self._lock = threading.Lock()

    def get_many(self, keys: list[str]) -> dict[str, np.ndarray]:
        found: dict[str, np.ndarray] = {}
        with self._lock:
            for i in range(0, len(keys), 500):
                batch = keys[i : i + 500]
                marks = ",".join("?" * len(batch))
                for key, blob in self._conn.execute(f"SELECT key, vec FROM emb WHERE key IN ({marks})", batch):
                    found[key] = np.frombuffer(blob, dtype=np.float32)
        return found

    def put_many(self, items: dict[str, np.ndarray]) -> None:
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO emb (key, vec) VALUES (?, ?)",
                [(k, v.astype(np.float32).tobytes()) for k, v in items.items()],
            )
            self._conn.commit()


class Embedder:
    def __init__(self, model_name: str | None = None, cache_dir: Path | None = None):
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        self._cache = EmbeddingCache((cache_dir or settings.cache_dir) / "embeddings.sqlite")
        self._model = None
        self._model_lock = threading.Lock()

    @property
    def model(self):
        with self._model_lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def _key(self, prefix: str, text: str) -> str:
        return hashlib.sha256(f"{self.model_name}\x00{prefix}\x00{text}".encode()).hexdigest()

    def _embed(self, texts: list[str], prefix: str) -> np.ndarray:
        keys = [self._key(prefix, t) for t in texts]
        cached = self._cache.get_many(keys)
        missing = [i for i, k in enumerate(keys) if k not in cached]
        if missing:
            vectors = self.model.encode(
                [prefix + texts[i] for i in missing],
                batch_size=32,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            new = {keys[i]: vec.astype(np.float32) for i, vec in zip(missing, vectors)}
            self._cache.put_many(new)
            cached.update(new)
        return np.vstack([cached[k] for k in keys]) if keys else np.zeros((0, 384), dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed passages (no instruction prefix)."""
        return self._embed(texts, prefix="")

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a search query (with the BGE query instruction)."""
        return self._embed([text], prefix=BGE_QUERY_INSTRUCTION)[0]


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """One shared embedder per process (the model takes a second or two to load)."""
    return Embedder()
