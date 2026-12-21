"""Local, persistent FAISS vector store (cosine similarity via normalised inner product)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from .embeddings import Embedder
from .loaders import Document

INDEX_FILE = "index.faiss"
DOCS_FILE = "docs.jsonl"


@dataclass
class SearchResult:
    document: Document
    score: float


class FaissStore:
    def __init__(self, embedder: Embedder, index_dir: str | Path):
        self.embedder = embedder
        self.index_dir = Path(index_dir)
        self.index: faiss.Index | None = None
        self.docs: list[Document] = []
        self._load()

    def __len__(self) -> int:
        return len(self.docs)

    def _load(self) -> None:
        idx_path = self.index_dir / INDEX_FILE
        docs_path = self.index_dir / DOCS_FILE
        if idx_path.exists() and docs_path.exists():
            self.index = faiss.read_index(str(idx_path))
            with docs_path.open(encoding="utf-8") as f:
                self.docs = [Document(**json.loads(line)) for line in f if line.strip()]

    def save(self) -> None:
        if self.index is None:
            return
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_dir / INDEX_FILE))
        with (self.index_dir / DOCS_FILE).open("w", encoding="utf-8") as f:
            for d in self.docs:
                f.write(json.dumps({"text": d.text, "metadata": d.metadata}) + "\n")

    def add(self, docs: list[Document]) -> int:
        if not docs:
            return 0
        vecs = np.ascontiguousarray(self.embedder.embed([d.text for d in docs]), dtype="float32")
        faiss.normalize_L2(vecs)
        if self.index is None:
            self.index = faiss.IndexFlatIP(vecs.shape[1])
        elif self.index.d != vecs.shape[1]:
            raise ValueError(
                f"Embedding dimension {vecs.shape[1]} != index dimension {self.index.d}. "
                "Did the embedding model change? Reset the index."
            )
        self.index.add(vecs)
        self.docs.extend(docs)
        return len(docs)

    def remove_source(self, source: str) -> int:
        """Delete every chunk whose metadata source equals `source`. Returns chunks removed."""
        ids = [i for i, d in enumerate(self.docs) if d.metadata.get("source") == source]
        if not ids or self.index is None:
            return 0
        self.index.remove_ids(np.asarray(ids, dtype="int64"))  # flat index re-packs ids
        drop = set(ids)
        self.docs = [d for i, d in enumerate(self.docs) if i not in drop]
        return len(ids)

    def search(self, query: str, k: int = 4) -> list[SearchResult]:
        if self.index is None or not self.docs:
            return []
        q = np.ascontiguousarray(self.embedder.embed([query]), dtype="float32")
        faiss.normalize_L2(q)
        scores, ids = self.index.search(q, min(k, len(self.docs)))
        return [
            SearchResult(document=self.docs[i], score=float(s))
            for s, i in zip(scores[0], ids[0], strict=True)
            if i != -1
        ]

    def reset(self) -> None:
        self.index = None
        self.docs = []
        for name in (INDEX_FILE, DOCS_FILE):
            (self.index_dir / name).unlink(missing_ok=True)
