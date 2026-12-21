"""BM25 keyword index, in pure Python (no models, no external services, nothing to download).

Persisted as a single JSON-lines file of chunks; term statistics are rebuilt on load.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .loaders import Document

DOCS_FILE = "docs.jsonl"
LEGACY_FILES = ("index.faiss",)  # from the earlier embedding-based version

STOPWORDS = frozenset(
    """a an and are as at be but by do does did for from has have had how i if in into is it its
    me my of on or our so than that the their them then there these they this to was we were what
    when where which who whom why will with you your about can could should would""".split()
)
_TOKEN = re.compile(r"[a-z0-9]+")


def _stem(word: str) -> str:
    """Very light suffix stripping so 'days'/'day' and 'launched'/'launch' match."""
    for suffix in ("ies", "ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


@dataclass
class SearchResult:
    document: Document
    score: float


class BM25Store:
    def __init__(self, index_dir: str | Path, k1: float = 1.5, b: float = 0.75):
        self.index_dir = Path(index_dir)
        self.k1 = k1
        self.b = b
        self.docs: list[Document] = []
        self._tfs: list[Counter] = []
        self._df: Counter = Counter()
        self._total_len = 0
        self._load()

    def __len__(self) -> int:
        return len(self.docs)

    # ---- persistence -------------------------------------------------------------------------
    def _load(self) -> None:
        path = self.index_dir / DOCS_FILE
        if path.exists():
            with path.open(encoding="utf-8") as f:
                docs = [Document(**json.loads(line)) for line in f if line.strip()]
            self._index(docs)

    def save(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        with (self.index_dir / DOCS_FILE).open("w", encoding="utf-8") as f:
            for d in self.docs:
                f.write(json.dumps({"text": d.text, "metadata": d.metadata}) + "\n")

    def reset(self) -> None:
        self.docs, self._tfs, self._df, self._total_len = [], [], Counter(), 0
        for name in (DOCS_FILE, *LEGACY_FILES):
            (self.index_dir / name).unlink(missing_ok=True)

    # ---- indexing ----------------------------------------------------------------------------
    def _index(self, docs: list[Document]) -> None:
        for d in docs:
            tf = Counter(tokenize(d.text))
            self.docs.append(d)
            self._tfs.append(tf)
            self._df.update(tf.keys())
            self._total_len += sum(tf.values())

    def add(self, docs: list[Document]) -> int:
        self._index(docs)
        return len(docs)

    def remove_source(self, source: str) -> int:
        """Delete every chunk whose metadata source equals `source`. Returns chunks removed."""
        keep = [d for d in self.docs if d.metadata.get("source") != source]
        removed = len(self.docs) - len(keep)
        if removed:
            self.docs, self._tfs, self._df, self._total_len = [], [], Counter(), 0
            self._index(keep)
        return removed

    # ---- search ------------------------------------------------------------------------------
    def search(self, query: str, k: int = 4) -> list[SearchResult]:
        terms = set(tokenize(query))
        if not self.docs or not terms:
            return []
        n = len(self.docs)
        avg_len = self._total_len / n or 1.0
        scored = []
        for i, tf in enumerate(self._tfs):
            doc_len = sum(tf.values())
            score = 0.0
            for t in terms:
                f = tf.get(t)
                if not f:
                    continue
                idf = math.log(1 + (n - self._df[t] + 0.5) / (self._df[t] + 0.5))
                score += (
                    idf
                    * f
                    * (self.k1 + 1)
                    / (f + self.k1 * (1 - self.b + self.b * doc_len / avg_len))
                )
            if score > 0:
                scored.append((score, i))
        scored.sort(reverse=True)
        return [SearchResult(self.docs[i], s) for s, i in scored[:k]]
