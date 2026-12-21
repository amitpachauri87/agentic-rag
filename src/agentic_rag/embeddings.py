"""Embedding backends. Local (fastembed) by default; OpenAI optional.

Tests inject a fake with the same `embed(list[str]) -> np.ndarray` interface.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


class LocalEmbedder:
    """CPU embeddings via fastembed (ONNX). Model is downloaded once, then cached."""

    def __init__(self, model: str):
        self.model = model
        self._impl = None

    def embed(self, texts: list[str]) -> np.ndarray:
        if self._impl is None:
            from fastembed import TextEmbedding

            self._impl = TextEmbedding(self.model)
        return np.asarray(list(self._impl.embed(texts)), dtype="float32")


class OpenAIEmbedder:
    def __init__(self, model: str, client=None, batch_size: int = 100):
        self._client = client
        self.model = model
        self.batch_size = batch_size

    @property
    def client(self):
        # Created lazily so commands that never embed (stats, reset) work without a key.
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI()  # reads OPENAI_API_KEY from the environment
        return self._client

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            resp = self.client.embeddings.create(model=self.model, input=batch)
            vectors.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
        return np.asarray(vectors, dtype="float32")


def make_embedder(provider: str, model: str) -> Embedder:
    if provider == "local":
        return LocalEmbedder(model)
    if provider == "openai":
        return OpenAIEmbedder(model)
    raise ValueError(f"Unknown embedding provider: {provider}")
