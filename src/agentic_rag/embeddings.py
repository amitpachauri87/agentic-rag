"""Embeddings from an open-source model hosted on Hugging Face Inference (no local model).

Tests inject a fake with the same `embed(list[str]) -> np.ndarray` interface.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


class HFEmbedder:
    def __init__(self, model: str, token: str, client=None, batch_size: int = 32):
        self.model = model
        self.token = token
        self.batch_size = batch_size
        self._client = client

    @property
    def client(self):
        # Created lazily so commands that never embed (stats, reset) work without a token.
        if self._client is None:
            from huggingface_hub import InferenceClient

            if not self.token:
                from .app import MissingToken

                raise MissingToken()
            self._client = InferenceClient(provider="hf-inference", token=self.token)
        return self._client

    def embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            vecs = np.asarray(
                self.client.feature_extraction(batch, model=self.model), dtype="float32"
            )
            if vecs.ndim == 3:  # token-level output: mean-pool to one vector per text
                vecs = vecs.mean(axis=1)
            if vecs.ndim == 1:
                vecs = vecs[None, :]
            out.append(vecs)
        return np.vstack(out) if out else np.zeros((0, 0), dtype="float32")
