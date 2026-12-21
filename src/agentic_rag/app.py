"""Wiring: build the store and agent from Settings."""

from __future__ import annotations

from .agent import RetrievalAgent
from .config import Settings, get_settings
from .embeddings import OpenAIEmbedder
from .vectorstore import FaissStore


def build_store(settings: Settings | None = None, embedder=None) -> FaissStore:
    settings = settings or get_settings()
    embedder = embedder or OpenAIEmbedder(settings.embedding_model)
    return FaissStore(embedder, settings.index_dir)


def build_agent(store: FaissStore, settings: Settings | None = None, client=None) -> RetrievalAgent:
    settings = settings or get_settings()
    return RetrievalAgent(
        store,
        model=settings.chat_model,
        client=client,
        top_k=settings.top_k,
        max_steps=settings.max_agent_steps,
    )
