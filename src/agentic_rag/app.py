"""Wiring: build the store, LLM client and agent from Settings."""

from __future__ import annotations

import os

from .agent import RetrievalAgent
from .config import Settings, get_settings
from .embeddings import make_embedder
from .vectorstore import FaissStore


class MissingAPIKey(RuntimeError):
    pass


def build_store(settings: Settings | None = None, embedder=None) -> FaissStore:
    settings = settings or get_settings()
    embedder = embedder or make_embedder(settings.embedding_provider, settings.embedding_model)
    return FaissStore(embedder, settings.index_dir)


def build_llm_client(settings: Settings | None = None):
    """OpenAI-compatible client pointed at the configured provider (xAI Grok by default)."""
    from openai import OpenAI

    settings = settings or get_settings()
    key = os.getenv(settings.llm_key_env)
    if not key:
        raise MissingAPIKey(
            f"{settings.llm_key_env} is not set (provider: {settings.llm_provider}). "
            "Add it to your environment or .env file."
        )
    return OpenAI(api_key=key, base_url=settings.llm_base_url)


def build_agent(store: FaissStore, settings: Settings | None = None, client=None) -> RetrievalAgent:
    settings = settings or get_settings()
    return RetrievalAgent(
        store,
        model=settings.chat_model,
        client=client or build_llm_client(settings),
        top_k=settings.top_k,
        max_steps=settings.max_agent_steps,
    )
