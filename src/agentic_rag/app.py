"""Wiring: build the store, OpenRouter client and agent from Settings."""

from __future__ import annotations

from .agent import RetrievalAgent
from .config import Settings, get_settings
from .retriever import BM25Store

KEY_HELP = (
    "OPENROUTER_API_KEY is not set. Create a free key at https://openrouter.ai/keys "
    "and add it to .env as OPENROUTER_API_KEY=sk-or-..."
)


class MissingKey(RuntimeError):
    def __init__(self, msg: str = KEY_HELP):
        super().__init__(msg)


def build_store(settings: Settings | None = None) -> BM25Store:
    settings = settings or get_settings()
    return BM25Store(settings.index_dir)


def build_llm_client(settings: Settings | None = None):
    """OpenAI-compatible client for OpenRouter.

    The `openai` package (Apache-2.0) is only an HTTP client here; requests go to OpenRouter.
    """
    from openai import OpenAI

    settings = settings or get_settings()
    if not settings.api_key:
        raise MissingKey()
    return OpenAI(
        api_key=settings.api_key, base_url=settings.llm_base_url, timeout=settings.llm_timeout
    )


def build_agent(store: BM25Store, settings: Settings | None = None, client=None) -> RetrievalAgent:
    settings = settings or get_settings()
    return RetrievalAgent(
        store,
        model=settings.chat_model,
        client=client or build_llm_client(settings),
        top_k=settings.top_k,
        max_steps=settings.max_agent_steps,
        # OpenRouter tries these in order when the primary model is busy or rate-limited.
        extra_body={"models": list(settings.fallback_models)} if settings.fallback_models else None,
    )
