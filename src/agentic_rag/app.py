"""Wiring: build the store, hosted LLM client and agent from Settings."""

from __future__ import annotations

from .agent import RetrievalAgent
from .config import Settings, get_settings
from .embeddings import HFEmbedder
from .vectorstore import FaissStore

TOKEN_HELP = (
    "HF_TOKEN is not set. Create a free token at https://huggingface.co/settings/tokens "
    '(type "Fine-grained" with "Make calls to Inference Providers") and add it to .env.'
)


class MissingToken(RuntimeError):
    def __init__(self, msg: str = TOKEN_HELP):
        super().__init__(msg)


def build_store(settings: Settings | None = None, embedder=None) -> FaissStore:
    settings = settings or get_settings()
    embedder = embedder or HFEmbedder(settings.embedding_model, settings.hf_token)
    return FaissStore(embedder, settings.index_dir)


def build_llm_client(settings: Settings | None = None):
    """OpenAI-compatible client for the Hugging Face router.

    The `openai` package (Apache-2.0) is only an HTTP client here; requests go to Hugging Face.
    """
    from openai import OpenAI

    settings = settings or get_settings()
    if not settings.hf_token:
        raise MissingToken()
    return OpenAI(
        api_key=settings.hf_token, base_url=settings.llm_base_url, timeout=settings.llm_timeout
    )


def build_agent(store: FaissStore, settings: Settings | None = None, client=None) -> RetrievalAgent:
    settings = settings or get_settings()
    return RetrievalAgent(
        store,
        model=settings.chat_model,
        client=client or build_llm_client(settings),
        top_k=settings.top_k,
        max_steps=settings.max_agent_steps,
    )
