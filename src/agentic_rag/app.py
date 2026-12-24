"""Wiring: build stores, the OpenRouter client, agents and auth from Settings."""

from __future__ import annotations

import threading
from pathlib import Path

from .agent import RetrievalAgent
from .auth import SAFE_ID, AuthError, SupabaseAuth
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


def build_auth(settings: Settings | None = None) -> SupabaseAuth:
    settings = settings or get_settings()
    return SupabaseAuth(settings.supabase_url, settings.supabase_key)


class Workspaces:
    """One private knowledge base per user: data/index/users/<id>/ and data/uploads/<id>/.

    Stores and agents are created on first use and kept in memory. `llm` is injectable for
    tests; otherwise one OpenRouter client is built (lazily) and shared by all users.
    """

    def __init__(self, settings: Settings, llm=None):
        self.settings = settings
        self._llm = llm
        self._stores: dict[str, BM25Store] = {}
        self._agents: dict[str, RetrievalAgent] = {}
        self._lock = threading.Lock()

    def _check(self, user_id: str) -> str:
        if not SAFE_ID.match(user_id or ""):
            raise AuthError("Invalid user id.", 400)
        return user_id

    def upload_dir(self, user_id: str) -> Path:
        return self.settings.upload_dir / self._check(user_id)

    def store(self, user_id: str) -> BM25Store:
        uid = self._check(user_id)
        with self._lock:
            if uid not in self._stores:
                self._stores[uid] = BM25Store(self.settings.index_dir / "users" / uid)
            return self._stores[uid]

    def agent(self, user_id: str) -> RetrievalAgent:
        store = self.store(user_id)
        with self._lock:
            if self._llm is None:
                self._llm = build_llm_client(self.settings)  # raises MissingKey if unset
            if user_id not in self._agents:
                self._agents[user_id] = build_agent(store, self.settings, client=self._llm)
            return self._agents[user_id]
