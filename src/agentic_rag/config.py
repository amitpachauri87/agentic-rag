"""Runtime configuration, read from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Chat providers speaking the OpenAI-compatible chat-completions API.
LLM_PROVIDERS = {
    "xai": {
        "base_url": "https://api.x.ai/v1",
        "key_env": "XAI_API_KEY",
        "default_model": "grok-4",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY",
        "default_model": "gemini-flash-latest",
    },
    "openai": {
        "base_url": None,
        "key_env": "OPENAI_API_KEY",
        "default_model": "gpt-4o-mini",
    },
}

EMBEDDING_DEFAULTS = {
    "local": "BAAI/bge-small-en-v1.5",  # fastembed, runs on CPU, no API key
    "openai": "text-embedding-3-small",
}


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _choice(name: str, default: str, allowed) -> str:
    value = os.getenv(name, default).strip().lower()
    if value not in allowed:
        raise ValueError(f"{name}={value!r} is not one of {sorted(allowed)}")
    return value


@dataclass(frozen=True)
class Settings:
    llm_provider: str = field(
        default_factory=lambda: _choice("RAG_LLM_PROVIDER", "xai", LLM_PROVIDERS)
    )
    embedding_provider: str = field(
        default_factory=lambda: _choice("RAG_EMBEDDING_PROVIDER", "local", EMBEDDING_DEFAULTS)
    )
    chat_model: str = field(default_factory=lambda: os.getenv("RAG_CHAT_MODEL", ""))
    embedding_model: str = field(default_factory=lambda: os.getenv("RAG_EMBEDDING_MODEL", ""))
    index_dir: Path = field(default_factory=lambda: Path(os.getenv("RAG_INDEX_DIR", "data/index")))
    upload_dir: Path = field(
        default_factory=lambda: Path(os.getenv("RAG_UPLOAD_DIR", "data/uploads"))
    )
    chunk_size: int = field(default_factory=lambda: _int("RAG_CHUNK_SIZE", 1000))
    chunk_overlap: int = field(default_factory=lambda: _int("RAG_CHUNK_OVERLAP", 200))
    top_k: int = field(default_factory=lambda: _int("RAG_TOP_K", 4))
    max_agent_steps: int = field(default_factory=lambda: _int("RAG_MAX_AGENT_STEPS", 4))

    def __post_init__(self):
        # Fill per-provider defaults for models left unset.
        if not self.chat_model:
            object.__setattr__(
                self, "chat_model", LLM_PROVIDERS[self.llm_provider]["default_model"]
            )
        if not self.embedding_model:
            object.__setattr__(self, "embedding_model", EMBEDDING_DEFAULTS[self.embedding_provider])

    @property
    def llm_base_url(self) -> str | None:
        return os.getenv("RAG_LLM_BASE_URL") or LLM_PROVIDERS[self.llm_provider]["base_url"]

    @property
    def llm_key_env(self) -> str:
        return LLM_PROVIDERS[self.llm_provider]["key_env"]


def get_settings() -> Settings:
    return Settings()
