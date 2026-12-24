"""Runtime configuration, read from environment variables (and an optional .env file).

Free and open source, nothing runs locally but this app:
  * Chat LLM: free open-weight models on OpenRouter (OpenAI-compatible API), OPENROUTER_API_KEY.
    Free models are often busy, so OpenRouter falls back through RAG_FALLBACK_MODELS.
  * Retrieval: BM25 keyword search in pure Python (no embedding model).
  * Accounts: Supabase Auth (free tier), SUPABASE_URL + SUPABASE_ANON_KEY.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DEFAULT_LLM_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_CHAT_MODEL = "z-ai/glm-5.3:free"  # GLM, MIT licence, supports tool calling
DEFAULT_FALLBACK_MODELS = "nvidia/nemotron-3.5-lightning:free,google/gemma-4-31b-it:free"


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    api_key: str = field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY", ""))
    llm_base_url: str = field(
        default_factory=lambda: os.getenv("RAG_LLM_BASE_URL", DEFAULT_LLM_BASE_URL)
    )
    chat_model: str = field(default_factory=lambda: os.getenv("RAG_CHAT_MODEL", DEFAULT_CHAT_MODEL))
    fallback_models: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            m.strip()
            for m in os.getenv("RAG_FALLBACK_MODELS", DEFAULT_FALLBACK_MODELS).split(",")
            if m.strip()
        )
    )
    llm_timeout: int = field(default_factory=lambda: _int("RAG_LLM_TIMEOUT", 60))
    index_dir: Path = field(default_factory=lambda: Path(os.getenv("RAG_INDEX_DIR", "data/index")))
    upload_dir: Path = field(
        default_factory=lambda: Path(os.getenv("RAG_UPLOAD_DIR", "data/uploads"))
    )
    chunk_size: int = field(default_factory=lambda: _int("RAG_CHUNK_SIZE", 1000))
    chunk_overlap: int = field(default_factory=lambda: _int("RAG_CHUNK_OVERLAP", 200))
    top_k: int = field(default_factory=lambda: _int("RAG_TOP_K", 4))
    max_agent_steps: int = field(default_factory=lambda: _int("RAG_MAX_AGENT_STEPS", 4))
    supabase_url: str = field(default_factory=lambda: os.getenv("SUPABASE_URL", "").strip())
    # The project's anon (legacy) or publishable key: safe for clients, never the service key.
    supabase_key: str = field(
        default_factory=lambda: (
            os.getenv("SUPABASE_ANON_KEY") or os.getenv("SUPABASE_PUBLISHABLE_KEY", "")
        ).strip()
    )


def get_settings() -> Settings:
    return Settings()
