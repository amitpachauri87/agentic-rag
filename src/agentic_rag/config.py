"""Runtime configuration, read from environment variables (and an optional .env file).

Free and open source, nothing runs locally but this app:
  * Chat LLM: an open-weight model on Groq's free tier (OpenAI-compatible API), GROQ_API_KEY.
  * Retrieval: BM25 keyword search in pure Python (no embedding model).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DEFAULT_LLM_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_CHAT_MODEL = "openai/gpt-oss-120b"  # open weights, Apache-2.0, supports tool calling


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    llm_base_url: str = field(
        default_factory=lambda: os.getenv("RAG_LLM_BASE_URL", DEFAULT_LLM_BASE_URL)
    )
    chat_model: str = field(default_factory=lambda: os.getenv("RAG_CHAT_MODEL", DEFAULT_CHAT_MODEL))
    llm_timeout: int = field(default_factory=lambda: _int("RAG_LLM_TIMEOUT", 60))
    index_dir: Path = field(default_factory=lambda: Path(os.getenv("RAG_INDEX_DIR", "data/index")))
    upload_dir: Path = field(
        default_factory=lambda: Path(os.getenv("RAG_UPLOAD_DIR", "data/uploads"))
    )
    chunk_size: int = field(default_factory=lambda: _int("RAG_CHUNK_SIZE", 1000))
    chunk_overlap: int = field(default_factory=lambda: _int("RAG_CHUNK_OVERLAP", 200))
    top_k: int = field(default_factory=lambda: _int("RAG_TOP_K", 4))
    max_agent_steps: int = field(default_factory=lambda: _int("RAG_MAX_AGENT_STEPS", 4))


def get_settings() -> Settings:
    return Settings()
