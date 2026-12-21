"""Runtime configuration, read from environment variables (and an optional .env file).

Nothing runs on the local machine except this app: both models are open source and hosted
on Hugging Face's free Inference Providers, authenticated with a single HF_TOKEN.
  * Chat LLM: Hugging Face router (OpenAI-compatible chat-completions API with tool calling).
  * Embeddings: Hugging Face Inference (feature-extraction).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DEFAULT_LLM_BASE_URL = "https://router.huggingface.co/v1"
DEFAULT_CHAT_MODEL = "openai/gpt-oss-20b"  # open weights, Apache-2.0, supports tool calling
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"  # MIT


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    hf_token: str = field(default_factory=lambda: os.getenv("HF_TOKEN", ""))
    llm_base_url: str = field(
        default_factory=lambda: os.getenv("RAG_LLM_BASE_URL", DEFAULT_LLM_BASE_URL)
    )
    chat_model: str = field(default_factory=lambda: os.getenv("RAG_CHAT_MODEL", DEFAULT_CHAT_MODEL))
    llm_timeout: int = field(default_factory=lambda: _int("RAG_LLM_TIMEOUT", 120))
    embedding_model: str = field(
        default_factory=lambda: os.getenv("RAG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    )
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
