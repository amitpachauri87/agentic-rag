"""Runtime configuration, read from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    chat_model: str = field(default_factory=lambda: os.getenv("RAG_CHAT_MODEL", "gpt-4o-mini"))
    embedding_model: str = field(
        default_factory=lambda: os.getenv("RAG_EMBEDDING_MODEL", "text-embedding-3-small")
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
