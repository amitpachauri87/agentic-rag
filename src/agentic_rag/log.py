"""Console logging for the pipeline (chunking, indexing, retrieval, LLM calls).

Level comes from RAG_LOG_LEVEL (default INFO). Use DEBUG to also print full chunk previews.
"""

from __future__ import annotations

import logging
import os

LOGGER_NAME = "agentic_rag"


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"{LOGGER_NAME}.{name}")


def setup_logging() -> None:
    """Attach a console handler once (safe to call repeatedly, e.g. from CLI and API)."""
    root = logging.getLogger(LOGGER_NAME)
    root.setLevel(os.getenv("RAG_LOG_LEVEL", "INFO").upper())
    if not any(getattr(h, "_agentic_rag", False) for h in root.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)-5s [%(name)s] %(message)s", "%H:%M:%S")
        )
        handler._agentic_rag = True  # type: ignore[attr-defined]
        root.addHandler(handler)
        root.propagate = False


def preview(text: str, n: int = 100) -> str:
    """One-line, shortened text for log output."""
    flat = " ".join(text.split())
    return flat if len(flat) <= n else flat[: n - 1] + "…"
