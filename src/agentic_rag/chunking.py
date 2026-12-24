"""Recursive character text splitter (no external deps)."""

from __future__ import annotations

from .loaders import Document
from .log import get_logger, preview

log = get_logger("chunking")

DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _split(text: str, size: int, separators: list[str]) -> list[str]:
    if len(text) <= size:
        return [text]
    sep = separators[0]
    rest = separators[1:]
    if sep == "":
        return [text[i : i + size] for i in range(0, len(text), size)]
    pieces = text.split(sep)
    out: list[str] = []
    for i, piece in enumerate(pieces):
        piece = piece + (sep if i < len(pieces) - 1 else "")
        if len(piece) <= size:
            out.append(piece)
        else:
            out.extend(_split(piece, size, rest or [""]))
    return out


def split_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    pieces = _split(text, chunk_size, DEFAULT_SEPARATORS)
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if len(current) + len(piece) <= chunk_size:
            current += piece
            continue
        if current.strip():
            chunks.append(current.strip())
        tail = current[-chunk_overlap:] if chunk_overlap else ""
        current = (tail + piece) if len(tail) + len(piece) <= chunk_size else piece
    if current.strip():
        chunks.append(current.strip())
    return chunks


def chunk_documents(
    docs: list[Document], chunk_size: int = 1000, chunk_overlap: int = 200
) -> list[Document]:
    out: list[Document] = []
    for doc in docs:
        pieces = split_text(doc.text, chunk_size, chunk_overlap)
        page = doc.metadata.get("page")
        sizes = [len(c) for c in pieces]
        log.info(
            "CHUNKING %s%s: %d chars -> %d chunk(s) (size=%d, overlap=%d, min/avg/max=%s)",
            doc.metadata.get("source", "?"),
            f" page {page}" if page else "",
            len(doc.text),
            len(pieces),
            chunk_size,
            chunk_overlap,
            f"{min(sizes)}/{sum(sizes) // len(sizes)}/{max(sizes)}" if sizes else "-",
        )
        for i, chunk in enumerate(pieces):
            log.debug("  chunk %d (%d chars): %s", i, len(chunk), preview(chunk))
            out.append(Document(text=chunk, metadata={**doc.metadata, "chunk": i}))
    return out
