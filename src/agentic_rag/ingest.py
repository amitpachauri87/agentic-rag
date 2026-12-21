"""Ingestion pipeline: load -> chunk -> index (BM25)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .chunking import chunk_documents
from .loaders import iter_files, load_file
from .log import get_logger
from .retriever import BM25Store

log = get_logger("ingest")


@dataclass
class IngestReport:
    files: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    chunks: int = 0


def ingest_paths(
    store: BM25Store,
    paths: Iterable[str | Path],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> IngestReport:
    report = IngestReport()
    all_chunks = []
    for path in iter_files(paths):
        try:
            docs = load_file(path)
        except Exception as exc:  # keep going on bad files, report them
            report.skipped[str(path)] = str(exc)
            log.warning("LOAD skipped %s: %s", path, exc)
            continue
        if not docs:
            report.skipped[str(path)] = "no extractable text"
            log.warning("LOAD skipped %s: no extractable text", path)
            continue
        log.info("LOAD %s: %d section(s)/page(s)", path, len(docs))
        store.remove_source(str(path))  # re-ingesting a file replaces its old chunks
        all_chunks.extend(chunk_documents(docs, chunk_size, chunk_overlap))
        report.files.append(str(path))
    report.chunks = store.add(all_chunks)
    store.save()
    return report
