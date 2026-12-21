"""FastAPI service. Run: `uvicorn agentic_rag.api:app --app-dir src`."""

from __future__ import annotations

import shutil
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from .app import build_agent, build_store
from .config import get_settings
from .ingest import ingest_paths
from .loaders import SUPPORTED_EXTENSIONS


class AskRequest(BaseModel):
    question: str
    history: list[dict] | None = None


def create_app(store=None, agent=None) -> FastAPI:
    settings = get_settings()
    state: dict = {"store": store, "agent": agent}

    def get_store():
        if state["store"] is None:
            state["store"] = build_store(settings)
        return state["store"]

    def get_agent():
        if state["agent"] is None:
            state["agent"] = build_agent(get_store(), settings)
        return state["agent"]

    api = FastAPI(title="Agentic RAG", version="0.1.0")

    @api.get("/health")
    def health():
        return {"status": "ok"}

    @api.get("/stats")
    def stats():
        s = get_store()
        return {"chunks": len(s), "files": sorted({d.metadata.get("source") for d in s.docs})}

    @api.post("/ingest")
    def ingest(files: list[UploadFile] = File(...)):  # noqa: B008
        for f in files:
            name = Path(f.filename or "upload").name
            if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise HTTPException(400, f"Unsupported file type: {name}")
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        saved = []
        for f in files:
            dest = settings.upload_dir / Path(f.filename or "upload").name
            with dest.open("wb") as out:
                shutil.copyfileobj(f.file, out)
            saved.append(dest)
        report = ingest_paths(get_store(), saved, settings.chunk_size, settings.chunk_overlap)
        return {
            "files": [Path(p).name for p in report.files],
            "skipped": {Path(k).name: v for k, v in report.skipped.items()},
            "chunks": report.chunks,
            "total_chunks": len(get_store()),
        }

    @api.post("/ask")
    def ask(req: AskRequest):
        if not req.question.strip():
            raise HTTPException(400, "question must not be empty")
        return asdict(get_agent().ask(req.question, history=req.history))

    return api


app = create_app()
