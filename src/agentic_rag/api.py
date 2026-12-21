"""FastAPI service + browser UI. Run: `uvicorn agentic_rag.api:app --app-dir src`."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .app import MissingToken, build_agent, build_store
from .config import get_settings
from .ingest import ingest_paths
from .loaders import SUPPORTED_EXTENSIONS

STATIC_DIR = Path(__file__).parent / "static"


def _llm_error_message(exc: Exception, base_url: str = "", model: str = "") -> str:
    """Turn a hosted-model error into a short, readable message (never includes the token)."""
    if isinstance(exc, MissingToken):
        return str(exc)
    name = type(exc).__name__
    if name == "APITimeoutError":
        return "The model took too long to answer. Try again or pick another RAG_CHAT_MODEL."
    if name == "APIConnectionError":
        return f"Cannot reach {base_url}. Check your internet connection."
    status = getattr(exc, "status_code", None) or getattr(
        getattr(exc, "response", None), "status_code", None
    )
    if status == 401:
        return "Hugging Face rejected HF_TOKEN. Check the token in .env."
    if status == 402:
        reason = getattr(exc, "server_message", None)  # huggingface_hub errors
        body = getattr(exc, "body", None)  # openai-client errors
        if not reason and isinstance(body, dict):
            reason = body.get("error") if isinstance(body.get("error"), str) else None
        return "Hugging Face Inference needs billing set up (402): " + (
            reason or "see https://huggingface.co/settings/billing"
        )
    body = getattr(exc, "body", None)
    if isinstance(body, str | bytes):
        try:
            body = json.loads(body)
        except ValueError:
            body = {"message": body.decode() if isinstance(body, bytes) else body}
    if isinstance(body, list) and body:  # some providers wrap errors in a list
        body = body[0]
    detail = None
    if isinstance(body, dict):
        err = body.get("error")
        detail = err.get("message") if isinstance(err, dict) else err
        detail = detail or body.get("message")
    msg = str(detail or exc)
    return f"LLM request failed ({status}): {msg}" if status else f"LLM request failed: {msg}"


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

    api = FastAPI(title="Agentic RAG", version="0.2.0")

    @api.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @api.get("/health")
    def health():
        return {"status": "ok"}

    @api.get("/config")
    def config():
        return {
            "host": "Hugging Face",
            "chat_model": settings.chat_model,
            "embedding_model": settings.embedding_model,
        }

    @api.get("/stats")
    def stats():
        s = get_store()
        files = sorted({Path(d.metadata.get("source", "?")).name for d in s.docs})
        return {"chunks": len(s), "files": files}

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
        try:
            report = ingest_paths(get_store(), saved, settings.chunk_size, settings.chunk_overlap)
        except Exception as exc:  # embedding service errors
            raise HTTPException(502, _llm_error_message(exc, "Hugging Face")) from exc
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
        try:
            result = get_agent().ask(req.question, history=req.history)
        except Exception as exc:  # hosted model errors (token, credits, network, model)
            msg = _llm_error_message(exc, settings.llm_base_url, settings.chat_model)
            raise HTTPException(502, msg) from exc
        body = asdict(result)
        for s in body["sources"]:
            s["source"] = Path(s["source"]).name
        return body

    return api


app = create_app()
