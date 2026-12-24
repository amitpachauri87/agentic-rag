"""FastAPI service + browser UI. Run: `uvicorn agentic_rag.api:app --app-dir src`.

Users register and log in with Supabase Auth; the session lives in HttpOnly cookies.
/stats, /ingest and /ask need a logged-in user and only touch that user's documents.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel

from .app import MissingKey, Workspaces, build_auth
from .auth import AuthError, Session, User
from .config import get_settings
from .ingest import ingest_paths
from .loaders import SUPPORTED_EXTENSIONS
from .log import setup_logging

STATIC_DIR = Path(__file__).parent / "static"


def _llm_error_message(exc: Exception, base_url: str = "", model: str = "") -> str:
    """Turn a hosted-model error into a short, readable message (never includes the token)."""
    if isinstance(exc, MissingKey):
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
        return "OpenRouter rejected OPENROUTER_API_KEY. Check the key in .env."
    if status == 402:
        return "OpenRouter says this request needs credits. Use a ':free' model (RAG_CHAT_MODEL)."
    if status == 429:
        return (
            "The free models are busy or your daily free-request limit is reached. "
            "Wait a minute and try again."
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


class Credentials(BaseModel):
    email: str
    password: str


ACCESS_COOKIE = "rag_at"
REFRESH_COOKIE = "rag_rt"
REFRESH_MAX_AGE = 30 * 24 * 3600


def _set_session(response: Response, request: Request, session: Session) -> None:
    secure = request.url.scheme == "https"
    opts = {"httponly": True, "samesite": "lax", "secure": secure, "path": "/"}
    response.set_cookie(ACCESS_COOKIE, session.access_token, max_age=session.expires_in, **opts)
    if session.refresh_token:
        response.set_cookie(REFRESH_COOKIE, session.refresh_token, max_age=REFRESH_MAX_AGE, **opts)


def _clear_session(response: Response) -> None:
    response.delete_cookie(ACCESS_COOKIE, path="/")
    response.delete_cookie(REFRESH_COOKIE, path="/")


def create_app(auth=None, llm=None, settings=None) -> FastAPI:
    """`auth` (SupabaseAuth-like) and `llm` (OpenAI-like client) are injectable for tests."""
    setup_logging()
    settings = settings or get_settings()
    workspaces = Workspaces(settings, llm=llm)
    state: dict = {"auth": auth}

    def get_auth():
        if state["auth"] is None:
            state["auth"] = build_auth(settings)  # raises AuthError(503) if not configured
        return state["auth"]

    def resolve_user(request: Request) -> tuple[User, Session | None]:
        """User from the cookies; refreshes an expired session (returns the new Session)."""
        access = request.cookies.get(ACCESS_COOKIE)
        refresh = request.cookies.get(REFRESH_COOKIE)
        if not access and not refresh:
            raise AuthError("Please log in.", 401)
        a = get_auth()
        if access:
            try:
                return a.get_user(access), None
            except AuthError as exc:
                if exc.status_code != 401 or not refresh:
                    raise
        session = a.refresh(refresh)
        return session.user, session

    def current_user(request: Request, response: Response) -> User:
        try:
            user, new_session = resolve_user(request)
        except AuthError as exc:
            raise HTTPException(exc.status_code, exc.message) from exc
        if new_session:
            _set_session(response, request, new_session)
        return user

    api = FastAPI(title="Agentic RAG", version="0.3.0")

    @api.exception_handler(AuthError)
    def _auth_error(_request: Request, exc: AuthError):
        return JSONResponse({"detail": exc.message}, status_code=exc.status_code)

    # -- Pages --------------------------------------------------------------------------------
    @api.get("/", include_in_schema=False)
    def index(request: Request):
        try:
            _, new_session = resolve_user(request)
        except AuthError:
            return RedirectResponse("/login", status_code=303)
        resp = FileResponse(STATIC_DIR / "index.html")
        if new_session:
            _set_session(resp, request, new_session)
        return resp

    @api.get("/login", include_in_schema=False)
    def login_page(request: Request):
        try:
            resolve_user(request)
            return RedirectResponse("/", status_code=303)
        except AuthError:
            return FileResponse(STATIC_DIR / "login.html")

    # -- Public -------------------------------------------------------------------------------
    @api.get("/health")
    def health():
        return {"status": "ok"}

    @api.get("/config")
    def config():
        return {
            "host": "OpenRouter",
            "chat_model": settings.chat_model,
            "fallback_models": list(settings.fallback_models),
            "retrieval": "BM25 keyword search",
            "auth": "Supabase" if (state["auth"] or settings.supabase_url) else None,
        }

    # -- Auth ---------------------------------------------------------------------------------
    @api.post("/auth/register")
    def register(creds: Credentials, request: Request, response: Response):
        session = get_auth().sign_up(creds.email, creds.password)
        if session is None:
            return {
                "confirm_email": True,
                "message": "Account created. Check your email to confirm it, then log in.",
            }
        _set_session(response, request, session)
        return {"user": {"id": session.user.id, "email": session.user.email}}

    @api.post("/auth/login")
    def login(creds: Credentials, request: Request, response: Response):
        session = get_auth().sign_in(creds.email, creds.password)
        _set_session(response, request, session)
        return {"user": {"id": session.user.id, "email": session.user.email}}

    @api.post("/auth/logout")
    def logout(request: Request, response: Response):
        token = request.cookies.get(ACCESS_COOKIE)
        if token and state["auth"] is not None:
            state["auth"].sign_out(token)
        _clear_session(response)
        return {"ok": True}

    @api.get("/auth/me")
    def me(user: User = Depends(current_user)):  # noqa: B008
        return {"id": user.id, "email": user.email}

    # -- Documents and questions (per user) ---------------------------------------------------
    @api.get("/stats")
    def stats(user: User = Depends(current_user)):  # noqa: B008
        s = workspaces.store(user.id)
        files = sorted({Path(d.metadata.get("source", "?")).name for d in s.docs})
        return {"chunks": len(s), "files": files}

    @api.post("/ingest")
    def ingest(
        files: list[UploadFile] = File(...),  # noqa: B008
        user: User = Depends(current_user),  # noqa: B008
    ):
        for f in files:
            name = Path(f.filename or "upload").name
            if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise HTTPException(400, f"Unsupported file type: {name}")
        folder = workspaces.upload_dir(user.id)
        folder.mkdir(parents=True, exist_ok=True)
        saved = []
        for f in files:
            dest = folder / Path(f.filename or "upload").name
            with dest.open("wb") as out:
                shutil.copyfileobj(f.file, out)
            saved.append(dest)
        store = workspaces.store(user.id)
        report = ingest_paths(store, saved, settings.chunk_size, settings.chunk_overlap)
        return {
            "files": [Path(p).name for p in report.files],
            "skipped": {Path(k).name: v for k, v in report.skipped.items()},
            "chunks": report.chunks,
            "total_chunks": len(store),
        }

    @api.post("/ask")
    def ask(req: AskRequest, user: User = Depends(current_user)):  # noqa: B008
        if not req.question.strip():
            raise HTTPException(400, "question must not be empty")
        try:
            result = workspaces.agent(user.id).ask(req.question, history=req.history)
        except Exception as exc:  # hosted model errors (key, rate limit, network, model)
            msg = _llm_error_message(exc, settings.llm_base_url, settings.chat_model)
            raise HTTPException(502, msg) from exc
        body = asdict(result)
        for s in body["sources"]:
            s["source"] = Path(s["source"]).name
        return body

    return api


app = create_app()
