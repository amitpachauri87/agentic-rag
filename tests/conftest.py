"""Shared fixtures. No test touches the network: the LLM is faked."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agentic_rag.retriever import BM25Store


def tool_call(query: str, call_id: str = "call_1", k: int | None = None):
    args = {"query": query} | ({"k": k} if k else {})
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name="search_documents", arguments=json.dumps(args)),
    )


def chat_response(content: str | None = None, tool_calls=None):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class FakeChatClient:
    """Mimics `openai.OpenAI().chat.completions.create`, replaying scripted responses."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self._responses.pop(0)


@pytest.fixture
def store(tmp_path):
    return BM25Store(tmp_path / "index")


@pytest.fixture
def sample_dir(tmp_path):
    """A directory containing one TXT, one DOCX and one PDF file."""
    import docx

    d = tmp_path / "docs"
    d.mkdir()
    (d / "notes.txt").write_text(
        "The capital of the fictional country Zubrowka is Lutz.\n\n"
        "Zubrowka is famous for its mountain hotels.",
        encoding="utf-8",
    )
    document = docx.Document()
    document.add_paragraph("Project Falcon launched in March 2024.")
    document.add_paragraph("Its budget was 2 million dollars.")
    document.save(d / "falcon.docx")
    _write_pdf(d / "policy.pdf", "Employees receive 25 vacation days per year.")
    (d / "ignored.xyz").write_text("not supported")
    return d


def _write_pdf(path, text: str) -> None:
    """Write a minimal one-page PDF with extractable text (no extra dependency)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objs) + 1,
        xref,
    )
    path.write_bytes(bytes(out))


class FakeAuth:
    """In-memory stand-in for SupabaseAuth (same methods, same errors)."""

    def __init__(self, confirm_email: bool = False):
        import itertools

        self.confirm_email = confirm_email
        self.users: dict[str, tuple[str, str]] = {}  # email -> (password, id)
        self.tokens: dict[str, object] = {}  # access token -> User
        self.refresh_tokens: dict[str, object] = {}
        self._ids = itertools.count(1)

    def _session(self, user):
        import secrets

        from agentic_rag.auth import Session

        at, rt = secrets.token_hex(8), secrets.token_hex(8)
        self.tokens[at] = user
        self.refresh_tokens[rt] = user
        return Session(access_token=at, refresh_token=rt, expires_in=3600, user=user)

    def sign_up(self, email, password):
        from agentic_rag.auth import AuthError, User, validate_credentials

        email, password = validate_credentials(email, password)
        if email in self.users:
            raise AuthError("User already registered")
        uid = f"00000000-0000-0000-0000-{next(self._ids):012d}"
        self.users[email] = (password, uid)
        return None if self.confirm_email else self._session(User(uid, email))

    def sign_in(self, email, password):
        from agentic_rag.auth import AuthError, User

        email = (email or "").strip().lower()
        if self.users.get(email, (None,))[0] != password:
            raise AuthError("Invalid login credentials")
        return self._session(User(self.users[email][1], email))

    def get_user(self, token):
        from agentic_rag.auth import AuthError

        if token not in self.tokens:
            raise AuthError("Please log in.", 401)
        return self.tokens[token]

    def refresh(self, refresh_token):
        from agentic_rag.auth import AuthError

        user = self.refresh_tokens.pop(refresh_token, None)
        if user is None:
            raise AuthError("Your session has expired. Please log in again.", 401)
        return self._session(user)

    def sign_out(self, token):
        self.tokens.pop(token, None)

    def expire(self, token):
        """Test helper: make an access token invalid, as if it had expired."""
        self.tokens.pop(token, None)


PASSWORD = "correct-horse-1"


@pytest.fixture
def make_api(tmp_path, monkeypatch):
    """TestClient factory with FakeAuth and isolated index/upload folders."""
    from fastapi.testclient import TestClient

    from agentic_rag.api import create_app

    monkeypatch.setenv("RAG_UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("RAG_INDEX_DIR", str(tmp_path / "index"))

    def factory(llm=None, auth=None):
        auth = auth or FakeAuth()
        return TestClient(create_app(auth=auth, llm=llm or FakeChatClient([]))), auth

    return factory


def register(api, email="ana@example.com", password=PASSWORD):
    r = api.post("/auth/register", json={"email": email, "password": password})
    assert r.status_code == 200, r.text
    return r
