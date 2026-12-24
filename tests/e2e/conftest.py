"""E2E fixtures: a real uvicorn server + real browser (Playwright), with a scripted LLM.

The LLM is replaced by `ScriptedLLM`, which behaves like a tool-calling model:
greetings are answered directly, anything else triggers `search_documents` and the answer
quotes the top passage with a [1] citation.
Supabase Auth is replaced by the in-memory `FakeAuth`.
Everything else (HTTP, cookies, FastAPI, ingestion, BM25 index, agent loop, browser UI) is real.
"""

from __future__ import annotations

import re
import socket
import threading
import time

import pytest
import uvicorn

from agentic_rag.api import create_app
from tests.conftest import FakeAuth, chat_response, tool_call

GREETING = re.compile(r"^\s*(hi|hello|hey)\b", re.I)


class ScriptedLLM:
    def __init__(self):
        from types import SimpleNamespace

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, messages, **_):
        last = messages[-1]
        if last["role"] == "tool":
            content = last["content"]
            if content.startswith("No relevant passages"):
                return chat_response("I couldn't find that in your documents.")
            first = content.split("\n\n---\n\n")[0].split("\n", 1)[-1]
            return chat_response(f"According to your documents: {first.strip()} [1]")
        question = last["content"]
        if GREETING.match(question):
            return chat_response("Hello! Upload documents and ask me about them.")
        return chat_response(tool_calls=[tool_call(question)])


class FailingLLM:
    def __init__(self):
        from types import SimpleNamespace

        def boom(**_):
            raise RuntimeError("Incorrect API key provided")

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=boom))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _serve(app):
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started:
        if time.time() > deadline:
            raise RuntimeError("server did not start")
        time.sleep(0.05)
    return server, thread, f"http://127.0.0.1:{port}"


@pytest.fixture
def make_server(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_UPLOAD_DIR", str(tmp_path / "uploads"))
    started = []

    monkeypatch.setenv("RAG_INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("RAG_CHAT_MODEL", "scripted")
    monkeypatch.setenv("RAG_FALLBACK_MODELS", "")

    def factory(llm=None, auth=None):
        app = create_app(auth=auth or FakeAuth(), llm=llm or ScriptedLLM())
        server, thread, url = _serve(app)
        started.append((server, thread))
        return url

    yield factory
    for server, thread in started:
        server.should_exit = True
        thread.join(timeout=5)


@pytest.fixture
def live_url(make_server):
    return make_server()
