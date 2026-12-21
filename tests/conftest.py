"""Shared fixtures. No test touches the network: embeddings and the LLM are faked."""

from __future__ import annotations

import hashlib
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

from agentic_rag.vectorstore import FaissStore

DIM = 256


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder: shared words -> similar vectors."""

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), DIM), dtype="float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                h = int(hashlib.md5(w.encode()).hexdigest(), 16)
                out[i, h % DIM] += 1.0
            if not out[i].any():
                out[i, 0] = 1.0
        return out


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
def embedder():
    return FakeEmbedder()


@pytest.fixture
def store(tmp_path, embedder):
    return FaissStore(embedder, tmp_path / "index")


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
