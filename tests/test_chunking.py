import pytest

from agentic_rag.chunking import chunk_documents, split_text
from agentic_rag.loaders import Document


def test_short_text_single_chunk():
    assert split_text("hello world", 100, 10) == ["hello world"]


def test_chunks_respect_size_and_cover_text():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = split_text(text, chunk_size=200, chunk_overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    for i in range(500):
        assert any(f"word{i}" in c for c in chunks)


def test_overlap_between_consecutive_chunks():
    text = " ".join(f"w{i}" for i in range(300))
    chunks = split_text(text, chunk_size=100, chunk_overlap=30)
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert set(a.split()[-2:]) & set(b.split()), "expected overlapping words"


def test_unbreakable_text_hard_split():
    chunks = split_text("x" * 250, chunk_size=100, chunk_overlap=0)
    assert [len(c) for c in chunks] == [100, 100, 50]


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_params(size, overlap):
    with pytest.raises(ValueError):
        split_text("abc", size, overlap)


def test_chunk_documents_keeps_metadata():
    docs = [Document(text="a. " * 200, metadata={"source": "f.txt", "page": 3})]
    chunks = chunk_documents(docs, 100, 10)
    assert len(chunks) > 1
    assert all(c.metadata["source"] == "f.txt" and c.metadata["page"] == 3 for c in chunks)
    assert [c.metadata["chunk"] for c in chunks] == list(range(len(chunks)))
