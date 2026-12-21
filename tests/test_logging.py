import logging

import pytest

from agentic_rag.agent import RetrievalAgent
from agentic_rag.ingest import ingest_paths
from agentic_rag.log import preview, setup_logging
from tests.conftest import FakeChatClient, chat_response, tool_call


@pytest.fixture
def logs(caplog):
    """Capture the agentic_rag logger directly (it doesn't propagate once set up)."""
    logger = logging.getLogger("agentic_rag")
    logger.addHandler(caplog.handler)
    old = logger.level
    logger.setLevel(logging.INFO)
    yield caplog
    logger.removeHandler(caplog.handler)
    logger.setLevel(old)


def messages(caplog):
    return "\n".join(r.getMessage() for r in caplog.records)


def test_chunking_and_indexing_are_logged(logs, store, sample_dir):
    ingest_paths(store, [sample_dir / "notes.txt", sample_dir / "policy.pdf"], 200, 20)
    out = messages(logs)
    assert "LOAD " in out and "notes.txt" in out
    assert "CHUNKING " in out and "policy.pdf page 1" in out
    assert "INDEXING " in out and "unique terms" in out


def test_reingest_logs_removal(logs, store, sample_dir):
    ingest_paths(store, [sample_dir / "notes.txt"], 200, 20)
    ingest_paths(store, [sample_dir / "notes.txt"], 200, 20)
    assert "removed" in messages(logs)


def test_retrieval_and_context_logged_before_llm(logs, store, sample_dir):
    ingest_paths(store, [sample_dir], 200, 20)
    client = FakeChatClient(
        [chat_response(tool_calls=[tool_call("vacation days")]), chat_response("25 days [1].")]
    )
    RetrievalAgent(store, model="m", client=client).ask("How many vacation days?")
    out = messages(logs)
    assert "QUESTION: How many vacation days?" in out
    assert "RETRIEVAL query='vacation days'" in out and "score=" in out
    assert "CONTEXT -> LLM:" in out and "passage(s)" in out
    assert "LLM call step 2" in out and "LLM answered" in out
    # retrieval is logged before the context is handed to the model
    assert out.index("RETRIEVAL") < out.index("CONTEXT -> LLM") < out.index("LLM call step 2")


def test_empty_search_logged(logs, store):
    store.search("anything")
    assert "index is empty" in messages(logs)


def test_setup_logging_is_idempotent():
    setup_logging()
    setup_logging()
    handlers = [
        h for h in logging.getLogger("agentic_rag").handlers if getattr(h, "_agentic_rag", 0)
    ]
    assert len(handlers) == 1


def test_preview_flattens_and_truncates():
    assert preview("a\n\n b") == "a b"
    assert preview("x" * 200, 10) == "x" * 9 + "…"
