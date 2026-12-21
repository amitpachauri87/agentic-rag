import pytest

from agentic_rag.app import MissingKey, build_llm_client, build_store
from agentic_rag.config import Settings


def test_defaults_are_groq_open_model(monkeypatch):
    for var in ("RAG_LLM_BASE_URL", "RAG_CHAT_MODEL"):
        monkeypatch.delenv(var, raising=False)
    s = Settings()
    assert s.llm_base_url == "https://api.groq.com/openai/v1"
    assert s.chat_model == "openai/gpt-oss-120b"


def test_explicit_model_wins(monkeypatch):
    monkeypatch.setenv("RAG_CHAT_MODEL", "qwen/qwen3-32b")
    assert Settings().chat_model == "qwen/qwen3-32b"


def test_missing_key_is_clear(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    with pytest.raises(MissingKey, match="console.groq.com/keys"):
        build_llm_client(Settings())


def test_store_needs_no_key(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("RAG_INDEX_DIR", str(tmp_path / "idx"))
    assert len(build_store(Settings())) == 0


def test_client_points_at_groq(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.delenv("RAG_LLM_BASE_URL", raising=False)
    client = build_llm_client(Settings())
    assert str(client.base_url).startswith("https://api.groq.com/openai/v1")
