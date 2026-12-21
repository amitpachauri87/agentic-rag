import pytest

from agentic_rag.app import MissingAPIKey, build_llm_client
from agentic_rag.config import Settings


def test_defaults_are_grok_and_local_embeddings(monkeypatch):
    for var in ("RAG_LLM_PROVIDER", "RAG_EMBEDDING_PROVIDER", "RAG_CHAT_MODEL", "RAG_LLM_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    s = Settings()
    assert s.llm_provider == "xai"
    assert s.llm_base_url == "https://api.x.ai/v1"
    assert s.llm_key_env == "XAI_API_KEY"
    assert s.chat_model.startswith("grok")
    assert s.embedding_provider == "local"


def test_openai_provider(monkeypatch):
    monkeypatch.setenv("RAG_LLM_PROVIDER", "openai")
    monkeypatch.delenv("RAG_CHAT_MODEL", raising=False)
    monkeypatch.delenv("RAG_LLM_BASE_URL", raising=False)
    s = Settings()
    assert s.llm_base_url is None and s.llm_key_env == "OPENAI_API_KEY"


def test_explicit_model_wins(monkeypatch):
    monkeypatch.setenv("RAG_CHAT_MODEL", "grok-custom")
    assert Settings().chat_model == "grok-custom"


def test_invalid_provider(monkeypatch):
    monkeypatch.setenv("RAG_LLM_PROVIDER", "nope")
    with pytest.raises(ValueError):
        Settings()


def test_missing_key_is_clear(monkeypatch):
    monkeypatch.setenv("RAG_LLM_PROVIDER", "xai")
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    with pytest.raises(MissingAPIKey, match="XAI_API_KEY"):
        build_llm_client(Settings())


def test_client_points_at_xai(monkeypatch):
    monkeypatch.setenv("RAG_LLM_PROVIDER", "xai")
    monkeypatch.delenv("RAG_LLM_BASE_URL", raising=False)
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    client = build_llm_client(Settings())
    assert str(client.base_url).startswith("https://api.x.ai/v1")


def test_gemini_provider(monkeypatch):
    monkeypatch.setenv("RAG_LLM_PROVIDER", "gemini")
    monkeypatch.delenv("RAG_CHAT_MODEL", raising=False)
    monkeypatch.delenv("RAG_LLM_BASE_URL", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    s = Settings()
    assert s.llm_key_env == "GEMINI_API_KEY"
    assert s.chat_model.startswith("gemini")
    client = build_llm_client(s)
    assert "generativelanguage.googleapis.com" in str(client.base_url)
