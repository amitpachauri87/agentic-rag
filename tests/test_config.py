import pytest

from agentic_rag.app import MissingKey, build_agent, build_llm_client, build_store
from agentic_rag.config import Settings


def test_defaults_are_openrouter_free_models(monkeypatch):
    for var in ("RAG_LLM_BASE_URL", "RAG_CHAT_MODEL", "RAG_FALLBACK_MODELS"):
        monkeypatch.delenv(var, raising=False)
    s = Settings()
    assert s.llm_base_url == "https://openrouter.ai/api/v1"
    assert s.chat_model == "z-ai/glm-5.3:free"
    assert s.fallback_models and all(m.endswith(":free") for m in s.fallback_models)


def test_explicit_models_win(monkeypatch):
    monkeypatch.setenv("RAG_CHAT_MODEL", "qwen/some-model:free")
    monkeypatch.setenv("RAG_FALLBACK_MODELS", " a:free , ,b:free ")
    s = Settings()
    assert s.chat_model == "qwen/some-model:free"
    assert s.fallback_models == ("a:free", "b:free")


def test_no_fallbacks(monkeypatch):
    monkeypatch.setenv("RAG_FALLBACK_MODELS", "")
    assert Settings().fallback_models == ()


def test_missing_key_is_clear(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    with pytest.raises(MissingKey, match="openrouter.ai/keys"):
        build_llm_client(Settings())


def test_store_needs_no_key(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("RAG_INDEX_DIR", str(tmp_path / "idx"))
    assert len(build_store(Settings())) == 0


def test_client_points_at_openrouter(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.delenv("RAG_LLM_BASE_URL", raising=False)
    client = build_llm_client(Settings())
    assert str(client.base_url).startswith("https://openrouter.ai/api/v1")


def test_agent_sends_fallback_models(monkeypatch, store):
    from tests.conftest import FakeChatClient, chat_response

    monkeypatch.setenv("RAG_FALLBACK_MODELS", "x:free,y:free")
    client = FakeChatClient([chat_response("hi")])
    agent = build_agent(store, Settings(), client=client)
    agent.ask("hello")
    assert client.calls[0]["extra_body"] == {"models": ["x:free", "y:free"]}


def test_supabase_settings_are_trimmed(monkeypatch):
    from agentic_rag.config import get_settings

    monkeypatch.setenv("SUPABASE_URL", " https://proj.supabase.co ")
    monkeypatch.setenv("SUPABASE_ANON_KEY", " sb_publishable_x\n")
    s = get_settings()
    assert s.supabase_url == "https://proj.supabase.co"
    assert s.supabase_key == "sb_publishable_x"
