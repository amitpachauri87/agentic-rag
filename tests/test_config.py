import numpy as np
import pytest

from agentic_rag.app import MissingToken, build_llm_client, build_store
from agentic_rag.config import Settings
from agentic_rag.embeddings import HFEmbedder


def test_defaults_are_hugging_face_open_models(monkeypatch):
    for var in ("RAG_LLM_BASE_URL", "RAG_CHAT_MODEL", "RAG_EMBEDDING_MODEL"):
        monkeypatch.delenv(var, raising=False)
    s = Settings()
    assert s.llm_base_url == "https://router.huggingface.co/v1"
    assert s.chat_model == "openai/gpt-oss-20b"
    assert s.embedding_model == "BAAI/bge-small-en-v1.5"


def test_explicit_model_wins(monkeypatch):
    monkeypatch.setenv("RAG_CHAT_MODEL", "Qwen/Qwen3-32B")
    assert Settings().chat_model == "Qwen/Qwen3-32B"


def test_missing_token_is_clear(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "")
    with pytest.raises(MissingToken, match="huggingface.co/settings/tokens"):
        build_llm_client(Settings())


def test_store_without_token_still_opens(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", "")
    monkeypatch.setenv("RAG_INDEX_DIR", str(tmp_path / "idx"))
    store = build_store(Settings())
    assert len(store) == 0  # stats/reset work without a token
    with pytest.raises(MissingToken):
        store.embedder.embed(["x"])


def test_client_points_at_hf_router(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.delenv("RAG_LLM_BASE_URL", raising=False)
    client = build_llm_client(Settings())
    assert str(client.base_url).startswith("https://router.huggingface.co/v1")


class FakeHFClient:
    def __init__(self, shape_3d=False):
        self.calls = []
        self.shape_3d = shape_3d

    def feature_extraction(self, texts, model):
        self.calls.append((list(texts), model))
        n = len(texts)
        if self.shape_3d:
            return np.ones((n, 5, 4), dtype="float32")
        return np.arange(n * 4, dtype="float32").reshape(n, 4)


def test_hf_embedder_batches_and_shapes():
    fake = FakeHFClient()
    emb = HFEmbedder("BAAI/bge-small-en-v1.5", "hf_test", client=fake, batch_size=2)
    out = emb.embed(["a", "b", "c"])
    assert out.shape == (3, 4)
    assert [len(c[0]) for c in fake.calls] == [2, 1]
    assert all(c[1] == "BAAI/bge-small-en-v1.5" for c in fake.calls)


def test_hf_embedder_pools_token_level_output():
    emb = HFEmbedder("m", "hf_test", client=FakeHFClient(shape_3d=True))
    assert emb.embed(["a", "b"]).shape == (2, 4)
