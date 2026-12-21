from fastapi.testclient import TestClient

from agentic_rag.agent import RetrievalAgent
from agentic_rag.api import create_app
from tests.conftest import FakeChatClient, chat_response, tool_call


def test_api_end_to_end(store, sample_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_UPLOAD_DIR", str(tmp_path / "uploads"))
    client = FakeChatClient(
        [
            chat_response(tool_calls=[tool_call("Project Falcon budget")]),
            chat_response("Project Falcon's budget was 2 million dollars [1]."),
        ]
    )
    agent = RetrievalAgent(store, model="m", client=client)
    api = TestClient(create_app(store=store, agent=agent))

    assert api.get("/health").json() == {"status": "ok"}

    with (sample_dir / "falcon.docx").open("rb") as f:
        r = api.post("/ingest", files=[("files", ("falcon.docx", f))])
    assert r.status_code == 200, r.text
    assert r.json()["files"] == ["falcon.docx"]
    assert api.get("/stats").json()["chunks"] >= 1

    r = api.post("/ask", json={"question": "What was Falcon's budget?"})
    body = r.json()
    assert r.status_code == 200
    assert body["used_retrieval"] is True
    assert body["sources"][0]["source"].endswith("falcon.docx")


def test_api_rejects_bad_input(store):
    api = TestClient(create_app(store=store, agent=RetrievalAgent(store, "m", FakeChatClient([]))))
    assert api.post("/ask", json={"question": "  "}).status_code == 400
    r = api.post("/ingest", files=[("files", ("x.exe", b"bin"))])
    assert r.status_code == 400


def test_llm_error_message_uses_provider_detail():
    from agentic_rag.api import _llm_error_message

    class FakeAPIError(Exception):
        status_code = 400
        body = {"code": "invalid-argument", "error": "Incorrect API key provided."}

    assert _llm_error_message(FakeAPIError("Error code: 400")) == (
        "LLM request failed (400): Incorrect API key provided."
    )
    assert _llm_error_message(RuntimeError("boom")) == "LLM request failed: boom"

    FakeAPIError.body = '[{"error": {"code": 403, "message": "Billing required."}}]'  # list-wrapped
    assert _llm_error_message(FakeAPIError()) == "LLM request failed (400): Billing required."

    FakeAPIError.body = '{"code": "invalid-argument", "error": "Bad key."}'  # SDK 3: JSON string
    assert _llm_error_message(FakeAPIError()) == "LLM request failed (400): Bad key."


def test_error_messages_for_hosted_service():
    from types import SimpleNamespace

    from agentic_rag.api import _llm_error_message
    from agentic_rag.app import MissingToken

    assert "HF_TOKEN" in _llm_error_message(MissingToken())

    class Status(Exception):
        def __init__(self, code):
            self.response = SimpleNamespace(status_code=code)  # huggingface_hub style

    assert "rejected HF_TOKEN" in _llm_error_message(Status(401))
    assert "needs billing set up (402)" in _llm_error_message(Status(402))
    e = Status(402)
    e.server_message = "Add a card to get free credits."
    assert _llm_error_message(e).endswith("Add a card to get free credits.")
