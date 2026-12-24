from tests.conftest import FakeChatClient, chat_response, register, tool_call


def test_api_end_to_end(make_api, sample_dir, tmp_path):
    llm = FakeChatClient(
        [
            chat_response(tool_calls=[tool_call("Project Falcon budget")]),
            chat_response("Project Falcon's budget was 2 million dollars [1]."),
        ]
    )
    api, _ = make_api(llm=llm)
    assert api.get("/health").json() == {"status": "ok"}
    uid = register(api).json()["user"]["id"]

    with (sample_dir / "falcon.docx").open("rb") as f:
        r = api.post("/ingest", files=[("files", ("falcon.docx", f))])
    assert r.status_code == 200, r.text
    assert r.json()["files"] == ["falcon.docx"]
    assert api.get("/stats").json()["chunks"] >= 1
    # Saved in the user's own folders
    assert (tmp_path / "uploads" / uid / "falcon.docx").exists()
    assert (tmp_path / "index" / "users" / uid / "docs.jsonl").exists()

    r = api.post("/ask", json={"question": "What was Falcon's budget?"})
    body = r.json()
    assert r.status_code == 200
    assert body["used_retrieval"] is True
    assert body["sources"][0]["source"].endswith("falcon.docx")


def test_api_rejects_bad_input(make_api):
    api, _ = make_api()
    register(api)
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


def test_error_messages_for_openrouter():
    from types import SimpleNamespace

    from agentic_rag.api import _llm_error_message
    from agentic_rag.app import MissingKey

    assert "OPENROUTER_API_KEY" in _llm_error_message(MissingKey())

    class Status(Exception):
        def __init__(self, code):
            self.response = SimpleNamespace(status_code=code)

    assert "rejected OPENROUTER_API_KEY" in _llm_error_message(Status(401))
    assert "busy" in _llm_error_message(Status(429))
    assert ":free" in _llm_error_message(Status(402))
