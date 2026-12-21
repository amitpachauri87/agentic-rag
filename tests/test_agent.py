from agentic_rag.agent import RetrievalAgent
from agentic_rag.ingest import ingest_paths
from tests.conftest import FakeChatClient, chat_response, tool_call


def make_agent(store, responses, max_steps=4):
    client = FakeChatClient(responses)
    return RetrievalAgent(store, model="test-model", client=client, max_steps=max_steps), client


def test_answers_directly_without_retrieval(store):
    agent, client = make_agent(store, [chat_response("Hello! How can I help?")])
    res = agent.ask("hi there")
    assert res.answer == "Hello! How can I help?"
    assert res.used_retrieval is False and res.sources == []
    assert res.model == "test-model"  # falls back to the configured name
    assert client.calls[0]["tools"][0]["function"]["name"] == "search_documents"


def test_retrieves_then_answers_with_sources(store, sample_dir):
    ingest_paths(store, [sample_dir], 200, 20)
    agent, client = make_agent(
        store,
        [
            chat_response(tool_calls=[tool_call("capital of Zubrowka")]),
            chat_response("The capital of Zubrowka is Lutz [1]."),
        ],
    )
    res = agent.ask("What's Zubrowka's capital?")
    assert res.used_retrieval is True
    assert res.queries == ["capital of Zubrowka"]
    assert res.sources[0].source.endswith("notes.txt")
    assert "Lutz" in res.answer
    tool_msg = client.calls[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and "Lutz" in tool_msg["content"]


def test_multiple_searches_dedupe_sources(store, sample_dir):
    ingest_paths(store, [sample_dir], 200, 20)
    agent, _ = make_agent(
        store,
        [
            chat_response(tool_calls=[tool_call("Zubrowka capital", "c1", k=1)]),
            chat_response(tool_calls=[tool_call("Zubrowka capital city", "c2", k=1)]),
            chat_response("Lutz [1]."),
        ],
    )
    res = agent.ask("capital?")
    assert len(res.queries) == 2
    assert len(res.sources) == 1  # same chunk retrieved twice is cited once


def test_empty_index_reports_no_results(store):
    agent, client = make_agent(
        store,
        [chat_response(tool_calls=[tool_call("anything")]), chat_response("I don't know.")],
    )
    res = agent.ask("What is in my docs?")
    assert "No relevant passages" in client.calls[1]["messages"][-1]["content"]
    assert res.sources == []


def test_step_limit_forces_final_answer(store, sample_dir):
    ingest_paths(store, [sample_dir], 200, 20)
    agent, client = make_agent(
        store,
        [
            chat_response(tool_calls=[tool_call("a", "c1")]),
            chat_response(tool_calls=[tool_call("b", "c2")]),
            chat_response("final"),
        ],
        max_steps=2,
    )
    assert agent.ask("q").answer == "final"
    assert client.calls[-1]["tool_choice"] == "none"


def test_reports_model_that_answered(store):
    resp = chat_response("hi")
    resp.model = "fallback/model:free"
    agent, client = make_agent(store, [resp])
    assert agent.ask("hello").model == "fallback/model:free"
    assert "extra_body" not in client.calls[0]  # nothing provider-specific unless configured
