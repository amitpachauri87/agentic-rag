# AGENTS.md

Guidance for AI coding agents (and humans) working in this repository.

## What this is
An agentic RAG system: documents (PDF, DOCX, TXT/MD) are loaded, chunked, embedded **locally**
(fastembed, no API key) and stored in a **local FAISS index**. A tool-calling agent decides whether
to call `search_documents`, what query to send, whether to search again, and answers with `[n]`
citations. The LLM is **xAI Grok** by default (OpenAI-compatible API, `XAI_API_KEY`); Gemini and
OpenAI are selectable with `RAG_LLM_PROVIDER=gemini|openai`. Exposed via a CLI, a FastAPI service and a browser UI.

## Layout
```
src/agentic_rag/
  config.py       Settings from env vars (RAG_*, XAI_/GEMINI_/OPENAI_API_KEY) / .env
  loaders.py      PDF/DOCX/text -> Document(text, metadata{source, page})
  chunking.py     Recursive character splitter with overlap
  embeddings.py   LocalEmbedder (fastembed) / OpenAIEmbedder; Embedder protocol: embed(list[str])
  vectorstore.py  FaissStore: add / search / save / reset, persisted to RAG_INDEX_DIR
  ingest.py       load -> chunk -> embed -> store pipeline, returns IngestReport
  agent.py        RetrievalAgent: tool-calling loop, step limit, source de-duplication
  app.py          build_store / build_llm_client (xAI, Gemini or OpenAI) / build_agent wiring
  cli.py          python -m agentic_rag {ingest,ask,chat,stats,reset}
  api.py          FastAPI: / (browser UI) /health /config /stats /ingest /ask
  static/         index.html, the browser UI (no external dependencies)
scripts/test.sh   one-shot install + lint + unit + browser E2E tests (+ --smoke)
tests/            pytest unit suite; conftest.py has FakeEmbedder + FakeChatClient
tests/e2e/        Playwright browser tests against a live server (ScriptedLLM, marker `e2e`)
data/sample/      small sample docs for manual testing
.agents/skills/test-app/SKILL.md   how to install, run and test — follow before every PR
```

## Conventions
- **Tests required.** Every behaviour change or new feature ships with tests in `tests/`.
  Tests must not hit the network: inject `FakeEmbedder` / `FakeChatClient` from `tests/conftest.py`.
  New components that call an LLM or embedding API must accept an injectable client/embedder.
- **UI changes need E2E tests** in `tests/e2e/`. Select elements by `data-testid`.
- **No secrets in code.** Read API keys (`XAI_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`) and all config from the environment. Never commit
  `.env`, keys, or generated indexes (`data/index/`, `data/uploads/` are git-ignored). Add new
  settings to `config.py` *and* `.env.example`.
- **Lint before PRs.** `ruff check .` and `ruff format --check .` must pass (config in
  `pyproject.toml`, line length 100).
- Python ≥ 3.10, type hints on public functions, small modules with single responsibilities.
- Keep the agent's system prompt and tool schema in `agent.py`; change them together with tests
  in `tests/test_agent.py`.
- Dependencies go in `requirements.txt` with a lower bound.

## Before opening a PR
Run `scripts/test.sh` (add `--smoke` when `XAI_API_KEY` is set); details in
`.agents/skills/test-app/SKILL.md`. That covers lint, tests and the live smoke test. Describe what you verified in the PR body.
