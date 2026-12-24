# AGENTS.md

Guidance for AI coding agents (and humans) working in this repository.

## What this is
An agentic RAG system that is **free and open source end to end**: documents (PDF, DOCX, TXT/MD)
are loaded, chunked and indexed with **BM25 keyword search** (pure Python, `retriever.py`). A
tool-calling agent (`z-ai/glm-5.3:free` with fallbacks, open weights, free on **OpenRouter**,
`OPENROUTER_API_KEY`)
decides whether to call `search_documents`, which keywords to search, whether to retry with
synonyms, and answers with `[n]` citations. No model runs locally.
Exposed via a CLI, a FastAPI service and a browser UI. The web app requires login (**Supabase
Auth**, free tier, `SUPABASE_URL` + `SUPABASE_ANON_KEY`); each user has a private knowledge base
(`data/index/users/<id>/`, `data/uploads/<id>/`). The CLI works on the shared `data/index/`.

## Layout
```
src/agentic_rag/
  log.py          console logging (RAG_LOG_LEVEL): LOAD/CHUNKING/INDEXING/RETRIEVAL/CONTEXT/LLM
  config.py       Settings from env vars (OPENROUTER_API_KEY, RAG_*) / .env
  loaders.py      PDF/DOCX/text -> Document(text, metadata{source, page})
  chunking.py     Recursive character splitter with overlap
  retriever.py    BM25Store: add / search / remove_source / save / reset (data/index/docs.jsonl)
  ingest.py       load -> chunk -> index pipeline, returns IngestReport
  agent.py        RetrievalAgent: tool-calling loop, step limit, source de-duplication
  auth.py         SupabaseAuth: sign_up / sign_in / refresh / get_user / sign_out (REST via httpx)
  app.py          build_store / build_llm_client / build_agent / build_auth, per-user Workspaces
  cli.py          python -m agentic_rag {ingest,ask,chat,stats,reset}
  api.py          FastAPI: / /login, /auth/{register,login,logout,me}, /stats /ingest /ask (login required)
  static/         index.html (chat) and login.html (login/registration), no external dependencies
scripts/run.sh    start/stop/restart/status/logs for the web app
scripts/test.sh   one-shot install + lint + unit + browser E2E tests (+ --smoke)
tests/            pytest unit suite; conftest.py has FakeChatClient
tests/e2e/        Playwright browser tests against a live server (ScriptedLLM, marker `e2e`)
data/sample/      small sample docs for manual testing
.agents/skills/test-app/SKILL.md   how to install, run and test — follow before every PR
```

## Conventions
- **Tests required.** Every behaviour change or new feature ships with tests in `tests/`.
  Tests must not hit the network: inject `FakeChatClient` and `FakeAuth` from `tests/conftest.py`.
  New components that call an LLM API must accept an injectable client.
- **UI changes need E2E tests** in `tests/e2e/`. Select elements by `data-testid`.
- **Auth:** session tokens live only in HttpOnly, SameSite=Lax cookies; never expose them to page
  scripts. Every route that reads or writes documents must depend on `current_user` and use
  `Workspaces` for that user's store. Never use the Supabase service_role key.
- **No secrets in code.** Read API keys (`OPENROUTER_API_KEY`) and all config from the environment. Never commit
  `.env`, keys, or generated indexes (`data/index/`, `data/uploads/` are git-ignored). Add new
  settings to `config.py` *and* `.env.example`.
- **Lint before PRs.** `ruff check .` and `ruff format --check .` must pass (config in
  `pyproject.toml`, line length 100).
- Python ≥ 3.10, type hints on public functions, small modules with single responsibilities.
- Keep the agent's system prompt and tool schema in `agent.py`; change them together with tests
  in `tests/test_agent.py`.
- Dependencies go in `requirements.txt` with a lower bound and their licence. **Only open-source
  dependencies and open-weight models; no paid APIs and no locally run models.**

## Before opening a PR
Run `scripts/test.sh` (add `--smoke` when `OPENROUTER_API_KEY` is set); details in
`.agents/skills/test-app/SKILL.md`. That covers lint, tests and the live smoke test. Describe what you verified in the PR body.
