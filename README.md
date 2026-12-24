# Agentic RAG System

A small, end-to-end **agentic** Retrieval-Augmented Generation system that is **free and open source**.
Every library is open source, the chat models are open-weight and served free by **OpenRouter**, and
retrieval is **BM25 keyword search** in pure Python. No model runs on your machine and no paid API is used:
one free `OPENROUTER_API_KEY` is all you need.

- **Ingestion**: PDF, DOCX and text/Markdown → chunks with overlap → BM25 keyword index (a JSON file in `data/index`).
- **Retrieval agent**: a tool-calling agent on `z-ai/glm-5.3:free` (MIT open weights; falls back to other free open-weight models when busy) that *decides* whether retrieval is needed, chooses its own search keywords, can search again with synonyms, and answers with `[n]` citations — or says it doesn't know.
- **Accounts**: login and registration pages backed by **Supabase Auth** (free tier). Each user has a private knowledge base; nobody else can see or search their documents.
- **Interfaces**: browser UI, CLI (`ingest`, `ask`, `chat`, `stats`, `reset`) and a FastAPI service.

| Part | Component | Licence | Runs on |
|---|---|---|---|
| Chat model | `z-ai/glm-5.3:free` | MIT | OpenRouter (free) |
| Fallback models | `nvidia/nemotron-3.5-lightning:free`, `google/gemma-4-31b-it:free` | open weights | OpenRouter (free) |
| Retrieval | BM25 keyword search (pure Python) | MIT (this repo) | inside the app |
| API / UI | FastAPI, plain HTML/JS | MIT | inside the app |
| Accounts | Supabase Auth | Apache-2.0 | Supabase (free tier) |

## Quick start
```bash
cp .env.example .env            # set OPENROUTER_API_KEY, SUPABASE_URL, SUPABASE_ANON_KEY
scripts/run.sh start            # creates .venv on first run, then open http://localhost:8000
```

### Setting up login (Supabase, free)
1. Create a free project at https://supabase.com.
2. In **Project Settings → API**, copy the **Project URL** into `SUPABASE_URL` and the **anon** (or
   **publishable**) key into `SUPABASE_ANON_KEY`. Never use the `service_role` / secret key.
3. In **Authentication → Sign In / Providers → Email**, decide on **Confirm email**:
   - on (default): new users must click the link Supabase emails them before logging in. The
     built-in email service only sends a few emails per hour; add your own SMTP for real use.
   - off: users are logged in straight after registering.
4. `scripts/run.sh restart`, open http://localhost:8000 and create an account.

How it works: the app calls Supabase Auth's REST API; passwords never touch this app's storage.
After login the session tokens are kept in HttpOnly, SameSite=Lax cookies (unreadable by page
scripts) and refreshed automatically. Each user's documents live in `data/index/users/<id>/`
and `data/uploads/<id>/`. The CLI is a local admin tool and uses the shared `data/index/`.

Server commands:
```bash
scripts/run.sh            # foreground with auto-reload (Ctrl-C to stop)
scripts/run.sh start      # start in the background
scripts/run.sh restart    # restart (after editing .env)
scripts/run.sh stop       # stop
scripts/run.sh status     # is it running?
scripts/run.sh logs       # follow the log
```

CLI:
```bash
source .venv/bin/activate && export PYTHONPATH=src
python -m agentic_rag ingest data/sample path/to/your/docs
python -m agentic_rag ask "What is agentic RAG?"
python -m agentic_rag chat
```

## How the agent works
```
user question ──► open LLM on OpenRouter (with search_documents tool)
                    │  needs docs?  no ──► answer directly
                    ▼ yes
              search_documents(keywords, k) ──► BM25 top-k chunks (numbered)
                    │  enough?  no ──► retry with synonyms (≤ RAG_MAX_AGENT_STEPS)
                    ▼ yes
              grounded answer with [n] citations + source list
```

## Configuration
See `.env.example`. `OPENROUTER_API_KEY`, `SUPABASE_URL` and `SUPABASE_ANON_KEY` are required for the web app. Optional: `RAG_CHAT_MODEL` (default `z-ai/glm-5.3:free`),
`RAG_FALLBACK_MODELS` (comma-separated, tried in order when the primary is busy),
`RAG_INDEX_DIR`, `RAG_UPLOAD_DIR`, `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`, `RAG_TOP_K`, `RAG_MAX_AGENT_STEPS`.
OpenRouter's free models have per-minute and daily request limits and are sometimes busy; the
app falls back to the next model and tells you when every model is unavailable. The UI shows
which model answered.

## Console logs
The server log (`scripts/run.sh logs`, or the terminal with `scripts/run.sh`) shows each pipeline step:
```
LOAD       data/uploads/policy.pdf: 3 section(s)/page(s)
CHUNKING   data/uploads/policy.pdf page 1: 2140 chars -> 3 chunk(s) (size=1000, overlap=200, ...)
INDEXING   3 chunk(s): 310 tokens, 120 new terms -> index now 3 chunk(s), 120 unique terms
QUESTION   How many vacation days do I get?
LLM call   step 1: model=z-ai/glm-5.3:free, 2 message(s), tool_choice=auto
RETRIEVAL  query='vacation days' terms=['day', 'vacation'] k=4 -> 1 match(es) of 3 chunk(s)
             #1 score=1.234 data/uploads/policy.pdf p.1 chunk 0: Employees receive 25 vacation days…
CONTEXT -> LLM: 1 passage(s), 412 chars (~103 tokens), citations ['[1]']
LLM answered (model=nvidia/nemotron-3.5-lightning:free, retrieval=True): Employees receive 25…
```
Set `RAG_LOG_LEVEL=DEBUG` in `.env` to also print every chunk preview, indexed top terms and the
full context text sent to the model.

## Development
See [AGENTS.md](AGENTS.md) for conventions and [.agents/skills/test-app/SKILL.md](.agents/skills/test-app/SKILL.md) for how to test.
```bash
scripts/test.sh          # install + lint + unit tests + browser E2E tests
scripts/test.sh --smoke  # + live CLI/API checks against OpenRouter (needs OPENROUTER_API_KEY)
```
