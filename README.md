# Agentic RAG System

A small, end-to-end **agentic** Retrieval-Augmented Generation system that is **free and open source**.
Every library is open source, the chat model is open-weight and served by **Groq's free tier**, and
retrieval is **BM25 keyword search** in pure Python. No model runs on your machine and no paid API is used:
one free `GROQ_API_KEY` is all you need.

- **Ingestion**: PDF, DOCX and text/Markdown → chunks with overlap → BM25 keyword index (a JSON file in `data/index`).
- **Retrieval agent**: a tool-calling agent on `openai/gpt-oss-120b` (Apache-2.0 open weights) that *decides* whether retrieval is needed, chooses its own search keywords, can search again with synonyms, and answers with `[n]` citations — or says it doesn't know.
- **Interfaces**: browser UI, CLI (`ingest`, `ask`, `chat`, `stats`, `reset`) and a FastAPI service.

| Part | Component | Licence | Runs on |
|---|---|---|---|
| Chat model | `openai/gpt-oss-120b` (any Groq model with tool calling) | Apache-2.0 | Groq (free tier) |
| Retrieval | BM25 keyword search (pure Python) | MIT (this repo) | inside the app |
| API / UI | FastAPI, plain HTML/JS | MIT | inside the app |

## Quick start
```bash
cp .env.example .env            # set GROQ_API_KEY (free: https://console.groq.com/keys)
scripts/run.sh start            # creates .venv on first run, then open http://localhost:8000
```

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
user question ──► open LLM on Groq (with search_documents tool)
                    │  needs docs?  no ──► answer directly
                    ▼ yes
              search_documents(keywords, k) ──► BM25 top-k chunks (numbered)
                    │  enough?  no ──► retry with synonyms (≤ RAG_MAX_AGENT_STEPS)
                    ▼ yes
              grounded answer with [n] citations + source list
```

## Configuration
See `.env.example`. `GROQ_API_KEY` is required. Optional: `RAG_CHAT_MODEL` (default `openai/gpt-oss-120b`),
`RAG_INDEX_DIR`, `RAG_UPLOAD_DIR`, `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`, `RAG_TOP_K`, `RAG_MAX_AGENT_STEPS`.
Groq's free tier has per-minute and per-day rate limits; the app tells you when you hit them.

## Development
See [AGENTS.md](AGENTS.md) for conventions and [.agents/skills/test-app/SKILL.md](.agents/skills/test-app/SKILL.md) for how to test.
```bash
scripts/test.sh          # install + lint + unit tests + browser E2E tests
scripts/test.sh --smoke  # + live CLI/API checks against Groq (needs GROQ_API_KEY)
```
