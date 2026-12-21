# Agentic RAG System

A small, end-to-end **agentic** Retrieval-Augmented Generation system that is **100% free and open source**:
every library is open source and both models are open-weight, hosted on **Hugging Face's free
Inference Providers**. No model runs on your machine and no paid API is used — one free `HF_TOKEN` is all you need.

- **Ingestion**: PDF, DOCX and text/Markdown → chunks with overlap → embeddings from `BAAI/bge-small-en-v1.5` (MIT, hosted on HF) → **FAISS** index (MIT).
- **Retrieval agent**: a tool-calling agent on `openai/gpt-oss-20b` (Apache-2.0 open weights, hosted on HF) that *decides* whether retrieval is needed, writes its own search queries, can search multiple times, and answers with `[n]` citations — or says it doesn't know.
- **Interfaces**: browser UI, CLI (`ingest`, `ask`, `chat`, `stats`, `reset`) and a FastAPI service.

| Part | Component | Licence | Runs on |
|---|---|---|---|
| Chat model | `openai/gpt-oss-20b` (any open model with tool calling) | Apache-2.0 | Hugging Face (free tier) |
| Embedding model | `BAAI/bge-small-en-v1.5` | MIT | Hugging Face (free tier) |
| Vector index | FAISS | MIT | inside the app |
| API / UI | FastAPI, plain HTML/JS | MIT | inside the app |

## Quick start
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # set HF_TOKEN (free: huggingface.co/settings/tokens)

scripts/run.sh start            # open http://localhost:8000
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
export PYTHONPATH=src
python -m agentic_rag ingest data/sample path/to/your/docs
python -m agentic_rag ask "What is agentic RAG?"
python -m agentic_rag chat
```

## How the agent works
```
user question ──► open LLM on HF (with search_documents tool)
                    │  needs docs?  no ──► answer directly
                    ▼ yes
              search_documents(query, k) ──► FAISS top-k chunks (numbered)
                    │  enough?  no ──► reformulate & search again (≤ RAG_MAX_AGENT_STEPS)
                    ▼ yes
              grounded answer with [n] citations + source list
```

## Configuration
See `.env.example`. Main settings: `HF_TOKEN` (required; a free Hugging Face token with
"Make calls to Inference Providers"), `RAG_CHAT_MODEL` (default `openai/gpt-oss-20b`),
`RAG_EMBEDDING_MODEL` (default `BAAI/bge-small-en-v1.5`), `RAG_INDEX_DIR`, `RAG_UPLOAD_DIR`,
`RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`, `RAG_TOP_K`, `RAG_MAX_AGENT_STEPS`.

The free Hugging Face tier includes a small monthly credit, which suits demos and light use.

## Development
See [AGENTS.md](AGENTS.md) for conventions and [.agents/skills/test-app/SKILL.md](.agents/skills/test-app/SKILL.md) for how to test.
```bash
scripts/test.sh          # install + lint + unit tests + browser E2E tests
scripts/test.sh --smoke  # + live CLI/API checks against Hugging Face (needs HF_TOKEN)
```
