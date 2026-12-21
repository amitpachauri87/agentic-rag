# Agentic RAG System

A small, end-to-end **agentic** Retrieval-Augmented Generation system:

- **Ingestion**: PDF, DOCX and text/Markdown → chunks with overlap → OpenAI embeddings → local **FAISS** index (persisted on disk).
- **Retrieval agent**: an OpenAI tool-calling agent that *decides* whether retrieval is needed, writes its own search queries, can search multiple times, and answers with `[n]` citations — or says it doesn't know.
- **Interfaces**: CLI (`ingest`, `ask`, `chat`, `stats`, `reset`) and a FastAPI service (`/ingest`, `/ask`, `/stats`, `/health`).

## Quick start
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...          # or put it in .env (see .env.example)
export PYTHONPATH=src

python -m agentic_rag ingest data/sample path/to/your/docs
python -m agentic_rag ask "What is agentic RAG?"
python -m agentic_rag chat
```

API:
```bash
uvicorn agentic_rag.api:app --app-dir src --reload
# open http://localhost:8000/docs
```

## How the agent works
```
user question ──► LLM (with search_documents tool)
                    │  needs docs?  no ──► answer directly
                    ▼ yes
              search_documents(query, k) ──► FAISS top-k chunks (numbered)
                    │  enough?  no ──► reformulate & search again (≤ RAG_MAX_AGENT_STEPS)
                    ▼ yes
              grounded answer with [n] citations + source list
```

## Configuration
Environment variables (see `.env.example`): `OPENAI_API_KEY`, `RAG_CHAT_MODEL` (default `gpt-4o-mini`),
`RAG_EMBEDDING_MODEL` (default `text-embedding-3-small`), `RAG_INDEX_DIR`, `RAG_UPLOAD_DIR`,
`RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`, `RAG_TOP_K`, `RAG_MAX_AGENT_STEPS`.

## Development
See [AGENTS.md](AGENTS.md) for conventions and [.agents/skills/test-app/SKILL.md](.agents/skills/test-app/SKILL.md) for how to test.
```bash
scripts/test.sh          # install + lint + unit tests
scripts/test.sh --smoke  # + live CLI/API checks (needs OPENAI_API_KEY)
```
