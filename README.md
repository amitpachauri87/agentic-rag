# Agentic RAG System

A small, end-to-end **agentic** Retrieval-Augmented Generation system:

- **Ingestion**: PDF, DOCX and text/Markdown → chunks with overlap → **local embeddings** (fastembed, no API key) → local **FAISS** index on disk.
- **Retrieval agent**: a tool-calling agent on **xAI Grok** that *decides* whether retrieval is needed, writes its own search queries, can search multiple times, and answers with `[n]` citations — or says it doesn't know. Google Gemini and OpenAI are also supported.
- **Interfaces**: browser UI, CLI (`ingest`, `ask`, `chat`, `stats`, `reset`) and a FastAPI service.

## Quick start
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # set XAI_API_KEY (from console.x.ai)

uvicorn agentic_rag.api:app --app-dir src --port 8000
# open http://localhost:8000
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
user question ──► Grok (with search_documents tool)
                    │  needs docs?  no ──► answer directly
                    ▼ yes
              search_documents(query, k) ──► FAISS top-k chunks (numbered)
                    │  enough?  no ──► reformulate & search again (≤ RAG_MAX_AGENT_STEPS)
                    ▼ yes
              grounded answer with [n] citations + source list
```

## Configuration
See `.env.example`. Main settings: `RAG_LLM_PROVIDER` (`xai` default, `gemini` or `openai`), `XAI_API_KEY`,
`RAG_CHAT_MODEL` (default `grok-4`), `RAG_EMBEDDING_PROVIDER` (`local` default, or `openai`),
`RAG_INDEX_DIR`, `RAG_UPLOAD_DIR`, `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`, `RAG_TOP_K`, `RAG_MAX_AGENT_STEPS`.

## Development
See [AGENTS.md](AGENTS.md) for conventions and [.agents/skills/test-app/SKILL.md](.agents/skills/test-app/SKILL.md) for how to test.
```bash
scripts/test.sh          # install + lint + unit tests + browser E2E tests
scripts/test.sh --smoke  # + live CLI/API checks against Grok (needs XAI_API_KEY)
```
