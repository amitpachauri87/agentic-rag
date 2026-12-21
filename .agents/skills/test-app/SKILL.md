---
name: test-app
description: Install, run and test the Agentic RAG app (lint, unit tests, CLI and API smoke tests). Use before every PR and whenever you need to verify a change works.
---

# Test the Agentic RAG app

All commands run from the repository root.

## Quick path: one script
```bash
scripts/test.sh            # install deps (if needed) + lint + unit tests
scripts/test.sh --fix      # auto-fix lint/format first
scripts/test.sh --smoke    # also live CLI + API smoke tests (needs OPENAI_API_KEY)
```
It exits non-zero on any failure. The manual steps below are what it runs.

## 1. Install
```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Lint (must pass)
```bash
ruff check .
ruff format --check .            # fix with: ruff format .
```

## 3. Unit tests (must pass, offline, no API key needed)
```bash
pytest -q
```
Covers loaders (PDF/DOCX/TXT), chunking, FAISS store persistence, ingestion, the agent loop
(direct answer, retrieve-then-answer, multi-search de-dup, empty index, step limit) and the API.
The LLM and embeddings are faked in `tests/conftest.py`.

## 4. Live smoke test (requires `OPENAI_API_KEY` in the environment)
Use a throwaway index so the real one is untouched:
```bash
export RAG_INDEX_DIR=/tmp/rag-smoke-index
export PYTHONPATH=src
python -m agentic_rag reset
python -m agentic_rag ingest data/sample
python -m agentic_rag stats
python -m agentic_rag ask "Which file formats does this system support?"   # expect retrieval + [n] citation
python -m agentic_rag ask "Hi!"                                              # expect direct answer, no search
```
Expected: the first `ask` prints `(searched: ...)` and lists a source from `data/sample/`;
the greeting answers without searching.

## 5. API smoke test (requires `OPENAI_API_KEY`)
```bash
RAG_INDEX_DIR=/tmp/rag-smoke-index uvicorn agentic_rag.api:app --app-dir src --port 8000 &
curl -s localhost:8000/health
curl -s -F "files=@data/sample/agentic_rag_overview.md" localhost:8000/ingest
curl -s -H 'Content-Type: application/json' \
     -d '{"question":"What is agentic RAG?"}' localhost:8000/ask
kill %1
```
Interactive docs: http://localhost:8000/docs

## If no API key is available
Steps 1–3 are mandatory and sufficient for CI. State in the PR that live smoke tests were skipped.

## Troubleshooting
- `Embedding dimension ... != index dimension`: the embedding model changed; run `reset` and re-ingest.
- `Form data requires "python-multipart"`: reinstall `requirements.txt`.
- `OpenAIError: api_key must be set`: export `OPENAI_API_KEY` (only needed for steps 4–5).
