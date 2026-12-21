---
name: test-app
description: Install, run and test the Agentic RAG app (lint, unit tests, browser E2E tests, live CLI/API smoke tests). Use before every PR and whenever you need to verify a change works.
---

# Test the Agentic RAG app

All commands run from the repository root.

## Quick path: one script
```bash
scripts/test.sh            # install deps (if needed) + lint + unit tests + browser E2E tests
scripts/test.sh --fix      # auto-fix lint/format first
scripts/test.sh --no-e2e   # skip browser tests
scripts/test.sh --smoke    # also live CLI + API checks against Hugging Face (needs HF_TOKEN)
```
It exits non-zero on the first failure. The manual steps below are what it runs.

## 1. Install
```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m playwright install chromium   # browser for E2E tests (once)
cp .env.example .env                    # then set HF_TOKEN (free, huggingface.co/settings/tokens)
```
No models are downloaded: chat and embeddings run on Hugging Face.

## 2. Lint (must pass)
```bash
ruff check .
ruff format --check .            # fix with: ruff format .
```

## 3. Unit tests (must pass, offline, no API key)
```bash
pytest -q -m "not e2e"
```
Covers loaders (PDF/DOCX/TXT), chunking, FAISS persistence, ingestion, provider config,
the agent loop (direct answer, retrieve-then-answer, multi-search de-dup, empty index,
step limit) and the API. The LLM and embeddings are faked in `tests/conftest.py`.

## 4. Browser E2E tests (must pass, offline, no API key)
```bash
pytest -q -m e2e                         # headless Chromium
pytest -m e2e --headed --slowmo 300      # watch it run
```
Starts a real uvicorn server and drives the UI with Playwright: page load, uploading
PDF/DOCX/TXT, retrieval answer with citations and sources, greeting without search,
multi-turn chat, unsupported file error, LLM failure shown to the user. The LLM is a
`ScriptedLLM` (tests/e2e/conftest.py), so results are deterministic.

## 5. Live smoke test (requires `HF_TOKEN`)
```bash
export RAG_INDEX_DIR=/tmp/rag-smoke-index PYTHONPATH=src
python -m agentic_rag reset
python -m agentic_rag ingest data/sample
python -m agentic_rag ask "Which file formats does this system support?"   # expect search + [n]
python -m agentic_rag ask "Hi!"                                              # expect no search
```

## 6. Run in the browser
```bash
scripts/run.sh start      # or: scripts/run.sh (foreground, auto-reload)
scripts/run.sh restart    # after editing .env
scripts/run.sh stop
```
Open http://localhost:8000 — upload files on the left, chat on the right.
API docs: http://localhost:8000/docs

## If no API key is available
Steps 1–4 are mandatory and sufficient for CI. State in the PR that live smoke tests were skipped.

## Troubleshooting
- `HF_TOKEN is not set` / `rejected HF_TOKEN`: create a fine-grained token with "Make calls to Inference Providers".
- `needs billing set up (402)`: HF requires a verified card on the account to grant the free monthly credit (or pre-paid credits).
- Model errors (not found / no tool support): set `RAG_CHAT_MODEL` to another open model listed at https://huggingface.co/models?inference_provider=all&other=conversational
- `Embedding dimension ... != index dimension`: embedding model changed; `python -m agentic_rag reset` and re-ingest.
- `Executable doesn't exist ... chromium`: run `python -m playwright install chromium`.
