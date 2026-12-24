#!/usr/bin/env bash
# Install, lint and test the Agentic RAG app.
#
# Usage:
#   scripts/test.sh            # install deps (if needed) + lint + unit tests + browser E2E tests
#   scripts/test.sh --no-e2e   # skip the browser E2E tests
#   scripts/test.sh --smoke    # also run live CLI + API smoke tests against OpenRouter (needs OPENROUTER_API_KEY)
#   scripts/test.sh --fix      # auto-fix lint/format issues before checking
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SMOKE=0
FIX=0
E2E=1
for arg in "$@"; do
  case "$arg" in
    --smoke) SMOKE=1 ;;
    --fix) FIX=1 ;;
    --no-e2e) E2E=0 ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

step() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
ok()   { printf '\033[1;32m✔ %s\033[0m\n' "$*"; }
fail() { printf '\033[1;31m✘ %s\033[0m\n' "$*" >&2; exit 1; }

# 1. Install -------------------------------------------------------------------
PY="${PYTHON:-python3}"
if [[ ! -x .venv/bin/python ]]; then
  step "Creating virtualenv (.venv)"
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

STAMP=.venv/.requirements.sha
REQ_SHA="$(sha256sum requirements.txt | cut -d' ' -f1)"
if [[ ! -f "$STAMP" || "$(cat "$STAMP")" != "$REQ_SHA" ]]; then
  step "Installing requirements"
  pip install -q --upgrade pip
  pip install -q -r requirements.txt
  echo "$REQ_SHA" > "$STAMP"
fi
ok "Dependencies installed"

if [[ $E2E -eq 1 ]] && ! ls "${PLAYWRIGHT_BROWSERS_PATH:-$HOME/.cache/ms-playwright}"/chromium* >/dev/null 2>&1; then
  step "Installing Chromium for Playwright"
  python -m playwright install chromium
fi

# 2. Lint ----------------------------------------------------------------------
if [[ $FIX -eq 1 ]]; then
  step "Auto-fixing lint and formatting"
  ruff check . --fix
  ruff format .
fi
step "Lint (ruff check)"
ruff check . || fail "Lint failed (try: scripts/test.sh --fix)"
step "Format check (ruff format --check)"
ruff format --check . || fail "Formatting failed (try: scripts/test.sh --fix)"
ok "Lint passed"

# 3. Unit tests (offline) ------------------------------------------------------
step "Unit tests (pytest)"
pytest -q -m "not e2e" || fail "Unit tests failed"
ok "Unit tests passed"

# 4. Browser E2E tests (real server + headless Chromium, scripted LLM) ----------
if [[ $E2E -eq 1 ]]; then
  step "Browser E2E tests (Playwright)"
  pytest -q -m e2e || fail "E2E tests failed (debug with: pytest -m e2e --headed --slowmo 300)"
  ok "E2E tests passed"
fi

# 5. Live smoke tests (optional) ----------------------------------------------
if [[ $SMOKE -eq 1 ]]; then
  if [[ -f .env ]]; then set -a; source .env; set +a; fi
  [[ -n "${OPENROUTER_API_KEY:-}" ]] || fail "--smoke needs OPENROUTER_API_KEY (environment or .env)"
  export PYTHONPATH="$ROOT/src"
  export RAG_INDEX_DIR="$(mktemp -d)/index"
  export RAG_UPLOAD_DIR="$(mktemp -d)/uploads"
  PORT="${PORT:-8765}"

  step "CLI smoke test (index: $RAG_INDEX_DIR)"
  python -m agentic_rag ingest data/sample
  python -m agentic_rag stats
  OUT="$(python -m agentic_rag ask "Which file formats does this system support?")"
  echo "$OUT"
  grep -q "searched:" <<<"$OUT" || fail "Expected the agent to use retrieval"
  OUT="$(python -m agentic_rag ask "Hi!")"
  echo "$OUT"
  grep -q "searched:" <<<"$OUT" && echo "warning: agent searched for a greeting" >&2
  ok "CLI smoke test passed"

  step "API smoke test (port $PORT)"
  uvicorn agentic_rag.api:app --app-dir src --port "$PORT" >/tmp/rag-api-smoke.log 2>&1 &
  API_PID=$!
  trap 'kill $API_PID 2>/dev/null || true' EXIT
  for _ in $(seq 1 30); do
    curl -sf "localhost:$PORT/health" >/dev/null && break
    sleep 0.5
  done
  curl -sf "localhost:$PORT/health" || fail "API did not start (see /tmp/rag-api-smoke.log)"
  echo
  # Documents need a login: without one the API must refuse.
  CODE="$(curl -s -o /dev/null -w '%{http_code}' "localhost:$PORT/stats")"
  [[ "$CODE" == "401" ]] || fail "Expected /stats to need a login (got HTTP $CODE)"
  if [[ -z "${RAG_SMOKE_EMAIL:-}" || -z "${RAG_SMOKE_PASSWORD:-}" ]]; then
    printf '  login required: OK. Set RAG_SMOKE_EMAIL and RAG_SMOKE_PASSWORD (an existing\n'
    printf '  Supabase test account) to also test upload and questions.\n'
  else
    JAR="$(mktemp)"
    LOGIN="$(python -c 'import json,os; print(json.dumps({"email": os.environ["RAG_SMOKE_EMAIL"], "password": os.environ["RAG_SMOKE_PASSWORD"]}))')"
    curl -sf -c "$JAR" -H 'Content-Type: application/json' -d "$LOGIN" "localhost:$PORT/auth/login" >/dev/null \
      || fail "/auth/login failed for RAG_SMOKE_EMAIL (see /tmp/rag-api-smoke.log)"
    curl -sf -b "$JAR" -F "files=@data/sample/agentic_rag_overview.md" "localhost:$PORT/ingest" \
      || fail "/ingest failed"
    echo
    RESP="$(curl -sf -b "$JAR" -H 'Content-Type: application/json' \
      -d '{"question":"According to my documents, what does this demo use for retrieval and for generation?"}' "localhost:$PORT/ask")" || fail "/ask failed"
    rm -f "$JAR"
    echo "$RESP"
    grep -q '"used_retrieval":true' <<<"$RESP" || fail "Expected /ask to use retrieval"
  fi
  ok "API smoke test passed"
fi

printf '\n\033[1;32mAll checks passed.\033[0m\n'
