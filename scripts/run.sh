#!/usr/bin/env bash
# Run the Agentic RAG web app (UI + API) at http://localhost:${PORT:-8000}
#
# Usage:
#   scripts/run.sh            # run in the foreground (Ctrl-C to stop), auto-reload on code changes
#   scripts/run.sh start      # start in the background
#   scripts/run.sh stop       # stop the background server
#   scripts/run.sh restart    # stop + start (use after editing .env)
#   scripts/run.sh status     # is it running?
#   scripts/run.sh logs       # follow the server log
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"
PIDFILE="$ROOT/.server.pid"
LOGFILE="$ROOT/.server.log"

if [[ ! -x .venv/bin/uvicorn ]]; then
  echo "Setting up .venv (first run)…"
  python3 -m venv .venv
  .venv/bin/pip install -q -r requirements.txt
fi
[[ -f .env ]] || echo "warning: no .env file; copy .env.example to .env and set OPENROUTER_API_KEY" >&2

running() { [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

start() {
  if running; then echo "Already running (pid $(cat "$PIDFILE")) at http://localhost:$PORT"; return; fi
  nohup .venv/bin/uvicorn agentic_rag.api:app --app-dir src --host "$HOST" --port "$PORT" \
    >"$LOGFILE" 2>&1 &
  echo $! >"$PIDFILE"
  for _ in $(seq 1 40); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then
      echo "Running (pid $(cat "$PIDFILE")) at http://localhost:$PORT"
      return
    fi
    running || break
    sleep 0.25
  done
  echo "Server failed to start; last log lines:" >&2
  tail -20 "$LOGFILE" >&2
  rm -f "$PIDFILE"
  exit 1
}

stop() {
  if running; then
    kill "$(cat "$PIDFILE")"
    for _ in $(seq 1 20); do running || break; sleep 0.25; done
    echo "Stopped."
  else
    echo "Not running."
  fi
  rm -f "$PIDFILE"
}

case "${1:-}" in
  "") exec .venv/bin/uvicorn agentic_rag.api:app --app-dir src --host "$HOST" --port "$PORT" --reload ;;
  start) start ;;
  stop) stop ;;
  restart) stop; start ;;
  status) if running; then echo "Running (pid $(cat "$PIDFILE")) at http://localhost:$PORT"; else echo "Not running."; fi ;;
  logs) tail -f "$LOGFILE" ;;
  *) sed -n '2,10p' "$0"; exit 2 ;;
esac
