#!/usr/bin/env bash
# Run the SAME three-process topology as docker-compose.yml without Docker:
#   worker-a on 127.0.0.1:8001 (WORKER_SIDE=A, built-in NumPy samples)
#   worker-b on 127.0.0.1:8002 (WORKER_SIDE=B)
#   api      on 127.0.0.1:8000 (WORKER_MODE=http -> the two workers)
#
# Use PYTHON=/path/to/venv/bin/python if dependencies live in a virtualenv.
# Logs go to /tmp/reg-train-logs/.  Ctrl-C stops all three processes.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python3}"
LOG_DIR="${LOG_DIR:-/tmp/reg-train-logs}"
mkdir -p "$LOG_DIR"
cd "$ROOT"

if ! "$PY" -c "import fastapi, uvicorn, numpy" 2>/dev/null; then
  echo "Missing dependencies for $PY. Install with:  $PY -m pip install -r requirements.txt"
  exit 1
fi

PIDS=()
cleanup() {
  echo
  echo "Stopping local topology..."
  for pid in "${PIDS[@]:-}"; do
    [ -n "$pid" ] && kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "Starting worker A on http://127.0.0.1:8001 ..."
WORKER_SIDE=A "$PY" -m uvicorn app.worker_main:app --host 127.0.0.1 --port 8001 \
  >"$LOG_DIR/worker-a.log" 2>&1 &
PIDS+=("$!")

echo "Starting worker B on http://127.0.0.1:8002 ..."
WORKER_SIDE=B "$PY" -m uvicorn app.worker_main:app --host 127.0.0.1 --port 8002 \
  >"$LOG_DIR/worker-b.log" 2>&1 &
PIDS+=("$!")

echo "Starting API on http://127.0.0.1:8000 ..."
WORKER_MODE=http \
  WORKER_A_URL=http://127.0.0.1:8001 \
  WORKER_B_URL=http://127.0.0.1:8002 \
  "$PY" -m uvicorn app.api_main:app --host 127.0.0.1 --port 8000 \
  >"$LOG_DIR/api.log" 2>&1 &
PIDS+=("$!")

# Wait for the API health endpoint (uvicorn startup is quick).
for _ in $(seq 1 60); do
  if curl -fsS "http://127.0.0.1:8000/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

if ! curl -fsS "http://127.0.0.1:8000/health" >/dev/null 2>&1; then
  echo "API did not become healthy; last api log:"
  tail -40 "$LOG_DIR/api.log" || true
  exit 1
fi

cat <<EOF

Topology is up:
  API + dashboard : http://127.0.0.1:8000/   (dashboard at /ui/)
  worker A health : http://127.0.0.1:8001/health
  worker B health : http://127.0.0.1:8002/health
  logs            : $LOG_DIR/{api,worker-a,worker-b}.log

Try:
  curl -s http://127.0.0.1:8000/api/sweep -X POST -H 'Content-Type: application/json' -d '{}'
  ./examples/requests.sh
Press Ctrl-C to stop all processes.
EOF

wait
