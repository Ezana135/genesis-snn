#!/bin/bash
# Optional keep-alive for the local Genesis SNN demo.
# Not a LaunchAgent — start explicitly from this repository.

set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PY" ]]; then PY=python3; fi
PORT="${PORT:-8765}"
STATE="${STATE:-$ROOT/data/state.npz}"
LOG="${LOG:-/tmp/genesis_snn.log}"

export GENESIS_ARTICLE_TOKENS="${GENESIS_ARTICLE_TOKENS:-800}"
export GENESIS_FARM="${GENESIS_FARM:-0}"
export GENESIS_FIREHOSE="${GENESIS_FIREHOSE:-0}"

cd "$ROOT" || exit 1
mkdir -p "$ROOT/data"
nohup "$PY" -u "$ROOT/genesis.py" --state "$STATE" --port "$PORT" >> "$LOG" 2>&1 &
echo "started pid=$! port=$PORT state=$STATE log=$LOG"
