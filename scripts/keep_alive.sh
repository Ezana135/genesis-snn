#!/bin/bash
set -u
ROOT=/Users/ezanakavuma/Desktop/Lab/genesis
cd "$ROOT" || exit 1
PY="$ROOT/.venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "missing venv python" >&2
  exit 1
fi
export PATH="$ROOT/.venv/bin:/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin"
export PYTHONUNBUFFERED=1
export GENESIS_STABLE=1
export GENESIS_NO_BROWSER=1
export GENESIS_FARM=0 GENESIS_DENSE=0 GENESIS_FIREHOSE=0
export GENESIS_MAX_UNITS=1024 GENESIS_STEPS_BURST=8 GENESIS_GROW_BURST=0
export GENESIS_FARM_FETCH=0 GENESIS_FARM_BLOCK=256
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
LOG=/tmp/genesis_keepalive.log
FARM_N=2
echo "$(date -Iseconds) keep_alive start pid=$$ mode=${1:-loop}" >> "$LOG"

start_ui() {
  if curl -s --max-time 2 -o /dev/null http://127.0.0.1:8765/; then
    return 0
  fi
  if pgrep -f 'genesis.py --state' >/dev/null; then
    echo "$(date -Iseconds) ui hung; replacing" >> "$LOG"
    pkill -f 'genesis.py --state' 2>/dev/null || true
    sleep 1
    for p in $(lsof -tiTCP:8765 -sTCP:LISTEN 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
    sleep 1
  fi
  echo "$(date -Iseconds) starting ui with $PY" >> "$LOG"
  nohup "$PY" -u "$ROOT/genesis.py" --state "$ROOT/data/state.npz" --port 8765 >> /tmp/genesis_crank.log 2>&1 &
  for _ in $(seq 1 50); do
    if curl -s --max-time 2 -o /dev/null http://127.0.0.1:8765/; then
      echo "$(date -Iseconds) ui up" >> "$LOG"
      return 0
    fi
    sleep 0.4
  done
  echo "$(date -Iseconds) ui failed" >> "$LOG"
  return 1
}

start_farm() {
  local i
  for i in 0 1; do
    if ! pgrep -f "farm_worker.py $i" >/dev/null; then
      nohup env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 GENESIS_FARM_BLOCK=256 GENESIS_FARM_FETCH=0 \
        "$PY" -u "$ROOT/scripts/farm_worker.py" "$i" >> "/tmp/genesis_farm_$i.log" 2>&1 &
    fi
  done
}

if [ "${1:-}" = "once" ]; then
  start_ui || exit 1
  start_farm
  while curl -s --max-time 2 -o /dev/null http://127.0.0.1:8765/; do
    start_farm
    sleep 8
  done
  echo "$(date -Iseconds) ui lost; exit for relaunch" >> "$LOG"
  exit 1
fi

while true; do
  start_ui
  start_farm
  sleep 8
done
