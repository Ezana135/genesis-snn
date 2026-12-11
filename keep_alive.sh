#!/bin/bash
set -u
ROOT="$HOME/Library/Application Support/Genesis"
cd "$ROOT" || exit 1
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || exit 1
export PATH="$ROOT/.venv/bin:/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin"
export PYTHONUNBUFFERED=1
# Ceiling 6144 (RAM). Development = turnover: prune weak mature units, grow new from activity.
# Newborns get maturation grace (GENESIS_MATURE_STEPS). No more +1/-1 fake churn.
export GENESIS_STABLE=0
export GENESIS_ALLOW_GROW=1
export GENESIS_NO_BROWSER=1
export GENESIS_NURSERY=1
# DENSE=1 = gentler prune cadence (still live; not frozen).
export GENESIS_FARM=0 GENESIS_DENSE=1
export GENESIS_FIREHOSE=1 GENESIS_OPEN_WEB=1 GENESIS_SELF_RESEARCH=1
export GENESIS_WORLD_SIGHT=1
export GENESIS_SIGHT_EVERY=90
export GENESIS_SIGHT_FRAMES=4
export GENESIS_SIGHT_CLIP_BYTES=2000000
export GENESIS_SIGHT_MIN_FREE_MB=70
export GENESIS_FIREHOSE_BATCHES=1 GENESIS_FIREHOSE_BATCH_SIZE=1
export GENESIS_ARTICLE_TOKENS=800
export GENESIS_WEB_RESULTS=4 GENESIS_WEB_IMAGES=1
export GENESIS_MAX_UNITS=6144
export GENESIS_PRUNE_DIV=32
export GENESIS_STEPS_BURST=8
export GENESIS_GROW_BURST=32
export GENESIS_TURN_BURST=32
export GENESIS_TURN_EVERY=1
export GENESIS_MATURE_STEPS=48
export GENESIS_FAST_GRAPH=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
LOG=/tmp/genesis_keepalive.log
echo "$(date -Iseconds) keep_alive forever max=${GENESIS_MAX_UNITS:-?} grow=inside-ceiling nursery=${GENESIS_NURSERY:-0}" >> "$LOG"
start_ui() {
  if curl -s --max-time 3 -o /dev/null http://127.0.0.1:8765/; then return 0; fi
  # Serialize starts — overlapping keep_alive + watcher caused Errno 48 on :8765.
  LOCKDIR=/tmp/genesis_ui_start.lockdir
  if ! mkdir "$LOCKDIR" 2>/dev/null; then
    # Another starter is working; wait for HTTP instead of double-binding.
    for _ in $(seq 1 40); do
      curl -s --max-time 2 -o /dev/null http://127.0.0.1:8765/ && return 0
      sleep 0.5
    done
    return 1
  fi
  trap 'rmdir "$LOCKDIR" 2>/dev/null || true' RETURN
  pkill -f 'genesis.py --state' 2>/dev/null || true
  sleep 1
  for p in $(lsof -tiTCP:8765 -sTCP:LISTEN 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
  # Wait until the port is actually free before bind.
  for _ in $(seq 1 30); do
    lsof -tiTCP:8765 -sTCP:LISTEN >/dev/null 2>&1 || break
    sleep 0.3
  done
  sleep 0.5
  nohup "$PY" -u "$ROOT/genesis.py" --state "$ROOT/data/state.npz" --port 8765 >> /tmp/genesis_crank.log 2>&1 &
  for _ in $(seq 1 60); do
    curl -s --max-time 2 -o /dev/null http://127.0.0.1:8765/ && return 0
    sleep 0.5
  done
  return 1
}
start_teacher() {
  pgrep -f 'teach_genesis.py' >/dev/null && return 0
  nohup "$PY" -u "$ROOT/scripts/teach_genesis.py" >> /tmp/genesis_teacher.log 2>&1 &
}
start_nursery() {
  # Standalone nursery optional; default teacher embeds Candidate C rounds
  # so /message is not contended by two feeders.
  [ "${GENESIS_NURSERY_STANDALONE:-0}" = "1" ] || return 0
  pgrep -f 'nursery_loop.py' >/dev/null && return 0
  nohup "$PY" -u "$ROOT/scripts/nursery_loop.py" >> /tmp/genesis_nursery.log 2>&1 &
}
if [ "${1:-}" = "once" ]; then
  start_ui || exit 1
  start_teacher
  start_nursery
  while curl -s --max-time 2 -o /dev/null http://127.0.0.1:8765/; do start_teacher; start_nursery; sleep 10; done
  exit 1
fi
while true; do start_ui; start_teacher; start_nursery; sleep 10; done
