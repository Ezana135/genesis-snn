#!/bin/bash
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
. .venv/bin/activate
python -c 'import numpy' >/dev/null 2>&1 || python -m pip install numpy

# Sparse-spike Genesis — no LLM speech layer.
export GENESIS_MAX_SESSION="${GENESIS_MAX_SESSION:-100000}"
unset GENESIS_OLLAMA_MODEL

exec python genesis.py "$@"
