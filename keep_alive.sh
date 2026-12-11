#!/bin/bash
# Thin wrapper — uses this repo's scripts/keep_alive.sh (never Application Support).
exec "$(cd "$(dirname "$0")" && pwd)/scripts/keep_alive.sh" "$@"
