#!/usr/bin/env python3
"""Production entry point for the integrated Genesis application."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

# Main process stays lighter so the UI does not get jetsam-killed.
# Farm workers (separate processes) are what fill Activity Monitor / drop Idle %.
# Keep UI BLAS light; farm workers (separate processes) own the heavy cores.
_n = str(min(2, int(os.cpu_count() or 2)))
os.environ["OPENBLAS_NUM_THREADS"] = os.environ.get("OPENBLAS_NUM_THREADS", _n)
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", _n)
os.environ["MKL_NUM_THREADS"] = os.environ.get("MKL_NUM_THREADS", _n)
os.environ["NUMEXPR_NUM_THREADS"] = os.environ.get("NUMEXPR_NUM_THREADS", _n)
os.environ["VECLIB_MAXIMUM_THREADS"] = os.environ.get("VECLIB_MAXIMUM_THREADS", _n)
os.environ.setdefault("GENESIS_MAX_UNITS", "6144")
os.environ.setdefault("GENESIS_MAX_SESSION", "50000000")
os.environ.setdefault("GENESIS_TICK_MS", "0")
os.environ.setdefault("GENESIS_STEPS_BURST", "12")
os.environ.setdefault("GENESIS_GROW_BURST", "32")
# In-process Wikipedia firehose was jetsam-killing the UI. Wiki arrives via farm inbox instead.
os.environ.setdefault("GENESIS_FIREHOSE", "0")
os.environ.setdefault("GENESIS_DENSE", "0")
os.environ.setdefault("GENESIS_FARM", "0")
os.environ.setdefault("GENESIS_FARM_WORKERS", "0")
os.environ.setdefault("GENESIS_FARM_BLOCK", "512")
os.environ.setdefault("GENESIS_ARTICLE_TOKENS", "1200")

from genesis import Genesis, serve  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Project Genesis local developmental runtime")
    ap.add_argument("--state", default=str(ROOT / "data" / "state.npz"))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--seed", type=int, default=20)
    args = ap.parse_args()
    core = Genesis(args.state, seed=args.seed)
    serve(core, port=args.port)


if __name__ == "__main__":
    main()
