#!/usr/bin/env python3
"""Offline Mechanism Lab experiment on a COPY of state — never mutates the live individual.

Usage (Application Support Genesis):
  .venv/bin/python -u scripts/mechanism_experiment.py
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    src = ROOT / "data" / "state.npz"
    if not src.exists():
        print("no state.npz", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory(prefix="genesis_mech_") as td:
        copy = Path(td) / "state.npz"
        shutil.copy2(src, copy)
        from genesis.being import Genesis
        from genesis.mechanism import run_controlled_experiment

        core = Genesis(copy)
        # Keep experiment bounded on this Mac.
        report = run_controlled_experiment(core, settle=16, pci_steps=6)
        out = ROOT / "data" / "mechanism_experiment_last.json"
        out.write_text(json.dumps(report, indent=2, default=str))
        print(json.dumps({
            "pass_count": report["pass_count"],
            "total": report["total"],
            "outcomes": report["outcomes"],
            "n": report["n"],
            "claim": report["claim"],
            "wrote": str(out),
        }, indent=2))
        print("interpretation:", report["interpretation"])
        return 0 if report["pass_count"] >= 2 else 2


if __name__ == "__main__":
    raise SystemExit(main())
