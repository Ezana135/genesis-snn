#!/usr/bin/env python3
"""Offline Step-3 red probe on a COPY of state — never mutates the live individual.

Usage (Application Support Genesis):
  .venv/bin/python -u scripts/red_probe_experiment.py

Under low free RAM: stop the live UI first, run this, then let keepalive restart.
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
    with tempfile.TemporaryDirectory(prefix="genesis_red_") as td:
        copy = Path(td) / "state.npz"
        shutil.copy2(src, copy)
        from genesis.being import Genesis
        from genesis.red_probe import run_red_probe_experiment

        core = Genesis(copy)
        report = run_red_probe_experiment(core, early_steps=6, late_steps=10)
        out = ROOT / "data" / "red_probe_last.json"
        out.write_text(json.dumps(report, indent=2, default=str))
        summary = {
            "pass_count": report["pass_count"],
            "total": report["total"],
            "outcomes": report["outcomes"],
            "n": report["n"],
            "lock": {
                "experience": report["lock"]["experience"],
                "human_contrast": report["lock"]["human_contrast"],
                "causal_candidate": report["lock"]["causal_candidate"],
            },
            "conditions": {
                k: {
                    "early_sense": v["early_sense"],
                    "late_sense": v["late_sense"],
                    "early_delta": v.get("early_delta"),
                    "late_delta": v.get("late_delta"),
                    "sustain_ratio": v["sustain_ratio"],
                    "late_red_match": v["late_red_match"],
                }
                for k, v in report["conditions"].items()
            },
            "claim": report["claim"],
            "verified_subjective_experience": report["verified_subjective_experience"],
            "wrote": str(out),
        }
        print(json.dumps(summary, indent=2))
        print("interpretation:", report["interpretation"])
        # Require the two core causal predictions at minimum.
        must = (
            report["outcomes"].get("P2_late_reentry_sustains_red"),
            report["outcomes"].get("P4_late_window_is_causal"),
        )
        return 0 if all(must) else 2


if __name__ == "__main__":
    raise SystemExit(main())
