#!/usr/bin/env python3
"""Run the visual feedback experiment on a saved Genesis checkpoint."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=ROOT / "data" / "state.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "visual_feedback_last.json")
    parser.add_argument("--sparse-only", action="store_true")
    parser.add_argument("--voltage-pulse", action="store_true")
    args = parser.parse_args()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    os.environ["GENESIS_DENSE"] = "0" if args.sparse_only else "1"

    from genesis.visual_feedback import run_saved_visual_feedback

    report = run_saved_visual_feedback(args.state, args.output, voltage_pulse=args.voltage_pulse)

    print(json.dumps({
        "step": report["step"],
        "units": report["units"],
        "verdict": report["verdict"],
        "phases": [{"offset": p["offset"], **p["checks"]} for p in report["phases"]],
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
