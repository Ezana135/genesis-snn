#!/usr/bin/env python3
"""One-core farm worker: ALWAYS burning matmuls; wiki fetch on a side thread."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
INBOX = ROOT / "data" / "farm_inbox"
INBOX.mkdir(parents=True, exist_ok=True)

import numpy as np


def fetcher(wid: int) -> None:
    from genesis.wiki_firehose import fetch_random_wikipedia, tokenize

    articles = 0
    while True:
        # Don't flood inbox — UI absorb under backlog is what jetsam-kills Genesis.
        pending = len(list(INBOX.glob("*.json")))
        if pending > 10:
            time.sleep(4.0 + wid * 0.3)
            continue
        try:
            arts = fetch_random_wikipedia(batch=1, lang="en" if wid % 2 else "simple")
        except Exception as e:
            print(f"farm_worker {wid} fetch skip: {e}", flush=True)
            time.sleep(4.0 + wid * 0.2)
            continue
        for art in arts:
            text = art.get("text") or ""
            toks = tokenize(text)[:1200]
            if not toks:
                continue
            articles += 1
            path = INBOX / f"{wid}_{articles}_{int(time.time() * 1000)}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    {
                        "wid": wid,
                        "title": art.get("title"),
                        "text": text[:6000],
                        "tokens": len(toks),
                    }
                ),
                encoding="utf-8",
            )
            tmp.rename(path)
        time.sleep(5.0 + wid * 0.4)


def main() -> None:
    wid = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    block = int(os.environ.get("GENESIS_FARM_BLOCK", "512"))
    rng = np.random.default_rng(20_000 + wid)
    W = rng.normal(0, 0.05, size=(block, block)).astype(np.float32)
    x = rng.normal(0, 0.1, size=(block,)).astype(np.float32)
    fetch_on = os.environ.get("GENESIS_FARM_FETCH", "0") != "0"
    print(
        f"farm_worker {wid} block={block} pid={os.getpid()} BURNING fetch={int(fetch_on)}",
        flush=True,
    )
    if fetch_on:
        threading.Thread(target=fetcher, args=(wid,), daemon=True).start()
    # Forever: one core of dense assimilate pressure (compute without growing UI RAM).
    while True:
        x = np.tanh(W @ x)
        W += np.outer(x, x).astype(np.float32) * 1e-5
        W *= 0.99998


if __name__ == "__main__":
    main()
