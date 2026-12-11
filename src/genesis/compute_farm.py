"""Subprocess compute farm — one OS process per core (macOS BLAS is ~1 core each)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
INBOX = ROOT / "data" / "farm_inbox"
WORKER = ROOT / "scripts" / "farm_worker.py"


class ComputeFarm:
    def __init__(self, workers: int | None = None):
        ncpu = int(os.cpu_count() or 8)
        self.n = int(workers if workers is not None else max(2, ncpu - 1))
        self.procs: list[subprocess.Popen] = []
        self.stats = {"ingested": 0, "last_titles": []}

    def start(self) -> dict[str, Any]:
        if self.procs:
            return {"ok": True, "already": True, "workers": len(self.procs)}
        INBOX.mkdir(parents=True, exist_ok=True)
        # Clear stale inbox
        for p in INBOX.glob("*.json"):
            try:
                p.unlink()
            except OSError:
                pass
        env = os.environ.copy()
        env["GENESIS_FARM_BLOCK"] = env.get("GENESIS_FARM_BLOCK", "2048")
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        for i in range(self.n):
            log = open(f"/tmp/genesis_farm_{i}.log", "a")
            p = subprocess.Popen(
                [sys.executable, str(WORKER), str(i)],
                cwd=str(ROOT),
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self.procs.append(p)
        return {"ok": True, "workers": self.n, "pids": [p.pid for p in self.procs]}

    def stop(self) -> None:
        for p in self.procs:
            try:
                p.terminate()
            except Exception:
                pass
        t0 = time.time()
        while time.time() - t0 < 2:
            if all(p.poll() is not None for p in self.procs):
                break
            time.sleep(0.1)
        for p in self.procs:
            if p.poll() is None:
                try:
                    p.kill()
                except Exception:
                    pass
        self.procs = []

    def drain_into(self, core: Any, max_items: int = 1) -> int:
        from genesis.language import tokenize as _tok

        # Drop stale backlog so absorb cannot OOM the UI process.
        all_files = sorted(INBOX.glob("*.json"), key=lambda p: p.stat().st_mtime)
        if len(all_files) > 12:
            for stale in all_files[:-12]:
                try:
                    stale.unlink()
                except OSError:
                    pass
            all_files = all_files[-12:]
        files = all_files[: max(1, max_items)]
        n = 0
        # Skip absorb when the machine is near jetsam.
        try:
            import psutil

            avail_mb = psutil.virtual_memory().available / (1024 * 1024)
        except Exception:
            avail_mb = 2048.0
        for path in files:
            try:
                item = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                try:
                    path.unlink()
                except OSError:
                    pass
                continue
            try:
                path.unlink()
            except OSError:
                pass
            if avail_mb < 900:
                # Keep farm burning CPU, but do not enlarge core matrices under pressure.
                continue
            title = item.get("title") or "?"
            text = item.get("text") or ""
            if not text:
                continue
            # Smaller absorb packets — less lock hold, less grow pressure.
            toks = _tok(text)[:1200]
            prev = None
            chunk = 48
            for i in range(0, len(toks), chunk):
                piece = toks[i : i + chunk]
                with core.lock:
                    prev = core.absorb_token_chunk(piece, domain="wikipedia", prev=prev)
                    core.language.status_msg = (
                        f"farm {title} {min(i + chunk, len(toks))}/{len(toks)}"
                    )
            with core.lock:
                core.language.visited[f"wiki:{title[:80]}"] = (
                    core.language.visited.get(f"wiki:{title[:80]}", 0) + len(toks)
                )
                core.learnings.append(
                    dict(
                        step=core.steps,
                        kind="wikipedia",
                        plain=f"Ingested Wikipedia: {title} ({len(toks)} tokens)",
                    )
                )
                core.learnings = core.learnings[-80:]
                core.event("wikipedia", title=title, tokens=len(toks))
                # Never force-grow on every article — W realloc is the jetsam trigger.
                if avail_mb > 1800 and self.stats.get("ingested", 0) % 4 == 0:
                    core.maybe_grow(force=False)
                self.stats["ingested"] += 1
                titles = self.stats["last_titles"]
                titles.append(title)
                self.stats["last_titles"] = titles[-12:]
            n += 1
        # Reap dead workers
        alive = []
        for p in self.procs:
            if p.poll() is None:
                alive.append(p)
        self.procs = alive
        return n
