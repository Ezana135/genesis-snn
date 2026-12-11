"""Local HTTP runtime. Operator-launched; no scheduler."""
from __future__ import annotations

import json
import os
import pathlib
import secrets
import threading
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .being import MAX_SESSION, Genesis
from .communication import handle_message
from .compute_farm import ComputeFarm
from .resources import measure
from .visual_feedback import run_saved_visual_feedback

ROOT = pathlib.Path(__file__).resolve().parents[2]
PERIOD = max(0.0, float(os.environ.get("GENESIS_TICK_MS", "0")) / 1000.0)
# Short lock bursts so firehose + HTTP interleave instead of starving under the RLock.
STEPS_PER_BURST = int(os.environ.get("GENESIS_STEPS_BURST", "32"))


def serve(core: Genesis, port: int = 8765) -> None:
    token = secrets.token_hex(20)
    stop = threading.Event()
    index_html = (ROOT / "public" / "index.html").read_text()
    farm = ComputeFarm(workers=int(os.environ.get("GENESIS_FARM_WORKERS", "0") or 0) or None)
    core._compute_farm = farm  # type: ignore[attr-defined]
    probe_report = core.path.with_name("visual_feedback_last.json")
    probe_lock = threading.Lock()
    probe_error = None

    def run_visual_probe() -> None:
        nonlocal probe_error
        try:
            run_saved_visual_feedback(core.path, probe_report)
        except Exception as exc:
            probe_error = "The visual feedback trial could not finish. See the Genesis server log."
            print(f"VISUAL FEEDBACK ERROR: {exc}", flush=True)
        finally:
            probe_lock.release()

    def develop() -> None:
        try:
            with core.lock:
                core.language.autonomous = True
                core.error = None
                # Firehose first — founder wants open Wikipedia, not curated primers hogging absorb.
                if os.environ.get("GENESIS_FIREHOSE", "1") != "0":
                    core.start_wikipedia_firehose()
                # Self-research: Genesis looks things up itself (Wikipedia/DDG/Gutenberg/local).
                if os.environ.get("GENESIS_SELF_RESEARCH", "1") != "0":
                    core.start_self_research()
                    core.enqueue_curiosity_research()
                # Continuous open-world video sight (Commons/Archive frames → sense sector).
                if os.environ.get("GENESIS_WORLD_SIGHT", "1") != "0":
                    info = core.start_world_sight()
                    print(f"WORLD_SIGHT {info}", flush=True)
                # Optional in-process farm. Prefer external farm_worker.py (watchdog) so UI can't OOM.
                if os.environ.get("GENESIS_FARM", "0") == "1":
                    info = farm.start()
                    print(f"COMPUTE FARM workers={info.get('workers')}", flush=True)
                core.maybe_autonomous_learn()
                core.maybe_speak()
                core.refresh_status_cache()
                # Defer heavy graph snapshot — building it at boot jetsam-kills under RAM pressure.
                # Develop loop must warm/refresh the cache later or /graph stays "0 units" forever
                # while the firehose holds the lock and HTTP only gets the empty busy stub.
            gc_every = 64
            graph_every = int(os.environ.get("GENESIS_GRAPH_EVERY", "128"))
            while not stop.is_set() and core.session_steps < MAX_SESSION:
                try:
                    # Founder waiting on /message — skip firehose/heavy work, but still
                    # let one cheap tick + in-place turnover through so structure keeps moving.
                    msg_wait = int(getattr(core, "_msg_wait", 0) or 0) > 0
                    if msg_wait:
                        with core.lock:
                            try:
                                core.tick(grow=False)
                                if len(core.x) >= int(os.environ.get("GENESIS_MAX_UNITS", "6144")) - 8:
                                    core.maybe_turnover(force=True)
                            except MemoryError:
                                print("TURNOVER MemoryError during msg_wait tick", flush=True)
                            except Exception:
                                pass
                        stop.wait(0.05)
                        continue
                    # Stable mode: skip inbox absorb (farm still burns CPU in other processes).
                    if os.environ.get("GENESIS_STABLE", "1") != "1":
                        farm.drain_into(core, max_items=1)
                    burst = min(STEPS_PER_BURST, MAX_SESSION - core.session_steps)
                    with core.lock:
                        # Re-check under lock in case a message arrived mid-lap.
                        if int(getattr(core, "_msg_wait", 0) or 0) > 0:
                            burst = 0
                        for _ in range(burst):
                            if int(getattr(core, "_msg_wait", 0) or 0) > 0:
                                break
                            # grow=False: turnover/W-realloc must not run inside this burst
                            # or /message waits 10–20s behind a matrix copy.
                            core.tick(grow=False)
                            if core.session_steps >= MAX_SESSION:
                                break
                        if burst and os.environ.get("GENESIS_DENSE", "0") == "1":
                            for _ in range(int(os.environ.get("GENESIS_DENSE_BURST", "2"))):
                                if int(getattr(core, "_msg_wait", 0) or 0) > 0:
                                    break
                                core.dense_pressure()
                        if burst:
                            core.refresh_status_cache()
                            # Always patch live spike flags on the cached map (cheap) so
                            # "Firing now" changes every burst instead of every heavy rebuild.
                            try:
                                core.refresh_graph_spike_flags()
                            except Exception:
                                pass
                        need_graph = burst and (
                            core._graph_cache is None
                            or (graph_every > 0 and core.steps % graph_every < STEPS_PER_BURST)
                        )
                        if need_graph and int(getattr(core, "_msg_wait", 0) or 0) == 0:
                            try:
                                import psutil

                                avail = psutil.virtual_memory().available
                            except Exception:
                                avail = 2 * 1024 * 1024 * 1024
                            # Cheap enough under lock when RAM isn't critical; empty cache
                            # is worse UX than a slightly slower absorb tick.
                            if avail > 500 * 1024 * 1024 or core._graph_cache is None:
                                try:
                                    core.refresh_graph_cache(max_edges=800)
                                except Exception as ge:
                                    print(f"GRAPH CACHE: {ge}", flush=True)
                        # Flush deferred saves from /message (compressed W+A is too slow
                        # to run under the chat lock). Prefer available RAM; still flush
                        # dirty founder imprints eventually even under pressure.
                        dirty = bool(getattr(core, "_save_needed", False))
                        due = burst and core.steps % 4096 < STEPS_PER_BURST
                        if dirty or due:
                            try:
                                import psutil

                                avail = psutil.virtual_memory().available
                            except Exception:
                                avail = 2 * 1024 * 1024 * 1024
                            # Dirty founder imprints: save when >600MB free; periodic: >1.2GB.
                            need = 600 * 1024 * 1024 if dirty else 1200 * 1024 * 1024
                            if avail > need and int(getattr(core, "_msg_wait", 0) or 0) == 0:
                                try:
                                    core.save()
                                    core._save_needed = False
                                except Exception:
                                    pass
                    # Continuous turnover window — cadence = GENESIS_TURN_EVERY (no 64 floor).
                    if (
                        burst
                        and int(getattr(core, "_msg_wait", 0) or 0) == 0
                        and core.steps % max(1, int(os.environ.get("GENESIS_TURN_EVERY", "1")))
                        < max(1, STEPS_PER_BURST)
                    ):
                        with core.lock:
                            if int(getattr(core, "_msg_wait", 0) or 0) == 0:
                                try:
                                    core.maybe_turnover(force=True)
                                except MemoryError:
                                    print("TURNOVER MemoryError — skipped this burst", flush=True)
                    if burst and core.session_steps % gc_every < STEPS_PER_BURST:
                        import gc

                        gc.collect()
                    if burst and core.session_steps % 128 < STEPS_PER_BURST:
                        print(
                            f"HB step={core.steps} units={len(core.x)} tok={core.language.tokens_seen} "
                            f"farm={farm.stats.get('ingested', 0)} status={core.language.status_msg!r}",
                            flush=True,
                        )
                except MemoryError as e:
                    print("DEVELOP MEM:", e, flush=True)
                    import gc

                    gc.collect()
                    stop.wait(1.0)
                    continue
                stop.wait(0.02 if PERIOD <= 0 else PERIOD)
        except Exception as e:
            import traceback

            core.error = str(e)
            print("DEVELOP CRASH:", e, flush=True)
            traceback.print_exc()
        finally:
            farm.stop()
            try:
                with core.lock:
                    core.save()
            except Exception as e:
                print("SAVE CRASH:", e, flush=True)

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, d, status=200):
            b = json.dumps(d).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)
            if path == "/":
                # Always re-read so Live/UI edits show without a process restart.
                try:
                    html = (ROOT / "public" / "index.html").read_text()
                except OSError:
                    html = index_html
                b = html.replace("__TOKEN__", token).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(b)
            elif path == "/visual-feedback":
                try:
                    result = json.loads(probe_report.read_text())
                except FileNotFoundError:
                    result = None
                self.send_json({"running": probe_lock.locked(), "error": probe_error, "result": result})
            elif path == "/state":
                # Prefer cached snapshot so UI never waits on a long absorb/grow.
                got = core.lock.acquire(timeout=0.15)
                try:
                    if got:
                        self.send_json(core.refresh_status_cache())
                    elif core._status_cache is not None:
                        self.send_json(core._status_cache)
                    else:
                        self.send_json({"busy": True, "note": "core locked; retry"})
                finally:
                    if got:
                        core.lock.release()
            elif path == "/graph":
                selected = qs.get("selected", [None])[0]
                sel = int(selected) if selected not in (None, "", "null") else None
                max_edges = int(qs.get("max_edges", ["2500"])[0])
                # Default map: prefer a recent cache so HTTP never blanks the canvas
                # and never stalls the develop loop on O(n²) edge ranking.
                if sel is None and core._graph_cache is not None:
                    age = abs(int(getattr(core, "steps", 0)) - int(core._graph_cache_step or 0))
                    if age < 256:
                        self.send_json(core._graph_cache)
                        return
                # Cold cache needs a longer wait — 0.2s always loses to firehose and
                # left the UI stuck on "0 units" after every restart.
                wait = 2.5 if core._graph_cache is None else 0.35
                got = core.lock.acquire(timeout=wait)
                try:
                    if got:
                        if sel is None:
                            snap = core.refresh_graph_cache(max_edges=max_edges)
                        else:
                            snap = core.graph_snapshot(max_edges=max_edges, selected=sel)
                        self.send_json(snap)
                    elif core._graph_cache is not None:
                        cached = dict(core._graph_cache)
                        cached["busy"] = True
                        cached["note"] = (
                            "cached graph; core locked"
                            if sel is None
                            else "cached graph; selected view unavailable while locked"
                        )
                        self.send_json(cached)
                    else:
                        # Still cold — surface live unit count so the panel isn't a hard zero lie.
                        try:
                            n = len(core.x)
                        except Exception:
                            n = int((core._status_cache or {}).get("units") or 0)
                        from .being import MAX_UNITS as _MU

                        self.send_json(
                            {
                                "busy": True,
                                "units": n,
                                "max_units": int(_MU),
                                "nodes": [],
                                "edges": [],
                                "growth_events": len(getattr(core, "growth", []) or []),
                                "prune_events": len(getattr(core, "prune_events", []) or []),
                                "unit_history": list(getattr(core, "unit_history", []) or [])[-50:],
                                "note": "graph warming up — units exist; map building",
                            }
                        )
                finally:
                    if got:
                        core.lock.release()
            elif path == "/resources":
                self.send_json(measure(os.getpid()))
            elif path.startswith("/web/") or path.startswith("/scenes/"):
                if path.startswith("/web/"):
                    rel = path[len("/web/") :]
                    fp = (ROOT / "public" / "web" / rel).resolve()
                    root_static = (ROOT / "public" / "web").resolve()
                else:
                    rel = path[len("/scenes/") :]
                    fp = (ROOT / "public" / "scenes" / rel).resolve()
                    root_static = (ROOT / "public" / "scenes").resolve()
                if not str(fp).startswith(str(root_static)) or not fp.is_file():
                    self.send_error(404)
                    return
                data = fp.read_bytes()
                suf = fp.suffix.lower()
                ctype = {
                    ".jpg": "image/jpeg",
                    ".jpeg": "image/jpeg",
                    ".png": "image/png",
                    ".webp": "image/webp",
                    ".gif": "image/gif",
                    ".json": "application/json",
                    ".txt": "text/plain; charset=utf-8",
                }.get(suf, "application/octet-stream")
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_error(404)

        def do_POST(self):
            nonlocal probe_error
            if self.path == "/visual-feedback" and self.headers.get("X-Genesis-Token") == token:
                if not probe_lock.acquire(blocking=False):
                    self.send_json({"running": True, "error": "A trial is already running."}, 409)
                    return
                if not core.path.is_file():
                    probe_lock.release()
                    self.send_json({"error": "Waiting for Genesis to save its first checkpoint."}, 409)
                    return
                probe_error = None
                worker = threading.Thread(target=run_visual_probe, daemon=True)
                try:
                    worker.start()
                except RuntimeError:
                    probe_lock.release()
                    self.send_json({"error": "Genesis could not start the trial."}, 503)
                    return
                self.send_json({"running": True}, 202)
                return
            if self.path != "/message" or self.headers.get("X-Genesis-Token") != token:
                self.send_error(403)
                return
            try:
                import time as _time

                n = int(self.headers.get("Content-Length", 0))
                assert 0 < n <= 200000
                text = json.loads(self.rfile.read(n))["message"]
                assert isinstance(text, str) and len(text) <= 50000
                from .communication import _with_activity

                # Founder chat jumps the queue. Teacher TEACHING dumps do not — they were
                # starving Send by holding /message + absorb for tens of seconds.
                founder = not text.startswith("TEACHING")
                got = False
                # Both founder and teacher raise _msg_wait so firehose/self-research
                # yield the lock instead of 503-spamming the teacher forever.
                core._msg_wait = int(getattr(core, "_msg_wait", 0) or 0) + 1
                try:
                    deadline = _time.time() + (25.0 if founder else 12.0)
                    while _time.time() < deadline:
                        got = core.lock.acquire(timeout=0.2)
                        if got:
                            break
                    if not got:
                        self.send_json(
                            {
                                "error": "Core busy absorbing — try Send again in a second.",
                                "busy": True,
                            },
                            503,
                        )
                        return
                    try:
                        self.send_json(_with_activity(core, handle_message(core, text)))
                    finally:
                        core.lock.release()
                finally:
                    core._msg_wait = max(0, int(getattr(core, "_msg_wait", 0) or 0) - 1)
            except Exception as e:
                self.send_json({"error": str(e)}, 400)

        def log_message(self, *args):
            pass

    # Allow large concurrent graph/state while firehose runs
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    worker = threading.Thread(target=develop, daemon=True)
    worker.start()
    print(f"Genesis is developing locally at http://127.0.0.1:{port}", flush=True)
    print(f"GENESIS_TOKEN={token}", flush=True)
    print(
        f"COMPUTE max_units={os.environ.get('GENESIS_MAX_UNITS')} burst={STEPS_PER_BURST} "
        f"tick_ms={os.environ.get('GENESIS_TICK_MS')} blas_threads={os.environ.get('OPENBLAS_NUM_THREADS')} "
        f"dense={os.environ.get('GENESIS_DENSE')} farm={os.environ.get('GENESIS_FARM_WORKERS')} "
        f"firehose={os.environ.get('GENESIS_FIREHOSE')}",
        flush=True,
    )
    if not os.getenv("GENESIS_NO_BROWSER"):
        webbrowser.open(f"http://127.0.0.1:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        core._firehose_on = False  # type: ignore[attr-defined]
        worker.join(timeout=5)
        server.server_close()
