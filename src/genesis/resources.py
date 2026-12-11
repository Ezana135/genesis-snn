"""Process resource meter for the Genesis runtime + farm/teacher family."""
from __future__ import annotations

import os
import subprocess
import threading
import time
from typing import Any

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore


_FAMILY = ("genesis.py", "farm_worker.py", "teach_genesis.py")
_MEASURE_LOCK = threading.Lock()


def _gpu_mac() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            ["system_profiler", "SPDisplaysDataType", "-json"],
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
        import json

        data = json.loads(out.decode())
        gpus = []
        for g in data.get("SPDisplaysDataType") or []:
            gpus.append(
                dict(
                    name=g.get("sppci_model") or g.get("_name") or "GPU",
                    vram=g.get("spdisplays_vram") or g.get("spdisplays_vram_shared") or "?",
                )
            )
        return dict(available=True, devices=gpus, note="Mac display GPUs — Genesis core runs on CPU")
    except Exception as e:
        return dict(available=False, error=str(e))


def _cmdline(proc: "psutil.Process") -> str:
    try:
        return " ".join(proc.cmdline() or [])
    except (psutil.Error, OSError):
        return ""


def _is_genesis_family(proc: "psutil.Process") -> bool:
    try:
        name = (proc.name() or "").lower()
        cmd = _cmdline(proc).lower()
        if any(tag in name for tag in ("farm_worker", "teach_genesis", "genesis.py")):
            return True
        return any(tag in cmd for tag in _FAMILY)
    except (psutil.Error, OSError):
        return False


def measure(pid: int | None = None) -> dict[str, Any]:
    """Aggregate CPU/RAM for the UI process + every farm_worker / teacher sibling."""
    pid = pid or os.getpid()
    if psutil is None:
        return dict(ok=False, error="psutil missing", pid=pid)
    # Serialize sampling — concurrent /resources polls steal each other's primed reads.
    with _MEASURE_LOCK:
        try:
            ncpu = max(1, int(psutil.cpu_count(logical=True) or 1))
            vm = psutil.virtual_memory()
            psutil.cpu_percent(interval=None)

            members: list[dict[str, Any]] = []
            seen: set[int] = set()
            candidates: list[psutil.Process] = []
            try:
                candidates.append(psutil.Process(pid))
            except psutil.Error:
                pass
            for proc in psutil.process_iter(["pid", "name"]):
                try:
                    if proc.pid in seen:
                        continue
                    if proc.pid == pid or _is_genesis_family(proc):
                        candidates.append(proc)
                except (psutil.Error, OSError):
                    continue

            primed: list[psutil.Process] = []
            for proc in candidates:
                try:
                    if proc.pid in seen:
                        continue
                    seen.add(proc.pid)
                    proc.cpu_percent(interval=None)
                    primed.append(proc)
                except (psutil.Error, OSError):
                    continue
            time.sleep(0.12)
            cpu_sys = float(psutil.cpu_percent(interval=None))

            total_cpu = 0.0
            total_rss = 0
            total_threads = 0
            farm_n = 0
            teacher_n = 0
            ui_n = 0
            for proc in primed:
                try:
                    with proc.oneshot():
                        cpu = float(proc.cpu_percent(interval=None))
                        mem = proc.memory_info()
                        thr = int(proc.num_threads())
                    cmd = _cmdline(proc)
                    role = "other"
                    low = cmd.lower()
                    if "farm_worker.py" in low:
                        role = "farm"
                        farm_n += 1
                    elif "teach_genesis.py" in low:
                        role = "teacher"
                        teacher_n += 1
                    elif "genesis.py" in low or proc.pid == pid:
                        role = "ui"
                        ui_n += 1
                    total_cpu += cpu
                    total_rss += int(mem.rss)
                    total_threads += thr
                    members.append(
                        dict(
                            pid=proc.pid,
                            role=role,
                            cpu_percent=round(cpu, 1),
                            ram_mb=round(mem.rss / (1024 * 1024), 2),
                            threads=thr,
                        )
                    )
                except (psutil.Error, OSError):
                    continue

            # psutil process cpu_percent is per-core (100% ≈ one logical core fully busy).
            machine_share = round(100.0 * total_cpu / (100.0 * ncpu), 1)
            ram_mb = round(total_rss / (1024 * 1024), 2)
            return dict(
                ok=True,
                pid=pid,
                ncpu=ncpu,
                process=dict(
                    # Back-compat fields: now mean the whole Genesis family.
                    cpu_percent=round(total_cpu, 1),
                    cpu_machine_percent=machine_share,
                    threads=total_threads,
                    ram_mb=ram_mb,
                    ram_percent=round(100.0 * total_rss / max(vm.total, 1), 3),
                    processes=len(members),
                    farm_workers=farm_n,
                    teachers=teacher_n,
                    ui_processes=ui_n,
                ),
                members=members,
                system=dict(
                    cpu_percent=cpu_sys,
                    ram_used_mb=round(vm.used / (1024 * 1024), 1),
                    ram_total_mb=round(vm.total / (1024 * 1024), 1),
                    ram_percent=vm.percent,
                ),
                gpu=_gpu_mac(),
                note="Genesis sparse-spike core is CPU-bound; meters sum UI + farm_worker + teacher processes",
            )
        except Exception as e:
            return dict(ok=False, error=str(e), pid=pid)
