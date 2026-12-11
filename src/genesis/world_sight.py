"""Continuous open-world video sight — frames into the sense sector + word contingency.

No founder webcam. No LLM. No consciousness claim.
Prefer Wikimedia Commons / Internet Archive short clips; sample sparse keyframes
with ffmpeg; drive sense-sector units; absorb title/caption in the same window.
"""
from __future__ import annotations

import hashlib
import os
import pathlib
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from typing import Any

import numpy as np

from .mechanism import region_id
from .open_web import (
    WEB_DIR,
    IMG_DIR,
    _ensure_dirs,
    _headers,
    _throttle,
    download_image,
    commons_videos as _ow_commons_videos,
    archive_videos as _ow_archive_videos,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
SIGHT_LOG = ROOT / "data" / "world_sight_log.jsonl"

SENSE_SECTOR = 1
GRID_W = 16
GRID_H = 12
MAX_CLIP_BYTES = int(os.environ.get("GENESIS_SIGHT_CLIP_BYTES", str(2_000_000)))
DEFAULT_FRAMES = int(os.environ.get("GENESIS_SIGHT_FRAMES", "4"))
SIGHT_EVERY = float(os.environ.get("GENESIS_SIGHT_EVERY", "90"))
# Soft floor — macOS free pages swing; inactive RAM is often reclaimable.
MIN_FREE_MB = int(os.environ.get("GENESIS_SIGHT_MIN_FREE_MB", "70"))

WORLD_TOPICS = [
    "ocean waves",
    "forest trees",
    "city street",
    "rain falling",
    "wild animals",
    "blue sky clouds",
    "campfire flames",
    "busy market",
    "mountain landscape",
    "flowing river",
    "night city lights",
    "birds flying",
    "beach sand",
    "snow falling",
    "desert dunes",
    "waterfall",
]

# Direct Commons FilePath seeds (bypass search 429). Small open clips preferred.
# Special:FilePath redirects to the real upload.wikimedia.org object.
SEED_CLIPS: list[tuple[str, str, str]] = [
    # topic_key, title, Special:FilePath name
    ("ocean", "HoloGlobe Filling the Atlantic Ocean", "HoloGlobe-_Filling_the_Atlantic_Ocean_(SVS1303).webm"),
    ("ocean", "HoloGlobe Draining the Pacific Ocean", "HoloGlobe-_Draining_the_Pacific_Ocean_(SVS1301).webm"),
    ("ocean", "Changing island 240p", "Changing_island_gif_q10_240p.ogv"),
    ("rain", "Rain in Narni 2", "Rain_in_Narni_2.webm"),
    ("rain", "Freezing rain Shandong", "Freezing_rain_at_night_in_Shandong,_China_(20240220).webm"),
    ("rain", "Heavy rain Nanshan Shenzhen", "Heavy_rain_in_Nanshan_District,_Shenzhen_(20250424).webm"),
    ("forest", "Forest", "Forest_Hof_van_Sachsen.webm"),
    ("bird", "Birds", "Birds_in_flight.webm"),
    ("fire", "Campfire", "Campfire.webm"),
    ("snow", "Snow", "Snowfall.webm"),
    ("river", "River", "River.webm"),
    ("mountain", "Mountain", "Mountain.webm"),
    ("city", "City", "City_timelapse.webm"),
    ("sky", "Sky clouds", "Clouds_timelapse.webm"),
]


def _seed_url(filename: str) -> str:
    return (
        "https://commons.wikimedia.org/wiki/Special:FilePath/"
        + urllib.parse.quote(filename)
    )


def _seeds_for_topic(topic: str) -> list[dict[str, str]]:
    t = (topic or "").lower()
    out: list[dict[str, str]] = []
    for key, title, fname in SEED_CLIPS:
        if key in t or any(w in t for w in key.split()):
            out.append(
                dict(
                    title=title,
                    url=_seed_url(fname),
                    source="commons-seed",
                    thumb="",
                    text=f"Seed Commons video: {title}",
                )
            )
    # Always offer a couple generic seeds so the loop never starves on 429.
    if not out:
        for key, title, fname in SEED_CLIPS[:3]:
            out.append(
                dict(
                    title=title,
                    url=_seed_url(fname),
                    source="commons-seed",
                    thumb="",
                    text=f"Seed Commons video: {title}",
                )
            )
    return out


def _sense_indices(n: int) -> np.ndarray:
    return np.asarray([i for i in range(n) if region_id(i, n) == SENSE_SECTOR], dtype=np.int64)


def free_ram_mb() -> int:
    try:
        out = subprocess.check_output(["vm_stat"], text=True)
        for line in out.splitlines():
            if "Pages free" in line:
                n = int(line.split(":")[1].strip().rstrip("."))
                return int(n * 16384 / 1048576)
    except Exception:
        return -1
    return -1


def frame_drive(core: Any, frame_rgb: np.ndarray, intensity: float = 1.35) -> np.ndarray:
    """Map a small HxWx3 uint8/float frame onto sense-sector units (spatial RGB)."""
    n = len(core.x)
    drive = np.zeros(n, dtype=np.float32)
    sense = _sense_indices(n)
    if sense.size == 0:
        return drive
    img = np.asarray(frame_rgb, dtype=np.float32)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    if img.max() > 1.5:
        img = img / 255.0
    h, w = int(img.shape[0]), int(img.shape[1])
    if h < 1 or w < 1:
        return drive
    # Interleave R/G/B sub-bands across the sense sector, spatially ordered.
    n_cells = sense.size // 3
    if n_cells < 1:
        drive[sense] = float(intensity) * float(np.mean(img))
        return drive
    # Sample grid points across the image into n_cells slots.
    ys = np.linspace(0, h - 1, num=min(GRID_H, n_cells), dtype=np.int64)
    xs = np.linspace(0, w - 1, num=max(1, min(GRID_W, (n_cells + GRID_H - 1) // GRID_H)), dtype=np.int64)
    samples: list[tuple[float, float, float]] = []
    for y in ys:
        for x in xs:
            pix = img[int(y), int(x)]
            samples.append((float(pix[0]), float(pix[1]), float(pix[2])))
            if len(samples) >= n_cells:
                break
        if len(samples) >= n_cells:
            break
    while len(samples) < n_cells:
        samples.append(samples[-1] if samples else (0.0, 0.0, 0.0))
    for i in range(n_cells):
        r, g, b = samples[i]
        drive[sense[i * 3]] = intensity * r
        if i * 3 + 1 < sense.size:
            drive[sense[i * 3 + 1]] = intensity * g
        if i * 3 + 2 < sense.size:
            drive[sense[i * 3 + 2]] = intensity * b
    return np.clip(drive, -1.8, 1.8).astype(np.float32)


def _ffmpeg_bin() -> str:
    for p in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "ffmpeg"):
        if p == "ffmpeg" or pathlib.Path(p).is_file():
            return p
    return "ffmpeg"


def extract_frames_rgb(
    clip_path: pathlib.Path,
    n_frames: int = DEFAULT_FRAMES,
    width: int = GRID_W,
    height: int = GRID_H,
) -> list[np.ndarray]:
    """Sparse keyframes as HxWx3 uint8 via ffmpeg rawvideo pipe."""
    n_frames = max(3, min(int(n_frames), 16))
    # Aim for roughly n_frames across the clip; fps estimate via select every Nth.
    cmd = [
        _ffmpeg_bin(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(clip_path),
        "-vf",
        f"fps=1,scale={width}:{height}:flags=area",
        "-frames:v",
        str(n_frames),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=90, check=False)
    except Exception:
        return []
    if proc.returncode != 0 or not proc.stdout:
        return []
    frame_bytes = width * height * 3
    raw = proc.stdout
    frames: list[np.ndarray] = []
    for i in range(0, len(raw) - frame_bytes + 1, frame_bytes):
        chunk = raw[i : i + frame_bytes]
        if len(chunk) < frame_bytes:
            break
        arr = np.frombuffer(chunk, dtype=np.uint8).reshape(height, width, 3)
        frames.append(arr.copy())
        if len(frames) >= n_frames:
            break
    return frames


def save_thumb_from_frame(frame: np.ndarray, stem: str) -> str | None:
    """Write a small PNG under public/web for UI recall. Returns /web/… path."""
    try:
        from PIL import Image

        _ensure_dirs()
        IMG_DIR.mkdir(parents=True, exist_ok=True)
        name = hashlib.sha1(stem.encode()).hexdigest()[:16] + "_sight.png"
        # Upscale tiny grid for visibility
        img = Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB")
        img = img.resize((160, 120), Image.NEAREST)
        dest = IMG_DIR / name
        img.save(dest, format="PNG")
        return f"/web/{name}"
    except Exception:
        return None


def see_frames(
    core: Any,
    frames: list[np.ndarray],
    *,
    label: str,
    detail: str,
    caption: str = "",
) -> dict[str, Any]:
    """Drive sense sector with frames, absorb caption words, record video experience."""
    label = (label or "world").strip()[:40] or "world"
    detail = (detail or "").strip()[:400]
    caption = (caption or detail or label).strip()
    if not frames:
        return dict(ok=False, error="no_frames", label=label)

    thumbs: list[str] = []
    spikes_total = 0
    # Cap frames hard — each dense core_step at 6144 is expensive / RAM-sensitive.
    frames = list(frames)[: max(2, min(len(frames), DEFAULT_FRAMES, 6))]
    last_i = len(frames) - 1
    for i, fr in enumerate(frames):
        if int(getattr(core, "_msg_wait", 0) or 0) > 0:
            break
        drive = frame_drive(core, fr)
        # Plasticity only on the last frame; earlier frames are feed-only settle.
        core.core_step(drive, adapt=(i == last_i))
        if i == last_i:
            core.core_step(adapt=False)
        spikes_total += int(getattr(core, "last_spikes", 0) or 0)
        if i == 0 and len(thumbs) < 1:
            t = save_thumb_from_frame(fr, f"{label}-{i}-{time.time_ns()}")
            if t:
                thumbs.append(t)

    # Contingent language in the same window as sight.
    teach = (
        f"TEACHING [DIALOGUE]: watching {label}. {caption} "
        f"EXPERIENCE video:{label}: {detail or caption}"
    )
    try:
        core.absorb_text(teach[:900], source="dialogue")
    except Exception:
        pass

    thumb_note = f" thumbs={','.join(thumbs)}" if thumbs else ""
    core.record_experience(
        f"video:{label}",
        f"Watched open-world video frames about {label}. {detail or caption}.{thumb_note}",
        kind="video",
    )
    core.learnings.append(
        dict(
            step=core.steps,
            kind="sight",
            plain=f"Watching {label}: {len(frames)} frames sense-driven{thumb_note}"[:240],
        )
    )
    core.learnings = core.learnings[-80:]
    try:
        core.event("sight", label=label, frames=len(frames), spikes=spikes_total, thumbs=thumbs)
    except Exception:
        pass
    # Lightweight durable log (full state.npz save is too heavy mid-sight at 6144).
    try:
        append_sight_log(
            dict(
                t=time.time(),
                step=int(getattr(core, "steps", 0) or 0),
                kind="video",
                label=f"video:{label}",
                detail=(
                    f"Watched open-world video frames about {label}. "
                    f"{detail or caption}.{thumb_note}"
                )[:400],
                frames=len(frames),
                thumbs=thumbs,
            )
        )
        core._save_needed = True
    except Exception:
        try:
            core._save_needed = True
        except Exception:
            pass
    return dict(
        ok=True,
        label=label,
        frames=len(frames),
        spikes=spikes_total,
        thumbs=thumbs,
    )


def append_sight_log(row: dict[str, Any]) -> None:
    SIGHT_LOG.parent.mkdir(parents=True, exist_ok=True)
    import json

    with SIGHT_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_sight_log(limit: int = 40) -> list[dict[str, Any]]:
    import json

    if not SIGHT_LOG.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        lines = SIGHT_LOG.read_text(encoding="utf-8").splitlines()[-max(1, limit):]
        for ln in lines:
            ln = ln.strip()
            if not ln:
                continue
            try:
                rows.append(json.loads(ln))
            except Exception:
                continue
    except Exception:
        return []
    return rows


def merge_sight_log_into_core(core: Any, limit: int = 40) -> int:
    """Re-hydrate video experiences from the durable sight log after restart."""
    n = 0
    have = {
        (str(e.get("label") or ""), str(e.get("detail") or "")[:80])
        for e in (getattr(core, "experiences", None) or [])
        if isinstance(e, dict)
    }
    for row in read_sight_log(limit=limit):
        lab = str(row.get("label") or "")
        detail = str(row.get("detail") or "")
        if not lab or not detail:
            continue
        key = (lab, detail[:80])
        if key in have:
            continue
        try:
            core.record_experience(lab, detail, kind=str(row.get("kind") or "video"))
            have.add(key)
            n += 1
        except Exception:
            continue
    return n


def commons_videos(query: str, limit: int = 4) -> list[dict[str, str]]:
    """Wikimedia Commons video file search (open media)."""
    return _ow_commons_videos(query, limit=limit)


def archive_videos(query: str, limit: int = 3) -> list[dict[str, str]]:
    """Internet Archive search for short movies (open)."""
    return _ow_archive_videos(query, limit=limit)


def _pick_archive_file(ident: str) -> str | None:
    """Choose a small playable file from an Archive item."""
    try:
        _throttle()
        req = urllib.request.Request(
            f"https://archive.org/metadata/{ident}",
            headers=_headers({"Accept": "application/json"}),
        )
        with urllib.request.urlopen(req, timeout=25) as r:
            import json

            meta = json.load(r)
    except Exception:
        return None
    files = meta.get("files") or []
    candidates: list[tuple[int, str]] = []
    for f in files:
        name = str(f.get("name") or "")
        low = name.lower()
        if not low.endswith((".mp4", ".webm", ".ogv", ".mpeg", ".mpg")):
            continue
        try:
            sz = int(f.get("size") or 0)
        except Exception:
            sz = 0
        if sz and sz > MAX_CLIP_BYTES * 2:
            continue
        candidates.append((sz or 10_000_000, name))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    name = candidates[0][1]
    return f"https://archive.org/download/{ident}/{urllib.parse.quote(name)}"


def download_clip(url: str, dest: pathlib.Path, max_bytes: int = MAX_CLIP_BYTES) -> pathlib.Path | None:
    try:
        _throttle()
        # Follow redirects (Commons Special:FilePath → upload.wikimedia.org).
        opener = urllib.request.build_opener(urllib.request.HTTPRedirectHandler())
        req = urllib.request.Request(url, headers=_headers())
        with opener.open(req, timeout=90) as r:
            ctype = (r.headers.get("Content-Type") or "").lower()
            final = str(getattr(r, "geturl", lambda: url)())
            if "html" in ctype and "video" not in ctype and "ogg" not in ctype and "octet" not in ctype:
                return None
            data = r.read(max_bytes + 1)
        if len(data) > max_bytes:
            data = data[:max_bytes]
        if len(data) < 2000:
            return None
        # Pick extension from final URL if dest suffix wrong.
        low = final.lower()
        for e in (".mp4", ".webm", ".ogv", ".mpeg", ".mpg"):
            if e in low and dest.suffix != e:
                dest = dest.with_suffix(e)
                break
        dest.write_bytes(data)
        return dest
    except Exception:
        return None


def fetch_world_clip(topic: str) -> dict[str, Any] | None:
    """Find + download one short open-world clip for topic. Returns meta + local path."""
    _ensure_dirs()
    (WEB_DIR / "clips").mkdir(parents=True, exist_ok=True)
    topic = (topic or "ocean").strip() or "ocean"

    # Seeds first (no search API) — survives Commons 429.
    hits: list[dict[str, str]] = list(_seeds_for_topic(topic))
    try:
        hits.extend(commons_videos(topic, limit=3))
    except Exception:
        pass
    if len(hits) < 2:
        try:
            for a in archive_videos(topic, limit=3):
                ident = a.get("identifier") or ""
                file_url = _pick_archive_file(ident) if ident else None
                if file_url:
                    a = dict(a)
                    a["url"] = file_url
                    hits.append(a)
        except Exception:
            pass

    # Fallback: animate a short still-image burst as sight frames (no video file).
    # Caller watch_one handles clip_path; images_only packs use frames_prefetched.
    for h in hits:
        url = h.get("url") or ""
        if not url.startswith("http") or url.endswith("/"):
            continue
        stem = hashlib.sha1(url.encode()).hexdigest()[:16]
        ext = ".webm"
        low = url.lower()
        for e in (".mp4", ".webm", ".ogv", ".mpeg", ".mpg"):
            if e in low:
                ext = e
                break
        dest = WEB_DIR / "clips" / f"{stem}{ext}"
        got = download_clip(url, dest)
        if not got:
            continue
        if h.get("thumb"):
            try:
                download_image(h["thumb"])
            except Exception:
                pass
        return dict(
            topic=topic,
            title=h.get("title") or topic,
            url=url,
            path=str(got),
            source=h.get("source") or "open",
            thumb=h.get("thumb") or "",
        )

    # Last resort: Commons stills as a fake motion sequence.
    try:
        from .open_web import commons_images

        imgs = commons_images(topic, limit=6)
        frames_paths: list[str] = []
        for im in imgs:
            saved = download_image(im.get("url") or "")
            if saved and saved.get("path"):
                frames_paths.append(saved["path"])
        if frames_paths:
            return dict(
                topic=topic,
                title=f"stills:{topic}",
                url=imgs[0].get("url") or "",
                path="",
                still_paths=frames_paths,
                source="commons-stills",
                thumb=frames_paths[0],
            )
    except Exception:
        pass
    return None


def _wait_quiet(core: Any, seconds: float = 20.0) -> bool:
    """Wait until founder/teacher /message is not holding the core."""
    deadline = time.time() + max(0.5, seconds)
    while time.time() < deadline:
        if int(getattr(core, "_msg_wait", 0) or 0) <= 0:
            return True
        time.sleep(0.4)
    return int(getattr(core, "_msg_wait", 0) or 0) <= 0


def watch_one(core: Any, topic: str | None = None) -> dict[str, Any]:
    """Fetch one world clip, extract frames, see_frames under lock-friendly calls."""
    free = free_ram_mb()
    if free >= 0 and free < MIN_FREE_MB:
        return dict(ok=False, error="low_ram", free_mb=free)
    if not _wait_quiet(core, 25.0):
        return dict(ok=False, error="msg_wait")

    topic = topic or WORLD_TOPICS[int(time.time()) % len(WORLD_TOPICS)]
    pack = fetch_world_clip(topic)
    if not pack:
        return dict(ok=False, error="no_clip", topic=topic)

    clip = pathlib.Path(pack["path"]) if pack.get("path") else None
    try:
        frames: list[np.ndarray] = []
        if clip and clip.is_file():
            frames = extract_frames_rgb(clip, n_frames=DEFAULT_FRAMES)
        if not frames and pack.get("still_paths"):
            frames = _load_still_frames(pack["still_paths"], n_frames=DEFAULT_FRAMES)
        if not frames:
            return dict(ok=False, error="no_frames", topic=topic, url=pack.get("url"))
        label = re_topic_label(topic)
        detail = (
            f"{pack.get('title') or topic} from {pack.get('source')} "
            f"({len(frames)} frames). URL: {pack.get('url')}"
        )
        caption = f"This is video of {topic}. {pack.get('title') or ''}".strip()
        with core.lock:
            if int(getattr(core, "_msg_wait", 0) or 0) > 0:
                return dict(ok=False, error="msg_wait")
            core.language.status_msg = f"watching {label}"
            core.refresh_status_cache()
            result = see_frames(core, frames, label=label, detail=detail, caption=caption)
            core.language.status_msg = f"watched {label} ({result.get('frames')} frames)"
            core.refresh_status_cache()
        result["topic"] = topic
        result["url"] = pack.get("url")
        result["source"] = pack.get("source")
        return result
    finally:
        # Drop heavy clip; keep thumbs in public/web.
        if clip is not None:
            try:
                clip.unlink(missing_ok=True)
            except Exception:
                pass


def _load_still_frames(paths: list[str], n_frames: int = DEFAULT_FRAMES) -> list[np.ndarray]:
    try:
        from PIL import Image
    except Exception:
        return []
    out: list[np.ndarray] = []
    for p in paths:
        try:
            img = Image.open(p).convert("RGB").resize((GRID_W, GRID_H))
            out.append(np.asarray(img, dtype=np.uint8))
        except Exception:
            continue
        if len(out) >= n_frames:
            break
    # Repeat to reach n_frames if few stills.
    i = 0
    while out and len(out) < max(3, n_frames):
        out.append(out[i % len(out)].copy())
        i += 1
    return out


def re_topic_label(topic: str) -> str:
    t = (topic or "world").lower().strip()
    t = "".join(ch if ch.isalnum() or ch in "-_ " else " " for ch in t)
    parts = [p for p in t.split() if p][:3]
    return "-".join(parts) or "world"


def start_world_sight(core: Any) -> dict[str, Any]:
    """Daemon: rotate world topics, watch clips forever (resource-bounded)."""
    if getattr(core, "_sight_on", False):
        return dict(ok=True, already=True)
    if os.environ.get("GENESIS_WORLD_SIGHT", "1") == "0":
        return dict(ok=False, error="world sight disabled")
    try:
        merged = merge_sight_log_into_core(core, limit=60)
        if merged:
            print(f"WORLD_SIGHT merged {merged} logged encounters", flush=True)
    except Exception as e:
        print(f"WORLD_SIGHT merge skip: {e}", flush=True)
    core._sight_on = True
    every = max(20.0, float(os.environ.get("GENESIS_SIGHT_EVERY", str(SIGHT_EVERY))))

    def worker() -> None:
        from .being import MAX_SESSION

        i = 0
        while getattr(core, "_sight_on", False) and core.session_steps < MAX_SESSION:
            topic = WORLD_TOPICS[i % len(WORLD_TOPICS)]
            i += 1
            try:
                free = free_ram_mb()
                if free >= 0 and free < MIN_FREE_MB:
                    with core.lock:
                        core.language.status_msg = f"sight pause (free_mb={free})"
                        core.refresh_status_cache()
                    time.sleep(min(every, 30.0))
                    continue
                result = watch_one(core, topic)
                if not result.get("ok"):
                    err = str(result.get("error") or "?")
                    with core.lock:
                        core.language.status_msg = f"sight skip {topic}: {err}"
                        core.refresh_status_cache()
                    # Contended /message — retry soon on the same topic.
                    if err == "msg_wait":
                        time.sleep(3.0)
                        i -= 1  # retry same topic index
                        continue
            except Exception as e:
                with core.lock:
                    core.language.status_msg = f"sight err: {e}"
                time.sleep(5.0)
            # Pace between successful clips so /message and firehose keep air.
            time.sleep(every)

    threading.Thread(target=worker, daemon=True, name="world-sight").start()
    try:
        core.event("sight_start")
    except Exception:
        pass
    return dict(ok=True, every=every, topics=len(WORLD_TOPICS))
