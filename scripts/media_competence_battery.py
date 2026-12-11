#!/usr/bin/env python3
"""Full media competence battery — pictures, scenes, web images, video metadata.

Feeds every local scene (colors/shapes/places), verifies HTTP serve,
teaches via TEACHING SCENE, asks recall, triggers open-web research for
images/videos, then checks experiences / /web assets.

  .venv/bin/python -u scripts/media_competence_battery.py
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCENES = ROOT / "public" / "scenes"
WEB = ROOT / "public" / "web"
OUT_DIR = ROOT / "data" / "competence_battery"
BASE = "http://127.0.0.1:8765"


@dataclass
class Case:
    id: str
    group: str
    ok: bool
    detail: str
    latency_s: float = 0.0


@dataclass
class Report:
    t: str
    base: str
    n_pass: int = 0
    n_fail: int = 0
    n_total: int = 0
    cases: list[dict[str, Any]] = field(default_factory=list)
    claim: str = "no_consciousness_claim"
    media: dict[str, Any] = field(default_factory=dict)


def fetch(method: str, path: str, *, data: dict | None = None, token: str | None = None, timeout: float = 60.0):
    url = BASE.rstrip("/") + path
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(url, data=body, method=method)
    if body is not None:
        req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("X-Genesis-Token", token)
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            code = r.status
            ctype = r.headers.get("Content-Type", "")
        dt = time.time() - t0
        return code, raw, ctype, dt
    except urllib.error.HTTPError as e:
        return int(e.code), e.read(), "", time.time() - t0
    except Exception as e:
        return 0, str(e).encode(), "", time.time() - t0


def get_token() -> str:
    code, raw, _, _ = fetch("GET", "/")
    html = raw.decode(errors="replace")
    m = re.search(r"const token='([^']+)'", html)
    if not m or m.group(1) in ("", "__TOKEN__"):
        raise RuntimeError("no token")
    return m.group(1)


def post_msg(token: str, text: str, timeout: float = 60.0) -> tuple[int, dict, float]:
    code, raw, _, dt = fetch("POST", "/message", data={"message": text}, token=token, timeout=timeout)
    try:
        payload = json.loads(raw.decode()) if raw else {}
    except Exception:
        payload = {"answer": raw.decode(errors="replace")[:300]}
    return code, payload if isinstance(payload, dict) else {"answer": str(payload)}, dt


def get_state(timeout: float = 20.0) -> dict:
    code, raw, _, _ = fetch("GET", "/state", timeout=timeout)
    if code != 200:
        return {}
    try:
        return json.loads(raw.decode())
    except Exception:
        return {}


def list_scene_files() -> list[Path]:
    files = []
    for p in sorted(SCENES.rglob("*")):
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
            files.append(p)
    return files


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cases: list[Case] = []
    media_meta: dict[str, Any] = {}

    def add(cid: str, group: str, ok: bool, detail: str, lat: float = 0.0):
        cases.append(Case(cid, group, ok, detail[:300], lat))
        print(("PASS" if ok else "FAIL"), cid, detail[:100], flush=True)

    # --- 0. up ---
    code, raw, _, dt = fetch("GET", "/")
    add("M0_home", "http", code == 200, f"home {code}", dt)
    try:
        token = get_token()
        add("M0_token", "http", True, f"len={len(token)}")
    except Exception as e:
        add("M0_token", "http", False, str(e))
        return _finish(cases, media_meta)

    captions = {}
    cap_path = SCENES / "captions.json"
    if cap_path.is_file():
        captions = json.loads(cap_path.read_text())
    add("M0_captions", "assets", bool(captions), f"n={len(captions)}")

    # --- 1. Serve every local picture ---
    scene_files = list_scene_files()
    media_meta["scene_files"] = [str(p.relative_to(SCENES)) for p in scene_files]
    served_ok = 0
    for p in scene_files:
        rel = p.relative_to(SCENES).as_posix()
        code, raw, ctype, dt = fetch("GET", f"/scenes/{rel}", timeout=15)
        ok = code == 200 and len(raw) > 100 and ("image" in ctype or p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        if ok:
            served_ok += 1
        add(f"M1_serve_{rel.replace('/', '_')}", "serve_scenes", ok, f"{code} {ctype} bytes={len(raw)}", dt)
    add("M1_all_scenes_served", "serve_scenes", served_ok == len(scene_files), f"{served_ok}/{len(scene_files)}")

    # sample /web/ images
    web_files = sorted([p for p in WEB.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".webp"}])[:8]
    web_ok = 0
    for p in web_files:
        code, raw, ctype, dt = fetch("GET", f"/web/{p.name}", timeout=15)
        ok = code == 200 and len(raw) > 50
        if ok:
            web_ok += 1
        add(f"M1_web_{p.name[:16]}", "serve_web", ok, f"{code} bytes={len(raw)}", dt)
    add("M1_web_sample", "serve_web", web_ok == len(web_files) and web_ok > 0, f"{web_ok}/{len(web_files)}")

    # --- 2. Teach every captioned scene (pictures into memory) ---
    teach_ok = 0
    for name, cap in captions.items():
        text = (
            f"TEACHING SCENE {name} at http://127.0.0.1:8765/scenes/{name} :: {cap} "
            f"EXPERIENCE {Path(name).stem}: {cap}"
        )
        code, payload, dt = post_msg(token, text, timeout=90)
        ans = str(payload.get("answer") or "")
        ok = code == 200 and ("Absorb" in ans or "vocab" in ans.lower() or "teach" in ans.lower())
        if ok:
            teach_ok += 1
        add(f"M2_teach_{Path(name).stem}", "teach_scenes", ok, ans[:120], dt)
        time.sleep(0.15)
    add("M2_all_taught", "teach_scenes", teach_ok == len(captions), f"{teach_ok}/{len(captions)}")

    # --- 3. Recall from pictures ---
    recall = [
        ("M3_yellow", "what is yellow?", ("yellow",)),
        ("M3_purple", "what is purple?", ("purple",)),
        ("M3_triangle", "what is a triangle?", ("triangle",)),
        ("M3_square", "what is a square?", ("square",)),
        ("M3_forest", "what did you learn about the forest?", ("forest", "tree", "canopy")),
        ("M3_sky", "tell me about the sky scene", ("sky", "sunset", "light")),
        ("M3_beach_pic", "what do you know about beach?", ("beach", "sand", "ocean")),
        ("M3_red_pic", "what is red?", ("red",)),
    ]
    for cid, q, keys in recall:
        code, payload, dt = post_msg(token, q)
        ans = str(payload.get("answer") or "").lower()
        hit = any(k in ans for k in keys)
        not_research = "open-internet research" not in ans
        ok = code == 200 and hit and not_research and "imprint at step" not in ans
        add(cid, "recall_pics", ok, ans[:160], dt)

    # --- 4. Explicit video + image teaching (metadata path Genesis understands) ---
    code, payload, dt = post_msg(
        token,
        "TEACHING: VIDEO clip about waves. EXPERIENCE video:waves: short ocean wave clip metadata "
        "url=https://www.youtube.com/watch?v=dQw4w9WgXcQ thumb=/web/demo_wave.jpg "
        "I stored video metadata and a thumbnail path, not a decoded movie stream.",
    )
    ans = str(payload.get("answer") or "")
    add("M4_teach_video", "teach_video", code == 200, ans[:140], dt)

    code, payload, dt = post_msg(
        token,
        "TEACHING: IMAGE of a sunset. EXPERIENCE image:sunset: local picture at /scenes/sky.jpg "
        "showing graded sunset light over a dark ridge.",
    )
    ans = str(payload.get("answer") or "")
    add("M4_teach_image", "teach_image", code == 200, ans[:140], dt)

    code, payload, dt = post_msg(token, "what do you know about waves video?")
    ans = str(payload.get("answer") or "").lower()
    add(
        "M4_recall_video",
        "recall_video",
        code == 200 and ("video" in ans or "wave" in ans or "ocean" in ans),
        ans[:160],
        dt,
    )

    code, payload, dt = post_msg(token, "what is the sunset image?")
    ans = str(payload.get("answer") or "").lower()
    add(
        "M4_recall_image",
        "recall_image",
        code == 200 and ("sunset" in ans or "sky" in ans or "image" in ans or "light" in ans),
        ans[:160],
        dt,
    )

    # --- 5. Live open-web research: images + video metadata ---
    web_before = len(list(WEB.glob("*")))
    code, payload, dt = post_msg(token, "research coral reef images and videos myself", timeout=30)
    ans = str(payload.get("answer") or "")
    add("M5_queue_research", "web_research", code == 200 and "research" in ans.lower(), ans[:160], dt)

    # wait for self-research worker to fetch something
    found_image = False
    found_video = False
    web_after = web_before
    experiences_sample = []
    for i in range(24):  # ~2 min max
        time.sleep(5)
        st = get_state()
        plain = st.get("plain") or {}
        exps = plain.get("experiences_all") or plain.get("experiences") or []
        if isinstance(exps, list):
            experiences_sample = exps[-12:]
            for e in exps:
                if isinstance(e, dict):
                    kind = str(e.get("kind") or "").lower()
                    blob = f"{e.get('label','')} {e.get('detail','')}".lower()
                    if kind == "image" or blob.startswith("image:") or "/web/" in blob:
                        found_image = True
                    if kind == "video" or blob.startswith("video:") or "youtube" in blob or "video" in blob:
                        found_video = True
                elif isinstance(e, str):
                    if "image" in e.lower() or "/web/" in e.lower():
                        found_image = True
                    if "video" in e.lower() or "youtube" in e.lower():
                        found_video = True
        web_after = len(list(WEB.glob("*")))
        # also check learnings
        for L in (st.get("plain") or {}).get("recent_learnings") or []:
            s = str(L).lower()
            if "image" in s or "/web/" in s:
                found_image = True
            if "video" in s or "youtube" in s:
                found_video = True
        if found_image or web_after > web_before:
            break
        print(f"  … waiting research tick {i+1}/24 web={web_after} img={found_image} vid={found_video}", flush=True)

    media_meta["web_before"] = web_before
    media_meta["web_after"] = web_after
    media_meta["found_image_exp"] = found_image
    media_meta["found_video_exp"] = found_video
    media_meta["experiences_tail"] = experiences_sample

    add(
        "M5_web_assets_grew_or_image_exp",
        "web_research",
        web_after > web_before or found_image,
        f"web {web_before}->{web_after} image_exp={found_image}",
    )
    add(
        "M5_video_metadata_or_lit",
        "web_research",
        found_video or found_image,  # video often metadata-only; image fetch is stronger signal
        f"video_exp={found_video} image_exp={found_image}",
    )

    # serve newest web file if any
    newest = sorted(WEB.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
    if newest:
        p = newest[0]
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".webp"}:
            code, raw, ctype, dt = fetch("GET", f"/web/{p.name}")
            add("M5_serve_newest_web", "serve_web", code == 200 and len(raw) > 50, f"{p.name} {code} {len(raw)}b", dt)

    # --- 6. Invariants ---
    st = get_state()
    units = st.get("units") or (st.get("size") or {}).get("units")
    sc = st.get("success_contract") or {}
    add("M6_units", "invariants", units == 6144, f"units={units}")
    add("M6_no_fake_success", "invariants", not bool(sc.get("success_established")), f"SUCCESS={sc.get('success_established_plain')}")

    return _finish(cases, media_meta)


def _finish(cases: list[Case], media_meta: dict) -> int:
    report = Report(
        t=time.strftime("%Y-%m-%dT%H:%M:%S"),
        base=BASE,
        n_pass=sum(1 for c in cases if c.ok),
        n_fail=sum(1 for c in cases if not c.ok),
        n_total=len(cases),
        cases=[asdict(c) for c in cases],
        media=media_meta,
    )
    stamp = time.strftime("%Y%m%d_%H%M%S")
    jp = OUT_DIR / f"media_{stamp}.json"
    mp = OUT_DIR / f"media_{stamp}.md"
    jp.write_text(json.dumps(asdict(report), indent=2))
    (OUT_DIR / "media_latest.json").write_text(jp.read_text())

    lines = [
        "# Genesis media competence battery",
        "",
        f"- time: {report.t}",
        f"- result: **{report.n_pass}/{report.n_total} pass** ({report.n_fail} fail)",
        f"- claim: `{report.claim}`",
        f"- web assets: {media_meta.get('web_before')} → {media_meta.get('web_after')}",
        "",
        "| id | group | ok | detail |",
        "|----|-------|----|--------|",
    ]
    for c in report.cases:
        det = c["detail"].replace("|", "/").replace("\n", " ")[:100]
        lines.append(f"| {c['id']} | {c['group']} | {'PASS' if c['ok'] else 'FAIL'} | {det} |")
    fails = [c for c in report.cases if not c["ok"]]
    lines += ["", "## Failures"]
    if not fails:
        lines.append("None.")
    else:
        for c in fails:
            lines.append(f"- **{c['id']}**: {c['detail']}")
    mp.write_text("\n".join(lines) + "\n")
    (OUT_DIR / "media_latest.md").write_text(mp.read_text())

    print(f"\nPASS {report.n_pass}/{report.n_total} FAIL {report.n_fail}", flush=True)
    print(f"wrote {jp}", flush=True)
    print(f"wrote {mp}", flush=True)
    by: dict[str, list[bool]] = {}
    for c in report.cases:
        by.setdefault(c["group"], []).append(c["ok"])
    for g, vals in by.items():
        print(f"  {g}: {sum(vals)}/{len(vals)}", flush=True)
    return 0 if report.n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
