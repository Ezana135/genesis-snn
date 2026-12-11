"""High-volume Wikipedia ingest with hard rate limits (avoid 429 bans)."""
from __future__ import annotations

import json
import pathlib
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

TOKEN_RE = re.compile(r"[a-z']+")
UA = "GenesisFirehose/1.2 (local developmental research; contact: local-only)"

_rate_lock = threading.Lock()
_next_ok = 0.0
_backoff = 2.0
MIN_INTERVAL = 2.0  # seconds between API hits — stay under Wikimedia 429

ROOT = pathlib.Path(__file__).resolve().parents[2]
WORLD_DIR = ROOT / "data" / "world"


def _throttle() -> None:
    global _next_ok
    with _rate_lock:
        now = time.time()
        wait = _next_ok - now
        if wait > 0:
            time.sleep(wait)
        _next_ok = time.time() + MIN_INTERVAL


def _get(url: str, timeout: int = 25) -> Any:
    global _backoff
    _throttle()
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            _backoff = 2.0
            return json.load(r)
    except urllib.error.HTTPError as e:
        if e.code in (429, 503):
            sleep_for = min(120.0, _backoff * (1.5 + random.random()))
            _backoff = min(120.0, _backoff * 2.0)
            time.sleep(sleep_for)
        raise


def fetch_random_summary(lang: str = "en") -> dict[str, str] | None:
    """One random page via REST summary API (lighter than generator extracts)."""
    url = f"https://{lang}.wikipedia.org/api/rest_v1/page/random/summary"
    _throttle()
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    global _backoff
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.load(r)
            _backoff = 2.0
    except urllib.error.HTTPError as e:
        if e.code in (429, 503):
            sleep_for = min(120.0, _backoff * (1.5 + random.random()))
            _backoff = min(120.0, _backoff * 2.0)
            time.sleep(sleep_for)
        raise
    title = data.get("title") or ""
    extract = data.get("extract") or ""
    if len(extract) < 40:
        return None
    return dict(title=title, text=extract, source=f"wikipedia:{lang}:rest")


def fetch_random_wikipedia(batch: int = 8, lang: str = "en") -> list[dict[str, str]]:
    """Pull random Wikipedia articles (plain text). Prefers REST; falls back to Action API."""
    batch = max(1, min(int(batch), 4))
    out: list[dict[str, str]] = []
    # REST random/summary — one page per call, kinder under rate limits.
    for _ in range(batch):
        try:
            art = fetch_random_summary(lang)
            if art:
                out.append(art)
        except Exception:
            break
    if out:
        return out

    q = urllib.parse.urlencode(
        {
            "action": "query",
            "format": "json",
            "generator": "random",
            "grnnamespace": "0",
            "grnlimit": str(batch),
            "prop": "extracts|info",
            "explaintext": "1",
            "exlimit": str(batch),
            "exchars": "1200",
            "inprop": "url",
        }
    )
    data = _get(f"https://{lang}.wikipedia.org/w/api.php?{q}")
    pages = (data.get("query") or {}).get("pages") or {}
    for p in pages.values():
        title = p.get("title") or ""
        extract = p.get("extract") or ""
        if len(extract) < 40:
            continue
        out.append(dict(title=title, text=extract, source=f"wikipedia:{lang}"))
    return out


def fetch_related(title: str, lang: str = "en", limit: int = 6) -> list[dict[str, str]]:
    q = urllib.parse.urlencode(
        {
            "action": "query",
            "format": "json",
            "titles": title,
            "prop": "extracts|links",
            "explaintext": "1",
            "exchars": "1200",
            "plnamespace": "0",
            "pllimit": str(limit),
        }
    )
    data = _get(f"https://{lang}.wikipedia.org/w/api.php?{q}")
    pages = (data.get("query") or {}).get("pages") or {}
    out = []
    link_titles = []
    for p in pages.values():
        extract = p.get("extract") or ""
        if extract:
            out.append(dict(title=p.get("title") or title, text=extract, source=f"wikipedia:{lang}"))
        for link in p.get("links") or []:
            if link.get("title"):
                link_titles.append(link["title"])
    if link_titles:
        q2 = urllib.parse.urlencode(
            {
                "action": "query",
                "format": "json",
                "titles": "|".join(link_titles[:limit]),
                "prop": "extracts",
                "explaintext": "1",
                "exlimit": str(limit),
                "exchars": "1200",
            }
        )
        data2 = _get(f"https://{lang}.wikipedia.org/w/api.php?{q2}")
        for p in ((data2.get("query") or {}).get("pages") or {}).values():
            extract = p.get("extract") or ""
            if len(extract) > 40:
                out.append(
                    dict(title=p.get("title") or "", text=extract, source=f"wikipedia:{lang}:link")
                )
    return out


def local_world_fallback(n: int = 2) -> list[dict[str, str]]:
    """When Wikipedia is rate-limited, keep learning from bundled world primers."""
    if not WORLD_DIR.is_dir():
        return []
    files = sorted(WORLD_DIR.glob("*.txt"))
    if not files:
        return []
    random.shuffle(files)
    out = []
    for path in files[: max(1, n)]:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if len(text) < 40:
            continue
        # Slice a random window so repeats stay fresh.
        start = random.randint(0, max(0, len(text) - 800))
        chunk = text[start : start + 1200]
        out.append(dict(title=f"local:{path.stem}", text=chunk, source="local:world"))
    return out


def parallel_firehose(workers: int = 2, batches: int = 3, batch_size: int = 8) -> list[dict[str, str]]:
    """Sequential pulls under global throttle — avoids nested thread-pool explosions."""
    batches = max(1, min(int(batches), 2))
    batch_size = max(1, min(int(batch_size), 3))
    arts: list[dict[str, str]] = []
    langs = ["en", "simple"][:batches]
    for lang in langs:
        try:
            arts.extend(fetch_random_wikipedia(batch_size, lang))
        except Exception:
            continue
    if not arts:
        arts.extend(local_world_fallback(n=2))
    return arts


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())
