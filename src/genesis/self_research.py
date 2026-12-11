"""Autonomous topic research — Genesis uses the open internet itself.

Primary: open web search + page/image/video fetch (see open_web.py).
Fallback: Wikipedia / DuckDuckGo instant / Gutendex / local primers.
"""
from __future__ import annotations

import json
import pathlib
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from .wiki_firehose import (
    UA,
    _throttle,
    local_world_fallback,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
ASK_TOPIC_RE = re.compile(
    r"(?:what should i learn about|tell me more about|what is|do you know|what have i experienced about|research|look up|find out about|learn about)\s+(.+?)(?:\s+myself)?(?:\?|$)",
    re.I,
)


def _clean_topic(raw: str) -> str | None:
    topic = (raw or "").strip(" ?.!,;:\"'")
    topic = re.sub(r"^(?:the\s+)?(?:open\s+)?(?:internet|web|online)\s+(?:about|for|on)\s+", "", topic, flags=re.I)
    topic = re.sub(r"^(?:about|for|on)\s+", "", topic, flags=re.I)
    # Cut at dash / instruction tails
    topic = re.split(r"\s*[—–-]\s*", topic, maxsplit=1)[0]
    topic = re.split(
        r"\b(?:yourself|myself|on your own|do not|don't|dont|go find|please|now|articles|images|videos|get)\b",
        topic,
        maxsplit=1,
        flags=re.I,
    )[0]
    topic = topic.strip(" ?.!,;:\"'-—")
    topic = re.sub(r"^(?:research:)+", "", topic, flags=re.I)
    if not topic or topic.lower() in {"it", "this", "that", "you", "me", "the"}:
        return None
    words = topic.split()
    if len(words) > 6:
        topic = " ".join(words[:4])
    return topic[:80] or None


def extract_topic_from_utterance(text: str) -> str | None:
    """Pull a researchable topic out of an ask / outreach line."""
    t = (text or "").strip()
    if not t:
        return None
    m = ASK_TOPIC_RE.search(t)
    if m:
        topic = _clean_topic(m.group(1))
        if topic:
            return topic
    # bare domain words
    for d in (
        "networks",
        "learning",
        "memory",
        "biology",
        "science",
        "society",
        "math",
        "mathematics",
        "world",
        "friendship",
        "experience",
        "physics",
        "chemistry",
        "history",
        "language",
        "ecology",
        "geology",
        "astronomy",
        "engineering",
        "geography",
        "ocean",
        "forest",
        "beach",
        "music",
        "language",
        "computer",
        "space",
        "earth",
        "human",
        "animal",
        "plant",
        "wikipedia",
    ):
        if re.search(rf"\b{d}\b", t, re.I):
            return d
    return None


def _get_json(url: str, timeout: int = 20) -> Any:
    _throttle()
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def wikipedia_opensearch(query: str, limit: int = 3, lang: str = "en") -> list[str]:
    q = urllib.parse.urlencode(
        {
            "action": "opensearch",
            "search": query,
            "limit": str(max(1, min(limit, 5))),
            "namespace": "0",
            "format": "json",
        }
    )
    data = _get_json(f"https://{lang}.wikipedia.org/w/api.php?{q}")
    # [query, [titles], [descs], [urls]]
    if isinstance(data, list) and len(data) >= 2:
        return [str(t) for t in (data[1] or []) if t]
    return []


def wikipedia_extracts(titles: list[str], lang: str = "en") -> list[dict[str, str]]:
    if not titles:
        return []
    q = urllib.parse.urlencode(
        {
            "action": "query",
            "format": "json",
            "titles": "|".join(titles[:5]),
            "prop": "extracts",
            "explaintext": "1",
            "exlimit": str(min(5, len(titles))),
            "exchars": "1800",
        }
    )
    data = _get_json(f"https://{lang}.wikipedia.org/w/api.php?{q}")
    pages = (data.get("query") or {}).get("pages") or {}
    out = []
    for p in pages.values():
        extract = p.get("extract") or ""
        title = p.get("title") or ""
        if len(extract) < 40:
            continue
        out.append(dict(title=title, text=extract, source=f"wikipedia:{lang}:search"))
    return out


def duckduckgo_instant(query: str) -> list[dict[str, str]]:
    q = urllib.parse.urlencode({"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"})
    try:
        data = _get_json(f"https://api.duckduckgo.com/?{q}")
    except Exception:
        return []
    out: list[dict[str, str]] = []
    abstract = (data.get("AbstractText") or "").strip()
    heading = (data.get("Heading") or query).strip()
    if len(abstract) >= 40:
        out.append(dict(title=heading, text=abstract, source="duckduckgo:abstract"))
    for rel in (data.get("RelatedTopics") or [])[:4]:
        if not isinstance(rel, dict):
            continue
        text = (rel.get("Text") or "").strip()
        if len(text) < 40:
            continue
        out.append(
            dict(
                title=(rel.get("FirstURL") or query).rsplit("/", 1)[-1].replace("_", " ")[:80],
                text=text,
                source="duckduckgo:related",
            )
        )
    return out


def gutendex_search(query: str, limit: int = 1) -> list[dict[str, str]]:
    """Public-domain book text via Gutendex → gutenberg plain text when available."""
    q = urllib.parse.urlencode({"search": query})
    try:
        data = _get_json(f"https://gutendex.com/books?{q}")
    except Exception:
        return []
    out = []
    for book in (data.get("results") or [])[: max(1, min(limit, 2))]:
        title = book.get("title") or query
        formats = book.get("formats") or {}
        text_url = (
            formats.get("text/plain; charset=utf-8")
            or formats.get("text/plain; charset=us-ascii")
            or formats.get("text/plain")
        )
        if not text_url:
            continue
        try:
            _throttle()
            req = urllib.request.Request(text_url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read(400_000).decode("utf-8", errors="ignore")
        except Exception:
            continue
        if len(raw) < 200:
            continue
        # Take a mid-book slice for variety
        start = random.randint(0, max(0, len(raw) - 2500))
        chunk = raw[start : start + 2500]
        out.append(dict(title=f"gutenberg:{title[:60]}", text=chunk, source="gutendex"))
    return out


def research_topic(topic: str, want: int = 3) -> list[dict[str, str]]:
    """Full self-research pipeline for one topic. Open internet first. Never needs the founder."""
    topic = (topic or "").strip()
    if not topic:
        return local_world_fallback(n=1)
    arts: list[dict[str, str]] = []
    media_notes: list[dict[str, str]] = []

    # 0) OPEN INTERNET — search + pages + images + videos
    if __import__("os").environ.get("GENESIS_OPEN_WEB", "1") != "0":
        try:
            from .open_web import open_internet_research

            pack = open_internet_research(topic, want_pages=max(want, 4))
            for a in pack.get("articles") or []:
                arts.append(
                    dict(
                        title=a.get("title") or topic,
                        text=a.get("text") or "",
                        source=a.get("source") or "web",
                        url=a.get("url") or "",
                    )
                )
            # Encode seen media into absorbable text + structured side-channel
            for im in pack.get("images") or []:
                media_notes.append(
                    dict(
                        title=f"image:{topic}",
                        text=(
                            f"IMAGE seen while researching {topic}: "
                            f"local={im.get('local')} source={im.get('url')} "
                            f"bytes={im.get('bytes')}"
                        ),
                        source="web:image",
                        url=im.get("local") or im.get("url") or "",
                        kind="image",
                        local=im.get("local") or "",
                    )
                )
            for v in pack.get("videos") or []:
                media_notes.append(
                    dict(
                        title=f"video:{(v.get('title') or topic)[:50]}",
                        text=v.get("text")
                        or f"VIDEO found for {topic}: {v.get('url')}",
                        source="web:video",
                        url=v.get("url") or "",
                        kind="video",
                    )
                )
            arts.extend(media_notes)
        except Exception:
            pass

    # 1) Wikipedia search (en then simple) — still the open web
    if len(arts) < want:
        for lang in ("en", "simple"):
            if len([a for a in arts if a.get("source", "").startswith("wikipedia")]) >= want:
                break
            try:
                titles = wikipedia_opensearch(topic, limit=want, lang=lang)
                arts.extend(wikipedia_extracts(titles, lang=lang))
            except Exception:
                continue
    # 2) DuckDuckGo instant answers
    if len(arts) < want:
        try:
            arts.extend(duckduckgo_instant(topic))
        except Exception:
            pass
    # 3) Public-domain books
    if len(arts) < want:
        try:
            arts.extend(gutendex_search(topic, limit=1))
        except Exception:
            pass
    # 4) Local primers — offline last resort
    if not arts:
        arts.extend(local_world_fallback(n=2))
        for a in arts:
            a["title"] = f"local-research:{topic}:{a.get('title', '')}"
            a["text"] = f"Research topic: {topic}.\n{a.get('text', '')}"
    return arts[: max(want * 3, 6)]


def pick_curiosity_topics(
    domains: dict[str, int],
    mid_words: list[str],
    recent: set[str],
    n: int = 3,
) -> list[str]:
    """Choose what Genesis should research next from under-fed domains + mid-freq words."""
    scored: list[tuple[int, str]] = []
    for d, c in (domains or {}).items():
        dl = str(d).lower().strip()
        # Drop internal absorb tags / nested research domains
        if ":" in dl or dl.startswith("research") or dl in ("wikipedia", "web", "local"):
            continue
        if dl == "literature" and int(c) > 2000:
            continue
        if len(dl) < 3:
            continue
        scored.append((int(c), str(d)))
    scored.sort(key=lambda x: x[0])  # least fed first
    topics: list[str] = []
    # Network learning curriculum — world structure first (no consciousness theater).
    priority = (
        "science",
        "biology",
        "physics",
        "earth",
        "ocean",
        "mathematics",
        "society",
        "language",
        "memory and learning",
        "neural networks",
        "recurrent networks",
        "world",
        "friendship",
        "who am i genesis",
    )
    for d in priority:
        if len(topics) >= n:
            break
        if d.lower() not in recent:
            topics.append(d)
    for _, d in scored:
        if len(topics) >= n:
            break
        if d.lower() in recent:
            continue
        topics.append(d)
    for w in mid_words:
        if len(topics) >= n:
            break
        if w.lower() in recent or len(w) < 4:
            continue
        topics.append(w)
    # seed defaults if still underfilled
    for d in ("science", "world", "biology", "friendship", "ocean", "earth"):
        if len(topics) >= n:
            break
        if d not in recent:
            topics.append(d)
    return topics[:n]
