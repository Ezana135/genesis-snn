"""Open-internet access for Genesis — search, pages, images, video metadata.

Founder intent: Genesis may use the public web itself (articles, images, video
pages). Practical caps exist only so this Mac does not jetsam; they are not a
content allowlist.
"""
from __future__ import annotations

import hashlib
import html as html_lib
import json
import pathlib
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import Any

from .wiki_firehose import UA, _throttle

ROOT = pathlib.Path(__file__).resolve().parents[2]
WEB_DIR = ROOT / "data" / "web"
IMG_DIR = ROOT / "public" / "web"
MAX_PAGE_BYTES = int(__import__("os").environ.get("GENESIS_WEB_PAGE_BYTES", str(1_500_000)))
MAX_IMG_BYTES = int(__import__("os").environ.get("GENESIS_WEB_IMG_BYTES", str(1_200_000)))
MAX_RESULTS = int(__import__("os").environ.get("GENESIS_WEB_RESULTS", "8"))
MAX_IMAGES = int(__import__("os").environ.get("GENESIS_WEB_IMAGES", "6"))
FETCH_TIMEOUT = 25

TAG_RE = re.compile(r"<[^>]+>")
SCRIPT_RE = re.compile(r"<script[\s\S]*?</script>|<style[\s\S]*?</style>", re.I)
IMG_SRC_RE = re.compile(
    r'<img[^>]+(?:src|data-src)=["\']([^"\']+)["\']',
    re.I,
)
OG_IMG_RE = re.compile(
    r'<meta[^>]+property=["\']og:image["\'][^>]+content=["\']([^"\']+)["\']',
    re.I,
)
OG_TITLE_RE = re.compile(
    r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\']([^"\']+)["\']',
    re.I,
)
OG_DESC_RE = re.compile(
    r'<meta[^>]+property=["\']og:description["\'][^>]+content=["\']([^"\']+)["\']',
    re.I,
)
OG_VIDEO_RE = re.compile(
    r'<meta[^>]+property=["\']og:video(?::url)?["\'][^>]+content=["\']([^"\']+)["\']',
    re.I,
)
TITLE_RE = re.compile(r"<title[^>]*>([\s\S]*?)</title>", re.I)
HREF_RE = re.compile(r'<a[^>]+href=["\']([^"\']+)["\'][^>]*>([\s\S]*?)</a>', re.I)
YT_ID_RE = re.compile(
    r"(?:youtube\.com/watch\?v=|youtu\.be/|youtube\.com/embed/)([A-Za-z0-9_-]{6,})",
    re.I,
)


def _ensure_dirs() -> None:
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    (WEB_DIR / "pages").mkdir(parents=True, exist_ok=True)


def _headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    h = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15 "
            f"GenesisOpenWeb/2.0 ({UA})"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/*,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    if extra:
        h.update(extra)
    return h


def _fetch_bytes(url: str, max_bytes: int = MAX_PAGE_BYTES, timeout: int = FETCH_TIMEOUT) -> tuple[bytes, str]:
    _throttle()
    req = urllib.request.Request(url, headers=_headers())
    with urllib.request.urlopen(req, timeout=timeout) as r:
        ctype = (r.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        data = r.read(max_bytes + 1)
        if len(data) > max_bytes:
            data = data[:max_bytes]
        return data, ctype


def _fetch_text(url: str) -> str:
    data, ctype = _fetch_bytes(url)
    if "html" not in ctype and "xml" not in ctype and "text" not in ctype and ctype:
        # still try decode
        pass
    for enc in ("utf-8", "latin-1", "utf-16"):
        try:
            return data.decode(enc)
        except Exception:
            continue
    return data.decode("utf-8", errors="ignore")


def _strip_html(raw: str) -> str:
    raw = SCRIPT_RE.sub(" ", raw)
    raw = TAG_RE.sub(" ", raw)
    raw = html_lib.unescape(raw)
    raw = re.sub(r"\s+", " ", raw).strip()
    return raw


def _abs_url(base: str, maybe: str) -> str | None:
    maybe = (maybe or "").strip()
    if not maybe or maybe.startswith(("data:", "javascript:", "mailto:")):
        return None
    return urllib.parse.urljoin(base, maybe)


class _DDGParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self._in_result = False
        self._in_a = False
        self._in_snippet = False
        self._href = ""
        self._title = ""
        self._snippet = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        ad = {k: (v or "") for k, v in attrs}
        cls = ad.get("class", "")
        if tag == "div" and "result" in cls and "results_links" not in cls:
            self._in_result = True
            self._href = ""
            self._title = ""
            self._snippet = ""
        if self._in_result and tag == "a" and "result__a" in cls:
            self._in_a = True
            self._href = ad.get("href", "")
        if self._in_result and tag in ("a", "div") and "result__snippet" in cls:
            self._in_snippet = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_a:
            self._in_a = False
        if tag in ("a", "div") and self._in_snippet:
            self._in_snippet = False
        if tag == "div" and self._in_result and self._href:
            title = _strip_html(self._title)[:200]
            url = self._unwrap_ddg(self._href)
            if url and title:
                self.results.append(
                    dict(title=title, url=url, snippet=_strip_html(self._snippet)[:400])
                )
            self._in_result = False

    def handle_data(self, data: str) -> None:
        if self._in_a:
            self._title += data
        if self._in_snippet:
            self._snippet += data

    @staticmethod
    def _unwrap_ddg(href: str) -> str | None:
        if not href:
            return None
        if href.startswith("//"):
            href = "https:" + href
        # uddg redirect
        parsed = urllib.parse.urlparse(href)
        qs = urllib.parse.parse_qs(parsed.query)
        if "uddg" in qs:
            return qs["uddg"][0]
        if href.startswith("http"):
            return href
        return None


def web_search(query: str, limit: int = MAX_RESULTS) -> list[dict[str, str]]:
    """General web search via DuckDuckGo HTML — open internet, not an allowlist."""
    query = (query or "").strip()
    if not query:
        return []
    limit = max(1, min(int(limit), 15))
    out: list[dict[str, str]] = []
    # 1) DDG HTML
    try:
        body = urllib.parse.urlencode({"q": query, "b": ""}).encode()
        _throttle()
        req = urllib.request.Request(
            "https://html.duckduckgo.com/html/",
            data=body,
            headers=_headers({"Content-Type": "application/x-www-form-urlencoded"}),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=FETCH_TIMEOUT) as r:
            html = r.read(MAX_PAGE_BYTES).decode("utf-8", errors="ignore")
        p = _DDGParser()
        p.feed(html)
        out.extend(p.results[:limit])
    except Exception:
        pass
    # 2) DDG instant + related as soft results
    if len(out) < limit:
        try:
            q = urllib.parse.urlencode(
                {"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"}
            )
            _throttle()
            req = urllib.request.Request(
                f"https://api.duckduckgo.com/?{q}", headers=_headers({"Accept": "application/json"})
            )
            with urllib.request.urlopen(req, timeout=15) as r:
                data = json.load(r)
            if data.get("AbstractURL") and data.get("AbstractText"):
                out.append(
                    dict(
                        title=data.get("Heading") or query,
                        url=data["AbstractURL"],
                        snippet=data["AbstractText"][:400],
                    )
                )
            for rel in data.get("RelatedTopics") or []:
                if len(out) >= limit:
                    break
                if isinstance(rel, dict) and rel.get("FirstURL") and rel.get("Text"):
                    out.append(
                        dict(
                            title=rel["Text"][:80],
                            url=rel["FirstURL"],
                            snippet=rel["Text"][:400],
                        )
                    )
        except Exception:
            pass
    # 3) Wikipedia opensearch as extra hits (still the open web)
    if len(out) < limit:
        try:
            q = urllib.parse.urlencode(
                {
                    "action": "opensearch",
                    "search": query,
                    "limit": "5",
                    "namespace": "0",
                    "format": "json",
                }
            )
            _throttle()
            req = urllib.request.Request(
                f"https://en.wikipedia.org/w/api.php?{q}",
                headers=_headers({"Accept": "application/json"}),
            )
            with urllib.request.urlopen(req, timeout=15) as r:
                data = json.load(r)
            titles = data[1] if isinstance(data, list) and len(data) > 1 else []
            urls = data[3] if isinstance(data, list) and len(data) > 3 else []
            descs = data[2] if isinstance(data, list) and len(data) > 2 else []
            for i, title in enumerate(titles):
                if len(out) >= limit:
                    break
                out.append(
                    dict(
                        title=str(title),
                        url=str(urls[i]) if i < len(urls) else f"https://en.wikipedia.org/wiki/{urllib.parse.quote(str(title))}",
                        snippet=str(descs[i]) if i < len(descs) else "",
                    )
                )
        except Exception:
            pass
    # dedupe by url; prefer real external pages over DDG category stubs
    seen = set()
    uniq = []
    weak = []
    for hit in out:
        u = hit.get("url") or ""
        if not u or u in seen:
            continue
        seen.add(u)
        if "duckduckgo.com/" in u:
            weak.append(hit)
        else:
            uniq.append(hit)
    for hit in weak:
        if len(uniq) >= limit:
            break
        uniq.append(hit)
    return uniq[:limit]


def fetch_page(url: str) -> dict[str, Any]:
    """Fetch any public HTTP(S) page — text, images, video refs."""
    _ensure_dirs()
    # Skip DDG interstitial/category stubs — resolve only real destinations.
    if "duckduckgo.com/" in (url or "") and "uddg=" not in url:
        raise RuntimeError("skip ddg stub")
    html = _fetch_text(url)
    title_m = TITLE_RE.search(html) or OG_TITLE_RE.search(html)
    title = _strip_html(title_m.group(1) if title_m else url)[:200]
    desc_m = OG_DESC_RE.search(html)
    desc = html_lib.unescape(desc_m.group(1)) if desc_m else ""
    text = _strip_html(html)
    if desc and desc not in text:
        text = desc + " " + text
    # images
    img_urls: list[str] = []
    for m in OG_IMG_RE.finditer(html):
        u = _abs_url(url, m.group(1))
        if u:
            img_urls.append(u)
    for m in IMG_SRC_RE.finditer(html):
        u = _abs_url(url, m.group(1))
        if u and not any(x in u.lower() for x in ("1x1", "pixel", "spacer", ".svg", "icon")):
            img_urls.append(u)
        if len(img_urls) >= MAX_IMAGES * 3:
            break
    # videos
    videos: list[str] = []
    for m in OG_VIDEO_RE.finditer(html):
        u = _abs_url(url, m.group(1))
        if u:
            videos.append(u)
    for m in YT_ID_RE.finditer(html):
        videos.append(f"https://www.youtube.com/watch?v={m.group(1)}")
    # unique preserve order
    def _dedupe(xs: list[str]) -> list[str]:
        s, o = set(), []
        for x in xs:
            if x not in s:
                s.add(x)
                o.append(x)
        return o

    img_urls = _dedupe(img_urls)[: MAX_IMAGES * 2]
    videos = _dedupe(videos)[:8]
    # persist page text
    digest = hashlib.sha1(url.encode()).hexdigest()[:16]
    page_path = WEB_DIR / "pages" / f"{digest}.txt"
    page_path.write_text(f"URL: {url}\nTITLE: {title}\n\n{text[:50000]}", encoding="utf-8")
    return dict(
        title=title,
        url=url,
        text=text[:20000],
        images=img_urls,
        videos=videos,
        path=str(page_path),
    )


def download_image(url: str) -> dict[str, str] | None:
    """Download an image into public/web so the UI can show what Genesis saw."""
    _ensure_dirs()
    try:
        data, ctype = _fetch_bytes(url, max_bytes=MAX_IMG_BYTES, timeout=20)
    except Exception:
        return None
    if len(data) < 80:
        return None
    ext = ".jpg"
    if "png" in ctype or url.lower().endswith(".png"):
        ext = ".png"
    elif "webp" in ctype or url.lower().endswith(".webp"):
        ext = ".webp"
    elif "gif" in ctype:
        ext = ".gif"
    elif data[:3] == b"\xff\xd8\xff":
        ext = ".jpg"
    elif data[:8] == b"\x89PNG\r\n\x1a\n":
        ext = ".png"
    name = hashlib.sha1(url.encode()).hexdigest()[:20] + ext
    dest = IMG_DIR / name
    try:
        dest.write_bytes(data)
    except OSError:
        return None
    return dict(url=url, local=f"/web/{name}", path=str(dest), bytes=str(len(data)))


def youtube_oembed(url: str) -> dict[str, str] | None:
    try:
        q = urllib.parse.urlencode({"url": url, "format": "json"})
        _throttle()
        req = urllib.request.Request(
            f"https://www.youtube.com/oembed?{q}",
            headers=_headers({"Accept": "application/json"}),
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.load(r)
        return dict(
            title=str(data.get("title") or "youtube"),
            author=str(data.get("author_name") or ""),
            thumb=str(data.get("thumbnail_url") or ""),
            url=url,
            text=f"Video: {data.get('title')} by {data.get('author_name')}. URL: {url}",
        )
    except Exception:
        return None


def youtube_search(query: str, limit: int = 3) -> list[dict[str, str]]:
    """Find videos via open web search, then oEmbed for title/thumb."""
    hits = web_search(f"site:youtube.com {query}", limit=limit + 2)
    out = []
    for h in hits:
        url = h.get("url") or ""
        if not YT_ID_RE.search(url):
            continue
        meta = youtube_oembed(url) or dict(
            title=h.get("title") or "video",
            author="",
            thumb="",
            url=url,
            text=h.get("snippet") or h.get("title") or url,
        )
        out.append(meta)
        if len(out) >= limit:
            break
    return out


def commons_images(query: str, limit: int = 4) -> list[dict[str, str]]:
    """Wikimedia Commons image search — open media."""
    q = urllib.parse.urlencode(
        {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": "6",
            "gsrlimit": str(max(1, min(limit, 8))),
            "prop": "imageinfo",
            "iiprop": "url|mime|size",
            "iiurlwidth": "640",
        }
    )
    try:
        _throttle()
        req = urllib.request.Request(
            f"https://commons.wikimedia.org/w/api.php?{q}",
            headers=_headers({"Accept": "application/json"}),
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.load(r)
    except Exception:
        return []
    out = []
    for p in ((data.get("query") or {}).get("pages") or {}).values():
        info = (p.get("imageinfo") or [{}])[0]
        url = info.get("thumburl") or info.get("url")
        if not url:
            continue
        mime = (info.get("mime") or "").lower()
        if not mime.startswith("image/"):
            continue
        out.append(dict(title=p.get("title") or query, url=url, source="commons"))
    return out[:limit]


def commons_videos(query: str, limit: int = 4) -> list[dict[str, str]]:
    """Wikimedia Commons video file search — open media for world sight.

    Prefer small webm/ogv files (sortable by size) so ffmpeg can sample frames
    without downloading multi‑hundred‑MB masters.
    """
    max_clip = int(__import__("os").environ.get("GENESIS_SIGHT_CLIP_BYTES", str(3_000_000)))
    # filetype:video is flaky / rate-limited; webm|ogv keywords work on Commons search.
    searches = [
        f"{query} webm",
        f"{query} ogv",
        f"{query} video",
    ]
    scored: list[tuple[int, dict[str, str]]] = []
    seen_urls: set[str] = set()
    for gsrsearch in searches:
        q = urllib.parse.urlencode(
            {
                "action": "query",
                "format": "json",
                "generator": "search",
                "gsrsearch": gsrsearch,
                "gsrnamespace": "6",
                "gsrlimit": str(max(4, min(limit + 4, 12))),
                "prop": "imageinfo",
                "iiprop": "url|mime|size|thumburl",
                "iiurlwidth": "320",
            }
        )
        try:
            _throttle()
            req = urllib.request.Request(
                f"https://commons.wikimedia.org/w/api.php?{q}",
                headers=_headers({"Accept": "application/json"}),
            )
            with urllib.request.urlopen(req, timeout=25) as r:
                data = json.load(r)
        except Exception:
            continue
        for p in ((data.get("query") or {}).get("pages") or {}).values():
            info = (p.get("imageinfo") or [{}])[0]
            url = info.get("url")
            mime = (info.get("mime") or "").lower()
            if not url or url in seen_urls:
                continue
            is_video = mime.startswith("video/") or mime in {"application/ogg"} or str(url).lower().endswith(
                (".webm", ".ogv", ".mp4", ".mpeg", ".mpg")
            )
            if not is_video:
                continue
            try:
                size = int(info.get("size") or 0)
            except Exception:
                size = 0
            # Soft cap: allow a bit over download budget; we truncate on fetch.
            if size and size > max(max_clip * 4, 12_000_000):
                continue
            seen_urls.add(url)
            scored.append(
                (
                    size if size > 0 else 50_000_000,
                    dict(
                        title=str(p.get("title") or query).replace("File:", ""),
                        url=url,
                        thumb=str(info.get("thumburl") or ""),
                        mime=mime,
                        source="commons",
                        size=str(size),
                        text=f"Commons video: {p.get('title') or query}. URL: {url}",
                    ),
                )
            )
        if len(scored) >= limit * 2:
            break
    scored.sort(key=lambda x: x[0])
    return [row for _, row in scored[:limit]]


def archive_videos(query: str, limit: int = 3) -> list[dict[str, str]]:
    """Internet Archive movie search (open)."""
    q = urllib.parse.urlencode(
        {
            "q": f"({query}) AND mediatype:movies",
            "fl[]": "identifier,title",
            "rows": str(max(1, min(limit + 2, 8))),
            "page": "1",
            "output": "json",
        },
        doseq=True,
    )
    try:
        _throttle()
        req = urllib.request.Request(
            f"https://archive.org/advancedsearch.php?{q}",
            headers=_headers({"Accept": "application/json"}),
        )
        with urllib.request.urlopen(req, timeout=25) as r:
            data = json.load(r)
    except Exception:
        return []
    out: list[dict[str, str]] = []
    for d in ((data.get("response") or {}).get("docs") or [])[:limit]:
        ident = d.get("identifier")
        if not ident:
            continue
        out.append(
            dict(
                title=str(d.get("title") or ident)[:80],
                url=f"https://archive.org/download/{ident}/",
                identifier=str(ident),
                source="archive",
                thumb="",
                text=f"Archive movie: {d.get('title') or ident}",
            )
        )
    return out


def open_internet_research(topic: str, want_pages: int = 5) -> dict[str, Any]:
    """Full open-web research pack: search → pages → images → videos."""
    _ensure_dirs()
    topic = (topic or "").strip() or "world"
    hits = web_search(topic, limit=max(want_pages, 6))
    pages: list[dict[str, Any]] = []
    images: list[dict[str, str]] = []
    videos: list[dict[str, str]] = []

    for hit in hits[:want_pages]:
        url = hit.get("url") or ""
        if not url.startswith("http"):
            continue
        try:
            page = fetch_page(url)
            # Prefer page text; fall back to snippet
            if len(page.get("text") or "") < 80:
                page["text"] = (hit.get("snippet") or "") + " " + (page.get("text") or "")
            pages.append(page)
            for iu in (page.get("images") or [])[:2]:
                saved = download_image(iu)
                if saved:
                    images.append(saved)
            for vu in (page.get("videos") or [])[:2]:
                if "youtube" in vu or "youtu.be" in vu:
                    meta = youtube_oembed(vu)
                    if meta:
                        videos.append(meta)
                        if meta.get("thumb"):
                            saved = download_image(meta["thumb"])
                            if saved:
                                images.append(saved)
                else:
                    videos.append(dict(title="video", url=vu, text=f"Video resource at {vu}"))
        except Exception as e:
            pages.append(
                dict(
                    title=hit.get("title") or url,
                    url=url,
                    text=f"{hit.get('snippet') or ''} (fetch soft-fail: {e})",
                    images=[],
                    videos=[],
                )
            )

    # Explicit media passes
    try:
        for im in commons_images(topic, limit=MAX_IMAGES):
            saved = download_image(im["url"])
            if saved:
                saved["title"] = im.get("title") or topic
                images.append(saved)
    except Exception:
        pass
    try:
        videos.extend(youtube_search(topic, limit=3))
        for v in videos[-3:]:
            if v.get("thumb"):
                saved = download_image(v["thumb"])
                if saved:
                    images.append(saved)
    except Exception:
        pass
    # Open Commons videos (downloadable) — world sight can decode frames.
    try:
        for cv in commons_videos(topic, limit=2):
            videos.append(cv)
            if cv.get("thumb"):
                saved = download_image(cv["thumb"])
                if saved:
                    images.append(saved)
    except Exception:
        pass

    # Flatten text corpus for absorb
    arts: list[dict[str, str]] = []
    for p in pages:
        arts.append(
            dict(
                title=p.get("title") or topic,
                text=p.get("text") or "",
                source=f"web:{p.get('url', '')}",
                url=p.get("url") or "",
            )
        )
    for v in videos:
        art = dict(
            title=f"video:{(v.get('title') or 'clip')[:60]}",
            text=v.get("text") or f"Video {v.get('url')}",
            source="web:video",
            url=v.get("url") or "",
            kind="video",
        )
        # If Commons gave a direct file URL, stage a tiny clip for frame decode.
        url = art["url"]
        if v.get("source") == "commons" and url.startswith("http") and not url.endswith("/"):
            try:
                from .world_sight import download_clip

                (WEB_DIR / "clips").mkdir(parents=True, exist_ok=True)
                stem = hashlib.sha1(url.encode()).hexdigest()[:16]
                ext = ".webm"
                low = url.lower()
                for e in (".mp4", ".webm", ".ogv", ".mpeg", ".mpg"):
                    if e in low:
                        ext = e
                        break
                dest = WEB_DIR / "clips" / f"{stem}{ext}"
                got = download_clip(url, dest)
                if got:
                    art["clip_path"] = str(got)
                    art["path"] = str(got)
            except Exception:
                pass
        arts.append(art)
    if not arts:
        arts.append(
            dict(
                title=f"web-search:{topic}",
                text=f"Open web search for {topic} returned no fetchable pages this round; will retry.",
                source="web:empty",
                url="",
            )
        )

    return dict(
        topic=topic,
        hits=hits,
        pages=pages,
        images=images[: MAX_IMAGES * 2],
        videos=videos[:8],
        articles=arts,
    )
