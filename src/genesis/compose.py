"""Episode binding + compositional answers — no LLM.

New questions are answered by recombining stored encounters and explicit RELATE
links, with provenance. If parents cannot be cited, we refuse to invent.
"""
from __future__ import annotations

import re
from typing import Any

# Property ← cues found in labels/details. Artificial stand-in for schema slots.
_FEATURE_CUES: dict[str, tuple[str, ...]] = {
    "wet": ("wet", "water", "rain", "ocean", "sea", "river", "foam", "wave", "waves", "liquid", "soak"),
    "dry": ("dry", "arid", "dust", "parched"),
    "hot": ("hot", "heat", "warm", "fire", "flame", "burn", "burning", "campfire"),
    "cold": ("cold", "snow", "ice", "freeze", "chill", "frost"),
    "dangerous": ("danger", "dangerous", "burn", "burning", "sharp", "storm", "risk", "hazard"),
    "quiet": ("quiet", "still", "calm", "soft", "hush", "rooted"),
    "loud": ("loud", "drumming", "crash", "roar", "thunder"),
    "moving": ("moving", "motion", "wave", "waves", "flow", "falling", "arc", "rhythm"),
    "bright": ("bright", "sun", "light", "glow", "yellow", "day"),
    "dark": ("dark", "night", "dim", "shade", "black"),
    "living": ("living", "tree", "trees", "forest", "bird", "body", "grow"),
    "water": ("water", "ocean", "sea", "river", "rain", "lake", "foam", "wave"),
    "fire": ("fire", "flame", "campfire", "burn"),
    "place": ("beach", "forest", "home", "mountain", "city", "sky", "ocean"),
}

_LINK_CAP = 400


def _trim_links(links: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prefer taught/schema links when capping — auto shares must not evict them."""
    taught = [L for L in links if str(L.get("kind") or "") in {"taught", "schema"}]
    auto = [L for L in links if str(L.get("kind") or "") not in {"taught", "schema"}]
    taught = taught[-220:]
    room = max(0, _LINK_CAP - len(taught))
    return taught + auto[-room:]


def extract_features(label: str, detail: str = "") -> list[str]:
    blob = f"{label} {detail}".lower()
    hits: list[str] = []
    for feat, cues in _FEATURE_CUES.items():
        if any(re.search(rf"\b{re.escape(c)}\b", blob) for c in cues):
            hits.append(feat)
    # Label itself can be a feature/token.
    lab = re.sub(r"[^a-z0-9\-]+", " ", (label or "").lower()).strip()
    if lab and lab not in hits and len(lab) <= 32:
        hits.append(lab)
    return hits


def _episode_key(ep: dict[str, Any]) -> str:
    return f"{ep.get('label', '')}|{str(ep.get('detail') or '')[:48]}"


def tag_experience(ep: dict[str, Any]) -> dict[str, Any]:
    out = dict(ep)
    feats = extract_features(str(out.get("label") or ""), str(out.get("detail") or ""))
    out["features"] = feats
    return out


def ensure_experience_links(core: Any) -> list[dict[str, Any]]:
    """Build/refresh soft links from shared features across recent experiences."""
    links = list(getattr(core, "experience_links", None) or [])
    exps = [tag_experience(e) for e in list(getattr(core, "experiences", None) or [])]
    # Index by label → features
    by_label: dict[str, set[str]] = {}
    for e in exps:
        lab = str(e.get("label") or "").lower().strip()
        if not lab:
            continue
        by_label.setdefault(lab, set()).update(e.get("features") or [])

    labels = sorted(by_label)
    existing = {
        (str(L.get("a") or ""), str(L.get("b") or ""), str(L.get("rel") or ""))
        for L in links
    }
    for i, a in enumerate(labels):
        fa = by_label[a]
        for b in labels[i + 1 :]:
            shared = fa & by_label[b]
            # Ignore trivial self-name overlap only
            shared = {s for s in shared if s not in {a, b}}
            if len(shared) < 1:
                continue
            for rel_a_b in ((a, b), (b, a)):
                key = (rel_a_b[0], rel_a_b[1], "shares")
                if key in existing:
                    continue
                links.append(
                    dict(
                        a=rel_a_b[0],
                        b=rel_a_b[1],
                        rel="shares",
                        via=sorted(shared)[:6],
                        step=int(getattr(core, "steps", 0) or 0),
                        kind="auto",
                    )
                )
                existing.add(key)
    # Seed a few schema-like property links from features present in catalog.
    property_seeds = (
        ("water", "wet", "tends-to"),
        ("rain", "wet", "tends-to"),
        ("ocean", "water", "has"),
        ("river", "water", "has"),
        ("fire", "hot", "tends-to"),
        ("fire", "dangerous", "tends-to"),
        ("snow", "cold", "tends-to"),
        ("forest", "living", "has"),
        ("forest", "quiet", "tends-to"),
    )
    present_feats = set()
    for feats in by_label.values():
        present_feats |= feats
    present_feats |= set(by_label)
    for a, b, rel in property_seeds:
        if a not in present_feats and a not in by_label:
            continue
        if b not in present_feats and b not in by_label and b not in _FEATURE_CUES:
            continue
        key = (a, b, rel)
        if key in existing:
            continue
        links.append(
            dict(a=a, b=b, rel=rel, via=[a, b], step=int(getattr(core, "steps", 0) or 0), kind="schema")
        )
        existing.add(key)

    links = _trim_links(links)
    core.experience_links = links
    # Write features back onto live experience dicts when missing.
    for e in getattr(core, "experiences", None) or []:
        if not e.get("features"):
            e["features"] = extract_features(str(e.get("label") or ""), str(e.get("detail") or ""))
    return links


def record_link(
    core: Any,
    a: str,
    b: str,
    rel: str = "relates",
    *,
    via: list[str] | None = None,
    kind: str = "taught",
) -> dict[str, Any]:
    a = (a or "").strip().lower()[:48]
    b = (b or "").strip().lower()[:48]
    rel = (rel or "relates").strip().lower()[:32]
    if not a or not b or a == b:
        return {}
    ensure_experience_links(core)
    links = list(getattr(core, "experience_links", None) or [])
    entry = dict(
        a=a,
        b=b,
        rel=rel,
        via=list(via or [a, b])[:8],
        step=int(getattr(core, "steps", 0) or 0),
        kind=kind,
    )
    # Drop older duplicate of the same taught edge.
    links = [
        L
        for L in links
        if not (
            str(L.get("a") or "") == a
            and str(L.get("b") or "") == b
            and str(L.get("rel") or "") == rel
        )
    ]
    links.append(entry)
    core.experience_links = _trim_links(links)
    learnings = list(getattr(core, "learnings", None) or [])
    learnings.append(
        dict(
            step=int(getattr(core, "steps", 0) or 0),
            kind="relate",
            plain=f"Linked {a} -{rel}-> {b}",
        )
    )
    core.learnings = learnings[-60:]
    return entry


def _find_episodes(core: Any, name: str) -> list[dict[str, Any]]:
    name = (name or "").lower().strip()
    if not name:
        return []
    hits: list[dict[str, Any]] = []
    for e in reversed(list(getattr(core, "experiences", None) or [])):
        lab = str(e.get("label") or "").lower()
        feats = e.get("features") or extract_features(lab, str(e.get("detail") or ""))
        blob = f"{lab} {e.get('detail', '')}".lower()
        if lab == name or name in feats or re.search(rf"\b{re.escape(name)}\b", blob):
            hits.append(tag_experience(e))
        if len(hits) >= 6:
            break
    return hits


def _plain(detail: str, limit: int = 110) -> str:
    s = re.sub(r"\s+", " ", str(detail or "")).strip()
    if len(s) <= limit:
        return s
    cut = s[: limit - 1]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut + "…"


def compose_aspect(core: Any, topic: str, aspect: str) -> dict[str, Any] | None:
    """Compose an is-it-X answer from ≥1 bridge across linked encounters.

    Returns dict with answer/parents/confidence, or None if we must refuse.
    """
    topic = (topic or "").strip().lower()
    aspect = (aspect or "").strip().lower()
    aspect = re.sub(r"^(a|an|the)\s+", "", aspect)
    aspect = aspect.strip(" ?.!")
    if not topic or not aspect:
        return None

    # Normalize aspect to a feature key when possible.
    aspect_feat = aspect
    for feat, cues in _FEATURE_CUES.items():
        if aspect == feat or aspect in cues:
            aspect_feat = feat
            break
    first = aspect.split()[0] if aspect.split() else aspect
    for feat, cues in _FEATURE_CUES.items():
        if first == feat or first in cues:
            aspect_feat = feat
            break

    ensure_experience_links(core)
    topic_eps = _find_episodes(core, topic)
    if not topic_eps:
        return None
    topic_ep = topic_eps[0]
    topic_feats = set(topic_ep.get("features") or [])

    parents: list[dict[str, str]] = []
    # Direct evidence in the topic encounter itself.
    topic_blob = f"{topic_ep.get('label', '')} {topic_ep.get('detail', '')}".lower()
    if aspect_feat in topic_feats or re.search(rf"\b{re.escape(first)}\b", topic_blob):
        parents.append(
            dict(
                label=str(topic_ep.get("label") or topic),
                detail=_plain(str(topic_ep.get("detail") or "")),
                role="direct",
            )
        )

    # Bridge via substance features + directed links: topic → mid → aspect.
    # Do NOT use place↔place auto "shares" (that invents ocean→quiet via forest).
    links = list(getattr(core, "experience_links", None) or [])
    bridge_mids: list[str] = []
    for L in links:
        a, b, rel = str(L.get("a") or ""), str(L.get("b") or ""), str(L.get("rel") or "")
        if a == topic and b not in {aspect_feat, first, aspect} and rel in {
            "has",
            "tends-to",
            "is",
            "relates",
        }:
            bridge_mids.append(b)

    # Substance mids = features tagged on the topic episode + explicit has/tends-to targets.
    placeish = {
        "beach",
        "forest",
        "home",
        "mountain",
        "city",
        "sky",
        "ocean",
        "bird",
        "place",
        "friend",
        "friendship",
    }
    candidate_mids: list[str] = []
    for mid in list(topic_feats) + bridge_mids:
        mid = str(mid).lower()
        if not mid or mid == topic or mid in {aspect_feat, first, aspect}:
            continue
        # Other places are not valid mids unless explicitly linked has/tends-to/is.
        if mid in placeish and mid not in bridge_mids:
            continue
        if mid not in candidate_mids:
            candidate_mids.append(mid)

    for mid in candidate_mids:
        linked_to_aspect = any(
            str(L.get("a") or "") == mid
            and str(L.get("b") or "") in {aspect_feat, first}
            and str(L.get("rel") or "") in {"tends-to", "is", "has", "relates"}
            for L in links
        )
        # Schema-only hop: ocean-has-water + water-tends-to-wet
        if linked_to_aspect:
            parents.append(
                dict(label=mid, detail=f"linked {mid} → {aspect_feat}", role="schema")
            )
        # Only canonical mid episodes (label == mid). Prevents rain/snow being used
        # as a water-bridge just because they also happen to be tagged quiet/wet.
        mid_eps = [
            e
            for e in _find_episodes(core, mid)
            if str(e.get("label") or "").lower() == mid
            or str(e.get("label") or "").lower().endswith("/" + mid)
            or str(e.get("label") or "").lower().endswith("-" + mid)
        ]
        for me in mid_eps[:2]:
            me_feats = set(me.get("features") or [])
            me_blob = f"{me.get('label', '')} {me.get('detail', '')}".lower()
            carries_aspect = (
                aspect_feat in me_feats
                or linked_to_aspect
                or re.search(rf"\b{re.escape(first)}\b", me_blob)
            )
            if not carries_aspect:
                continue
            parents.append(
                dict(
                    label=str(me.get("label") or mid),
                    detail=_plain(str(me.get("detail") or mid)),
                    role="bridge",
                )
            )
            break
        if len([p for p in parents if p.get("role") != "direct"]) >= 2:
            break

    # Explicit taught/schema link topic → aspect (scan newest first).
    for L in reversed(links):
        if str(L.get("a") or "") == topic and str(L.get("b") or "") in {
            aspect_feat,
            first,
            aspect,
        }:
            parents.append(
                dict(
                    label=f"{topic}-{L.get('rel')}-{L.get('b')}",
                    detail=f"taught link {topic} -{L.get('rel')}-> {L.get('b')}",
                    role="taught",
                )
            )
            break

    # Dedup parents by label
    seen: set[str] = set()
    uniq: list[dict[str, str]] = []
    for p in parents:
        k = p.get("label") or ""
        if k in seen:
            continue
        seen.add(k)
        uniq.append(p)
    parents = uniq

    # Need a real composition: either direct+bridge, or ≥2 bridges/links, or taught.
    roles = {p.get("role") for p in parents}
    strong = (
        ("direct" in roles and len(parents) >= 1 and aspect_feat in topic_feats)
        or ("taught" in roles)
        or (len(parents) >= 2)
        or ("bridge" in roles and "schema" in roles)
        or ("bridge" in roles and aspect_feat in topic_feats)
    )
    if not parents or not strong:
        return None

    cites = "; ".join(f"{p['label']} ({p['detail']})" for p in parents[:3])
    if "taught" in roles or aspect_feat in topic_feats or any(
        p.get("role") in {"bridge", "schema", "direct"} for p in parents
    ):
        answer = (
            f"Composed from what I've bound: {topic} likely {aspect_feat}. "
            f"Parents: {cites}. "
            f"Not a free invention — those encounters were linked."
        )
        return dict(
            answer=answer,
            topic=topic,
            aspect=aspect_feat,
            parents=parents[:4],
            confidence="composed",
        )
    return None


def parse_relate_line(text: str) -> tuple[str, str, str] | None:
    """Parse RELATE a -rel-> b   or   RELATE a -> b   or   LINK a to b as rel."""
    t = str(text or "").strip()
    m = re.search(
        r"\bRELATE\s+([A-Za-z0-9][\w\-]{0,40})\s*-([A-Za-z][\w\-]{0,24})->\s*([A-Za-z0-9][\w\-]{0,40})",
        t,
        flags=re.I,
    )
    if m:
        return m.group(1).lower(), m.group(3).lower(), m.group(2).lower()
    m = re.search(
        r"\bRELATE\s+([A-Za-z0-9][\w\-]{0,40})\s*->\s*([A-Za-z0-9][\w\-]{0,40})",
        t,
        flags=re.I,
    )
    if m:
        return m.group(1).lower(), m.group(2).lower(), "relates"
    m = re.search(
        r"\bLINK\s+([A-Za-z0-9][\w\-]{0,40})\s+to\s+([A-Za-z0-9][\w\-]{0,40})"
        r"(?:\s+as\s+([A-Za-z][\w\-]{0,24}))?",
        t,
        flags=re.I,
    )
    if m:
        return m.group(1).lower(), m.group(2).lower(), (m.group(3) or "relates").lower()
    return None
