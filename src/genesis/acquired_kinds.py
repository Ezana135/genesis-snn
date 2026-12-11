"""Acquired relation kinds inside the Genesis substrate.

Experience of a novel surface (not a hardcoded schema verb) registers a kind.
Completed chains induce transitivity. Transfer uses that property on new entities.
This lives on the live Genesis core — not Cognon SQLite theater.
"""

from __future__ import annotations

import hashlib
import re
import time
from typing import Any


_RESERVED = {
    "is", "are", "was", "were", "be", "been", "am", "has", "have", "had",
    "can", "could", "would", "should", "will", "do", "does", "did",
    "means", "mean", "causes", "cause", "requires", "require", "enables",
    "enable", "owns", "own", "used", "located", "contains", "contain",
    "includes", "include", "likes", "like", "needs", "need", "makes", "make",
    "gets", "get", "sees", "see", "knows", "know", "thinks", "think",
    "says", "say", "tells", "tell", "asks", "ask", "teaches", "teach",
    "learns", "learn", "remembers", "remember", "inside", "within", "before",
    "after", "part", "same", "different", "relates", "relate", "link", "links",
    "shares", "tends-to", "has", "about", "from", "with", "into", "onto",
}


def kind_id_for_surface(surface: str) -> str:
    norm = (surface or "").strip().casefold()
    return "Rel_" + hashlib.sha256(norm.encode()).hexdigest()[:12]


def _ensure(core: Any) -> dict[str, Any]:
    blob = getattr(core, "acquired_kinds", None)
    if not isinstance(blob, dict):
        blob = {"kinds": {}, "edges": [], "chains": []}
        core.acquired_kinds = blob
    blob.setdefault("kinds", {})
    blob.setdefault("edges", [])
    blob.setdefault("chains", [])
    return blob


def snapshot(core: Any) -> dict[str, Any]:
    return dict(_ensure(core))


def restore(core: Any, blob: dict[str, Any] | None) -> None:
    if not isinstance(blob, dict):
        core.acquired_kinds = {"kinds": {}, "edges": [], "chains": []}
        return
    core.acquired_kinds = {
        "kinds": dict(blob.get("kinds") or {}),
        "edges": list(blob.get("edges") or [])[-5000:],
        "chains": list(blob.get("chains") or [])[-2000:],
    }


def ensure_kind(core: Any, surface: str, evidence: str = "") -> dict[str, Any]:
    blob = _ensure(core)
    surface = surface.strip().casefold()
    kid = kind_id_for_surface(surface)
    kind = blob["kinds"].get(kid)
    if kind:
        if evidence and evidence not in kind.get("evidence", []):
            kind.setdefault("evidence", []).append(evidence)
        return kind
    kind = {
        "kind_id": kid,
        "surface": surface,
        "transitive": False,
        "supporting_chains": 0,
        "evidence": [evidence] if evidence else [],
        "origin": "acquired_from_experience",
        "created_ms": int(time.time() * 1000),
        "induced_ms": 0,
    }
    blob["kinds"][kid] = kind
    return kind


def observe_edge(core: Any, surface: str, a: str, b: str, evidence: str = "") -> dict[str, Any]:
    a = a.strip().casefold()
    b = b.strip().casefold()
    surface = surface.strip().casefold()
    if not a or not b or a == b or surface in _RESERVED:
        return {"ok": False, "reason": "invalid"}
    kind = ensure_kind(core, surface, evidence)
    blob = _ensure(core)
    edge = {
        "kind_id": kind["kind_id"],
        "a": a,
        "b": b,
        "evidence": evidence,
        "step": int(getattr(core, "steps", 0) or 0),
    }
    # de-dupe
    blob["edges"] = [
        e
        for e in blob["edges"]
        if not (
            e.get("kind_id") == kind["kind_id"]
            and e.get("a") == a
            and e.get("b") == b
        )
    ]
    blob["edges"].append(edge)
    blob["edges"] = blob["edges"][-5000:]
    induced = _maybe_induce_transitivity(core, kind["kind_id"], evidence)
    kind = blob["kinds"][kind["kind_id"]]
    # Also record as taught episode link so compose catalog stays coherent.
    try:
        from .compose import record_link

        record_link(core, a, b, kind["kind_id"], kind="acquired")
    except Exception:
        pass
    try:
        core._save_needed = True
    except Exception:
        pass
    return {
        "ok": True,
        "kind_id": kind["kind_id"],
        "surface": kind["surface"],
        "transitive": bool(kind.get("transitive")),
        "supporting_chains": int(kind.get("supporting_chains") or 0),
        "induced": induced,
        "was_preprogrammed_type": False,
    }


def _maybe_induce_transitivity(core: Any, kind_id: str, evidence: str) -> dict[str, Any] | None:
    blob = _ensure(core)
    kind = blob["kinds"].get(kind_id)
    if not kind:
        return None
    edges = [e for e in blob["edges"] if e.get("kind_id") == kind_id]
    forward: dict[str, list[str]] = {}
    edge_set = set()
    for e in edges:
        forward.setdefault(e["a"], []).append(e["b"])
        edge_set.add((e["a"], e["b"]))
    new_chains = 0
    for a, mids in forward.items():
        for mid in mids:
            for c in forward.get(mid, []):
                if a == c or (a, c) not in edge_set:
                    continue
                chain_id = f"{kind_id}:{a}:{mid}:{c}"
                if any(ch.get("id") == chain_id for ch in blob["chains"]):
                    continue
                blob["chains"].append(
                    {
                        "id": chain_id,
                        "kind_id": kind_id,
                        "a": a,
                        "b": mid,
                        "c": c,
                        "evidence": evidence,
                        "step": int(getattr(core, "steps", 0) or 0),
                    }
                )
                new_chains += 1
    blob["chains"] = blob["chains"][-2000:]
    supporting = sum(1 for ch in blob["chains"] if ch.get("kind_id") == kind_id)
    kind["supporting_chains"] = supporting
    induced_now = False
    if not kind.get("transitive") and supporting >= 2:
        kind["transitive"] = True
        kind["induced_ms"] = int(time.time() * 1000)
        induced_now = True
        learnings = list(getattr(core, "learnings", None) or [])
        learnings.append(
            dict(
                step=int(getattr(core, "steps", 0) or 0),
                kind="acquired_kind",
                plain=(
                    f"Induced transitivity on acquired relation "
                    f"'{kind.get('surface')}' ({kind_id}) from {supporting} chains"
                ),
            )
        )
        core.learnings = learnings[-60:]
    if not induced_now and not new_chains:
        return None
    return {
        "property": "transitive",
        "induced": induced_now,
        "supporting_chains": supporting,
        "kind_id": kind_id,
        "surface": kind.get("surface"),
    }


def query_path(core: Any, surface: str, a: str, b: str) -> dict[str, Any]:
    """Ask whether a relates to b under an acquired kind (direct or induced transitive)."""
    a = a.strip().casefold()
    b = b.strip().casefold()
    surface = surface.strip().casefold()
    blob = _ensure(core)
    kid = kind_id_for_surface(surface)
    kind = blob["kinds"].get(kid)
    if not kind:
        return {"status": "unknown", "reason": "unknown_kind", "rules": []}
    edges = [(e["a"], e["b"]) for e in blob["edges"] if e.get("kind_id") == kid]
    edge_set = set(edges)
    if (a, b) in edge_set:
        return {
            "status": "yes",
            "rules": ["acquired_relation_kind", "direct_fact"],
            "kind_id": kid,
            "transitive": bool(kind.get("transitive")),
        }
    if not kind.get("transitive"):
        return {
            "status": "unknown",
            "rules": ["acquired_relation_kind"],
            "kind_id": kid,
            "transitive": False,
        }
    # BFS transitive
    forward: dict[str, list[str]] = {}
    for s, t in edges:
        forward.setdefault(s, []).append(t)
    seen = {a}
    queue = [a]
    while queue:
        cur = queue.pop(0)
        for nxt in forward.get(cur, []):
            if nxt == b:
                return {
                    "status": "yes",
                    "rules": [
                        "acquired_relation_kind",
                        "acquired_transitivity",
                        "typed_relation_path",
                    ],
                    "kind_id": kid,
                    "transitive": True,
                }
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
            if len(seen) > 256:
                break
    return {
        "status": "unknown",
        "rules": ["acquired_relation_kind", "acquired_transitivity"],
        "kind_id": kid,
        "transitive": True,
    }


_TEACH_RE = re.compile(
    r"^([A-Za-z][A-Za-z0-9_']{0,40})\s+([a-z][a-z]{2,24})\s+([A-Za-z][A-Za-z0-9_']{0,40})\s*[.!?]?$"
)
_QUERY_RE = re.compile(
    r"^does\s+([A-Za-z][A-Za-z0-9_' -]{0,40})\s+([a-z][a-z]{2,24})\s+([A-Za-z][A-Za-z0-9_' -]{0,40})\s*\??$",
    re.I,
)


def try_handle(core: Any, text: str) -> dict[str, Any] | None:
    """Production entry: founder/teacher English for acquired kinds."""
    raw = (text or "").strip()
    if not raw or raw.startswith("TEACHING"):
        return None
    m = _QUERY_RE.match(raw)
    if m:
        sub, verb, obj = m.group(1).strip(), m.group(2).casefold(), m.group(3).strip()
        if verb in _RESERVED:
            return None
        result = query_path(core, verb, sub, obj)
        # Drive the spike fabric with the query tokens so the map lights for real.
        try:
            core.absorb_text(f"{sub} {verb} {obj}", source="acquired_kind_query")
            for _ in range(3):
                core.tick(grow=False)
        except Exception:
            pass
        status = result.get("status")
        if status == "yes":
            answer = (
                f"Yes — {sub} {verb} {obj}, via acquired kind "
                f"{result.get('kind_id')} ({', '.join(result.get('rules') or [])})."
            )
        else:
            answer = (
                f"I don't have enough acquired structure to say whether "
                f"{sub} {verb} {obj}."
            )
        return dict(
            answer=answer,
            intent="acquired_kind_query",
            step=int(getattr(core, "steps", 0) or 0),
            channel="core",
            acquired_kind=result,
        )

    m = _TEACH_RE.match(raw)
    if m:
        sub, verb, obj = m.group(1), m.group(2).casefold(), m.group(3)
        if verb in _RESERVED:
            return None
        observed = observe_edge(
            core,
            verb,
            sub,
            obj,
            evidence=f"msg:{int(getattr(core, 'steps', 0) or 0)}",
        )
        if not observed.get("ok"):
            return None
        try:
            core.absorb_text(f"{sub} {verb} {obj}", source="acquired_kind_teach")
            core.record_experience(
                f"{verb}:{sub}-{obj}",
                f"{sub} {verb} {obj} (acquired kind {observed['kind_id']})",
                kind="acquired_relation",
            )
            for _ in range(4):
                core.tick(grow=False)
        except Exception:
            pass
        induced = observed.get("induced") or {}
        if induced.get("induced"):
            answer = (
                f"Acquired relation '{verb}' ({observed['kind_id']}) and induced "
                f"transitivity from {observed['supporting_chains']} completed chains. "
                f"The substrate absorbed this experience."
            )
        elif observed.get("transitive"):
            answer = (
                f"Got it — {sub} {verb} {obj} "
                f"(acquired kind {observed['kind_id']}; transitive)."
            )
        else:
            answer = (
                f"Got it — {sub} {verb} {obj} "
                f"(acquired kind {observed['kind_id']})."
            )
        return dict(
            answer=answer,
            intent="acquired_kind_teach",
            step=int(getattr(core, "steps", 0) or 0),
            channel="core",
            acquired_kind=observed,
        )
    return None
