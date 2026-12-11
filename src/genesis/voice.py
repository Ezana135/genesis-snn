"""Developmental outreach — nonsense → symbols → words → asks for the founder."""
from __future__ import annotations

from typing import Any

SYMBOLS = list("·•◦▣△◇✶※⊕⊙")


def voice_stage(
    tokens: int,
    vocab: int,
    units: int,
    experiences: int = 0,
    research_hits: int = 0,
) -> dict[str, Any]:
    """Map development to a plain-language communication stage for the recurrent net."""
    if tokens < 500 or vocab < 80:
        return dict(level=0, name="noise", plain="Mostly noise / spikes. Not English yet.")
    if tokens < 3000 or vocab < 400:
        return dict(level=1, name="symbols", plain="Symbols and scraps. Starting to pattern.")
    if tokens < 15000 or vocab < 1500:
        return dict(level=2, name="words", plain="Words and short phrases. Still broken.")
    # Level 4: integrated network — many encounters + researched structure.
    if (
        tokens >= 500_000
        and vocab >= 20_000
        and units >= 2048
        and experiences >= 40
        and research_hits >= 80
    ):
        return dict(
            level=4,
            name="integrated",
            plain=(
                "Integrated recurrent network — cites many encounters and self-researched "
                "world structure. Grows, prunes, and turns over units."
            ),
        )
    if units >= 256 and vocab >= 1500:
        return dict(level=3, name="reaching", plain="Reaching out — can ask you things.")
    return dict(level=2, name="words", plain="Words and short phrases. Still broken.")


def spike_bits(spikes: list[int], n: int = 24) -> str:
    if not spikes:
        return "0" * min(n, 8)
    out = []
    for i in range(n):
        out.append("1" if (i in spikes or (spikes and spikes[i % len(spikes)] % 2 == i % 2)) else "0")
    return "".join(out)


def anti_repeat_chain(predict_next, seed: str, n: int = 6) -> list[str]:
    chain = [seed]
    cur = seed
    used = {seed}
    for _ in range(n):
        opts = predict_next(cur, k=8) or []
        nxt = None
        for w, _p in opts:
            if w not in used and w != cur:
                nxt = w
                break
        if not nxt:
            break
        chain.append(nxt)
        used.add(nxt)
        cur = nxt
    return chain


def compose_outreach(core: Any) -> dict[str, Any]:
    """Build one outbound utterance from current developmental state."""
    lang = core.language
    tokens = lang.tokens_seen
    vocab = len(lang.vocab)
    exps = len(getattr(core, "experiences", None) or [])
    research_hits = sum(
        1
        for x in (getattr(core, "learnings", None) or [])
        if (x or {}).get("kind") in ("research", "wikipedia")
    )
    # Also count visited research keys if present
    visited = getattr(getattr(core, "language", None), "visited", None) or {}
    research_hits += sum(1 for k in visited if str(k).startswith(("research:", "web:", "wiki:")))
    stage = voice_stage(tokens, vocab, len(core.x), experiences=exps, research_hits=research_hits)
    level = stage["level"]
    spikes = list(core.prev_spikes)[:32]

    if level == 0:
        bits = spike_bits(spikes, 20)
        sym = "".join(SYMBOLS[(s + i) % len(SYMBOLS)] for i, s in enumerate(spikes[:8])) or "····"
        text = f"{bits}  {sym}"
        kind = "noise"
    elif level == 1:
        bits = spike_bits(spikes, 12)
        words = [w for w, _ in lang.counts.most_common(20)]
        scrap = " ".join(words[:3]) if words else "…"
        sym = "".join(SYMBOLS[hash(w) % len(SYMBOLS)] for w in words[:4])
        text = f"{sym}  {scrap}  {bits}"
        kind = "symbols"
    elif level == 2:
        seeds = [w for w, _ in lang.counts.most_common(10)]
        seed = seeds[core.steps % max(len(seeds), 1)] if seeds else "the"
        chain = anti_repeat_chain(lang.predict_next, seed, n=5)
        text = " ".join(chain) if len(chain) > 1 else seed
        kind = "words"
    else:
        # Reach out: vary questions; never ping-pong the same 1–2 domain asks.
        recent = {
            ((m or {}).get("text") or "").strip()
            for m in (getattr(core, "outbox", None) or [])[-24:]
        }
        candidates: list[str] = []
        # Level 4+: report network capacity; keep researching world structure.
        if level >= 4:
            candidates.append(
                f"Network holds {exps} encounters and {tokens} tokens — researching further myself"
            )
            candidates.append("research neural networks myself")
            candidates.append("research learning and memory myself")
        # Self-research intents first — Genesis should fetch, not interview the founder.
        for prompt in (
            "research science myself",
            "research biology myself",
            "research the ocean myself",
            "research friendship myself",
            "research earth myself",
            "research mind and memory myself",
            "what should I learn about science?",
            "tell me more about the world",
            "what is a forest like?",
            "what have I experienced about the beach?",
        ):
            candidates.append(prompt)
        mid = [w for w, c in lang.counts.most_common(200) if 2 <= c <= 60 and len(w) > 3]
        if mid:
            start = core.steps % len(mid)
            for w in (mid[start:] + mid[:start])[:12]:
                candidates.append(f"what is {w}?")
                candidates.append(f"do you know {w}?")
        # Prefer under-fed domains; rotate so literature cannot monopolize asks.
        domains = list(lang.domain_tokens.keys()) or ["world", "science", "society", "experience"]
        domains = [
            d
            for d in domains
            if ":" not in str(d)
            and str(d).lower() not in ("wikipedia", "web", "research", "local")
        ]
        domains = sorted(domains, key=lambda d: int(lang.domain_tokens.get(d, 0)))
        if domains:
            off = core.steps % len(domains)
            domains = domains[off:] + domains[:off]
        for d in domains:
            if d == "literature" and int(lang.domain_tokens.get("literature", 0)) > 1000:
                continue
            candidates.append(f"research {d} myself")
            candidates.append(f"tell me more about {d}")
            candidates.append(f"what should I learn about {d}?")
        seeds = [w for w, _ in lang.counts.most_common(8)]
        if seeds:
            chain = anti_repeat_chain(lang.predict_next, seeds[core.steps % len(seeds)], n=4)
            if len(chain) > 2:
                candidates.append(" ".join(chain) + "?")
        text = None
        for c in candidates:
            if c not in recent:
                text = c
                break
        text = text or f"are you there? ({spike_bits(spikes, 8)})"
        kind = "ask" if text.endswith("?") or text.startswith("what") or text.startswith("tell") or text.startswith("do you") or text.startswith("can I") else "words"

    return dict(
        step=core.steps,
        text=text,
        kind=kind,
        stage=stage,
        from_genesis=True,
    )
