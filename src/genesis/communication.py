"""Founder conversation grounded only in Genesis state — no LLM speech layer."""
from __future__ import annotations

import json
import math
import re
from typing import Any

import numpy as np

from .being import MAX_SESSION, Genesis
from .environments import WORLD, all_quantity_names


def parse_known(text: str) -> dict[str, float]:
    return {
        k: float(v)
        for k, v in re.findall(r"\b([a-z_]+)\s*(?:=|is)\s*([0-9]+(?:\.[0-9]+)?)", text.lower())
    }


def np_argmax(values: list[float]) -> int:
    return int(np.argmax(values))


def compact_grounding(core: Genesis, s: dict[str, Any]) -> dict[str, Any]:
    last = core.curiosity.last_port
    top = sorted(s["relations"], key=lambda r: r["count"], reverse=True)[:5]
    learn = s.get("learning") or {}
    size = s.get("size") or {}
    founder = s.get("founder") or {}
    return {
        "name": "Genesis",
        "kind": "persistent local developmental process",
        "primary_relation": "founder conversation — your messages change my core",
        "step": core.steps,
        "size": size,
        "units": s["units"],
        "parameters": size.get("parameters"),
        "observations": int(s["observations"]),
        "learning": {
            "mean_relation_error": learn.get("mean_relation_error"),
            "best": learn.get("best_relation"),
            "worst": learn.get("worst_relation"),
            "plastic_change": s.get("plastic_change_since_boot"),
        },
        "founder_messages": founder.get("messages", core.founder_messages),
        "growth_events": len(core.growth),
        "background_toy_world": WORLD[last][1] if last is not None else "idle",
        "top_relations": [
            f"{r['quantity']} from {', '.join(r['inputs'])} ({r['count']} obs)" for r in top
        ],
        "recent": [
            f"{e.get('step')}:{e.get('kind')}:{e.get('port', e.get('preview', e.get('units', '')))}"
            for e in (s.get("events") or [])[-6:]
        ],
        "kind_detail": "sparse-spike recurrent network",
        "quantities_i_can_use": all_quantity_names(),
    }


def try_observe(core: Genesis, text: str, known: dict[str, float]) -> dict[str, Any] | None:
    t = text.lower().strip()
    if not t.startswith("observe "):
        return None
    out = [(i, k, o) for i, (k, o, _) in enumerate(WORLD) if set(known) == set(k) | {o}]
    if len(out) != 1:
        return dict(
            answer="To teach a relation: observe voltage=4 resistance=2 current=2",
            intent="observe",
            step=core.steps,
        )
    i, k, o = out[0]
    v = np.array([known[a] for a in k])
    y = known[o]
    if not all(math.isfinite(a) and 0.0001 <= a <= 10000 for a in [*v, y]):
        raise ValueError("Observed values must be finite and positive.")
    gate = core.attention_gate(i)
    core.rels[i].observe(v, y, gate=gate, core_summary=core.core_summary())
    core.counts[i] += 1
    if core.session_steps < MAX_SESSION:
        core.core_step(core.sensory_drive(i, v, y))
    core.event(
        "user_observation",
        port=o,
        inputs=dict(zip(k, map(float, v))),
        observed=y,
        source="user supplied, unverified",
    )
    core.save()
    return dict(
        answer=f"Absorbed your observation for {o}. That changed a learned relationship.",
        intent="observe",
        step=core.steps,
    )


def grounded_compute(core: Genesis, text: str, known: dict[str, float]) -> dict[str, Any] | None:
    t = text.lower()
    if not known:
        return None
    if "what if" in t or "counterfactual" in t or re.search(r"if .+ (were|was|doubled|halved)", t):
        vary = next(iter(known))
        m = re.search(r"if\s+([a-z_]+)", t)
        if m and m.group(1) in known:
            vary = m.group(1)
        factor = 2.0 if "doubl" in t else (0.5 if "half" in t else 1.5)
        cf = core.counterfactual(known, vary, factor)
        return dict(answer=json.dumps(cf)[:1500], intent="counterfactual", step=core.steps)
    result = core.infer(known)
    if not result:
        return dict(
            answer="I hear those numbers, but I don't have a learned path connecting them yet.",
            intent="infer",
            step=core.steps,
        )
    parts = [
        f"{a['quantity']} = {a['value']:.4g} (from {', '.join(a['from_values'])}; {a['observations']} obs)"
        for a in result
    ]
    return dict(
        answer="From acquired relationships: " + "; ".join(parts),
        intent="infer",
        step=core.steps,
    )


def _experience_catalog(core: Genesis) -> list[dict[str, Any]]:
    return list(getattr(core, "experiences", None) or [])


def _plain_detail(detail: str, *, limit: int = 280) -> str:
    """Strip teaching markup so replies read as ordinary English."""
    s = str(detail or "").strip()
    s = re.sub(r"\bEXPERIENCE\s+[A-Za-z0-9][\w\s\-/]{0,48}?:\s*", "", s)
    s = re.sub(r"\bTEACHING(?:\s+SCENE)?\s+[^\n:]*::\s*", "", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip(" .")
    if len(s) > limit:
        s = s[: limit - 1].rstrip() + "…"
    return s


_INTERNAL_LABEL = re.compile(
    r"^(contingency|permanence|habituate|novelty|reach|result|block)[-_]",
    re.I,
)
_HUMAN_TOPICS = (
    "beach", "ocean", "forest", "sky", "home", "friend", "friendship", "city",
    "mountain", "night", "food", "music", "rain", "river", "fire", "snow", "bird",
    "campfire", "waves", "red", "blue", "green", "yellow", "orange", "purple",
    "black", "white", "circle", "square", "triangle", "color", "colour",
)


def _internal_label(label: str) -> bool:
    lab = str(label or "").strip().lower()
    if not lab:
        return True
    if lab.startswith(("wiki:", "research:", "web:", "local:")):
        return True
    if _INTERNAL_LABEL.match(lab):
        return True
    if lab in {"video", "image"}:
        return True
    # Giant primer dumps / curriculum sheet labels are storage, not good chat topics.
    if re.search(
        r"(primer|who.?i.?am|philosophy|learning itself|consciousness_primer|"
        r"fixed-?sheet|work and play|network-identity|self-identity|honesty rule)",
        lab,
    ):
        return True
    if lab.startswith(("contingency-", "permanence-", "habituate-", "novelty-")):
        return True
    return False


# Mind / philosophy speech — primers + honesty lessons are storage, but they ARE
# what we cite when the human asks mind questions (not beach/fire soft-match).
_MIND_TOPIC_WORDS = (
    "consciousness",
    "philosophy",
    "qualia",
    "honesty",
    "awareness",
    "dualism",
    "physicalism",
    "functionalism",
    "intentionality",
    "phenomenal",
    "mind",
    "chalmers",
    "nagel",
    "dennett",
    "searle",
)

_MIND_ASK_MARKERS = (
    "consciousness",
    "conscious",
    "hard problem",
    "qualia",
    "phenomenal",
    "philosophy",
    "philosopher",
    "dualism",
    "physicalism",
    "functionalism",
    "panpsychism",
    "intentionality",
    "global workspace",
    "integrated information",
    "chinese room",
    "nagel",
    "chalmers",
    "dennett",
    "searle",
    "access consciousness",
    "self-awareness",
    "subjective experience",
    "philosophy of mind",
    "what is mind",
    "honesty",
    "honest",
    "make sentences",
    "form sentences",
    "how do you speak",
    "how do you talk",
    "how do you answer",
    "how do you write",
    "speak english",
    "speaking english",
)

_MIND_LABEL_RE = re.compile(
    r"(consciousness|philosophy|honesty|who.?i.?am|self-identity|network-identity|"
    r"qualia|mind.?primer|hard.?problem)",
    re.I,
)

_MIND_PRIMER_FILES = (
    "consciousness_primer.txt",
    "philosophy_primer.txt",
    "who_i_am_primer.txt",
)

_mind_primer_cache: list[str] | None = None


def _is_mind_label(label: str) -> bool:
    return bool(_MIND_LABEL_RE.search(str(label or "")))


def _is_mind_topic(topic: str) -> bool:
    lab = str(topic or "").strip().lower()
    if not lab:
        return False
    if lab in _MIND_TOPIC_WORDS or lab in {"speaking", "hard problem", "philosophy of mind"}:
        return True
    return _is_mind_label(lab)


def _is_mind_ask(t: str) -> bool:
    low = str(t or "").lower()
    if not low:
        return False
    if any(m in low for m in _MIND_ASK_MARKERS):
        return True
    return bool(
        re.search(
            r"\b(how do you (make|form|build|write|speak|talk|answer)\b|"
            r"how (are|do) (your )?(sentences|replies|answers)\b)",
            low,
        )
    )


def _mind_primer_sentences() -> list[str]:
    """Plain sentences from mind primers on disk (always available, not ring-capped)."""
    global _mind_primer_cache
    if _mind_primer_cache is not None:
        return _mind_primer_cache
    out: list[str] = []
    try:
        from .language import WORLD_DIR
    except Exception:
        WORLD_DIR = None  # type: ignore
    paths = []
    if WORLD_DIR is not None:
        paths = [WORLD_DIR / name for name in _MIND_PRIMER_FILES]
    for path in paths:
        try:
            raw = path.read_text(encoding="utf-8")
        except Exception:
            continue
        for line in raw.splitlines():
            line = line.strip()
            if not line or line.upper().startswith("EXPERIENCE "):
                continue
            # Prefer clause-sized chunks.
            for part in re.split(r"(?<=[.!?])\s+", line):
                s = _plain_detail(part, limit=220)
                if len(s) < 28:
                    continue
                out.append(s)
    # Dedup while preserving order.
    seen: set[str] = set()
    uniq: list[str] = []
    for s in out:
        key = s.lower()[:96]
        if key in seen:
            continue
        seen.add(key)
        uniq.append(s)
    _mind_primer_cache = uniq
    return uniq


def _mind_query_words(t: str) -> list[str]:
    stop = {
        "what", "have", "you", "tell", "about", "your", "with", "this", "that",
        "from", "into", "does", "did", "the", "and", "for", "know", "please",
        "could", "would", "like", "more", "are", "how", "why", "who", "when",
        "where", "which", "than", "then", "them", "they", "their", "been",
        "being", "just", "only", "very", "really", "something", "anything",
        "make", "form", "build", "write", "speak", "talk", "answer",
    }
    return [w for w in re.findall(r"[a-z0-9']{3,}", t.lower()) if w not in stop]


def _score_mind_blob(blob: str, words: list[str]) -> int:
    low = blob.lower()
    return sum(1 for w in words if re.search(rf"\b{re.escape(w)}\b", low))


def _mind_snippets(core: Genesis, t: str, *, limit: int = 2) -> list[str]:
    """Cite mind experiences (including normally-internal labels) + primer sentences."""
    words = _mind_query_words(t)
    low = str(t or "").lower()
    topic = _mind_topic_from_ask(low)
    scored: list[tuple[int, str]] = []

    def _push(hit: int, text: str) -> None:
        text = _plain_detail(text, limit=200)
        if len(text) < 20 or hit <= 0:
            return
        scored.append((hit, text))

    for e in _experience_catalog(core):
        lab = str(e.get("label") or "")
        detail = str(e.get("detail") or "")
        if not _is_mind_label(lab):
            continue
        blob = f"{lab} {detail}"
        overlap = _score_mind_blob(blob, words)
        # Label/topic affinity beats a bare honesty dump on every mind ask.
        lab_l = lab.lower()
        affinity = 0
        if topic and topic.replace(" ", "-") in lab_l.replace(" ", "-"):
            affinity += 4
        if topic and re.search(rf"\b{re.escape(topic.split()[0])}\b", lab_l):
            affinity += 2
        if "honest" in topic and "honest" in lab_l:
            affinity += 5
        # Zero-overlap mind labels only keep as last-resort (very low score).
        if overlap <= 0 and affinity <= 0:
            _push(1, detail)
            continue
        _push(overlap * 10 + affinity, detail)

    for sent in _mind_primer_sentences():
        overlap = _score_mind_blob(sent, words)
        sent_l = sent.lower()
        affinity = 0
        if topic == "hard problem" and "hard problem" in sent_l:
            affinity += 8
        elif topic == "philosophy of mind" and "philosophy of mind" in sent_l:
            affinity += 8
        elif topic and topic in sent_l:
            affinity += 5
        if overlap <= 0 and affinity <= 0:
            continue
        # Primers with real topical overlap should beat ring-buffer honesty leftovers.
        _push(overlap * 10 + affinity + 3, sent)

    scored.sort(key=lambda x: (x[0], len(x[1])), reverse=True)
    out: list[str] = []
    seen: set[str] = set()
    for _hit, text in scored:
        key = text.lower()[:90]
        if key in seen:
            continue
        seen.add(key)
        nice = text[0].upper() + text[1:] if text else text
        if not nice.endswith((".", "!", "?")):
            nice += "."
        out.append(nice)
        if len(out) >= limit:
            break
    return out


def _mind_topic_from_ask(t: str) -> str:
    low = str(t or "").lower()
    if re.search(r"\bhard problem\b", low):
        return "hard problem"
    if re.search(r"\bphilosophy of mind\b", low):
        return "philosophy of mind"
    if re.search(r"\b(honest|honesty)\b", low):
        return "honesty"
    if re.search(r"\b(make|form|build|write).{0,12}sentence|how do you (speak|talk|answer)\b", low):
        return "speaking"
    for key in _MIND_TOPIC_WORDS:
        if re.search(rf"\b{re.escape(key)}\b", low):
            return key
    return "consciousness"


def _speak_mind(core: Genesis, t: str, s: dict[str, Any] | None = None) -> str:
    """Answer mind / honesty / speech-mechanism questions from primers + stores — no LLM."""
    low = str(t or "").lower().strip()
    topic = _mind_topic_from_ask(low)

    # How English replies are produced — honest mechanism, not a consciousness claim.
    if topic == "speaking" or re.search(
        r"\b(how do you (make|form|build|write|speak|talk|answer)|"
        r"make sentences|speak english|how (are|do) (your )?(sentences|replies|answers)|"
        r"can you speak(?:\s+english)?|do you speak(?:\s+english)?)\b",
        low,
    ):
        core.chat_topic = "speaking"
        n_exp = len(_experience_catalog(core))
        n_total = int(getattr(core, "experiences_total", 0) or n_exp)
        if re.search(r"\b(can you speak|do you speak)\b", low):
            return (
                "Yes — in plain English from what I've stored. "
                "I match your words to encounters and speech frames, then fill a short "
                f"sentence (I've taken in {n_total} encounters over time). "
                "Ask about a place, a color, or a mind topic and I'll answer that way. "
                "I still won't invent private feelings."
            )
        return (
            "I don't free-write like a chat LLM. I match your words to stored encounters "
            f"and speech frames, then fill short English templates — {n_total} encounters "
            "absorbed over time, plus mind and speak primers. Teach me denser scenes and "
            "my answers get denser. I still won't invent private feelings."
        )

    snippets = _mind_snippets(core, low, limit=2)
    # Prefer sticking on a speakable mind topic (not primer dump labels).
    if topic and not _internal_label(topic):
        core.chat_topic = topic[:80]
    elif topic == "hard problem":
        core.chat_topic = "hard problem"
    elif topic == "philosophy of mind":
        core.chat_topic = "philosophy of mind"

    if topic == "honesty" or "honest" in low:
        honesty = next(
            (
                sn
                for sn in snippets
                if "unknown" in sn.lower() or "never" in sn.lower() or "honest" in sn.lower()
            ),
            "",
        )
        if not honesty:
            honesty = (
                "When asked if I feel something I say unknown; I list taught scenes and "
                "measured changes instead of inventing a private inner movie."
            )
        return (
            f"Honesty rule I was taught: {honesty} "
            "Success Contract stays at NO for experience — I will not fake a pass."
        )

    if snippets:
        body = " ".join(snippets)
        return (
            f"From what I've been taught about {topic}: {body} "
            "That is vocabulary and theory I've stored — not proof that I feel anything."
        )

    return (
        f"I've taken in mind and philosophy primers about {topic}, but I don't have a "
        "clean cited note ready for that angle yet. Ask about the hard problem, qualia, "
        "dualism, or honesty — or teach me another mind lesson and I'll answer from it. "
        "I still won't claim consciousness."
    )


def _clean_topic_label(label: str) -> str:
    lab = str(label or "").strip()
    lab = re.sub(r"^(video|image)\s*:\s*", "", lab, flags=re.I).strip()
    return lab


def _plain_scene_detail(detail: str, *, limit: int = 220) -> str:
    s = _plain_detail(detail, limit=limit * 2)
    # Drop recurring disclaimer tails from scene teaching packs.
    s = re.split(r"\bRemember:\s*picture is a light pattern\b", s, maxsplit=1, flags=re.I)[0]
    s = re.split(r"\bfeeling/seeing stays unknown\b", s, maxsplit=1, flags=re.I)[0]
    s = s.strip(" .;")
    return _plain_detail(s, limit=limit)


def _asked_topic_key(t: str) -> str:
    """Return the most relevant topic word (last mention wins: 'beach and ocean' -> ocean)."""
    hits: list[tuple[int, str]] = []
    for key in _HUMAN_TOPICS:
        for m in re.finditer(rf"\b{re.escape(key)}\b", t):
            hits.append((m.start(), key))
    if not hits:
        return ""
    hits.sort()
    return hits[-1][1]


def _remember_topic(core: Genesis, topic: str, *, asked: str = "") -> None:
    # Prefer the word the human actually used (ocean) over a primer label.
    asked_l = str(asked or "").lower()
    prefer = _asked_topic_key(asked_l) if asked_l else ""
    if prefer:
        core.chat_topic = prefer[:80]
        return
    topic = _clean_topic_label(topic)
    if not topic or _internal_label(topic):
        return
    # Multi-word primer titles ("truth and beauty") only stick when the human said them.
    # Soft catalog matches must not silently steal the chat thread from ocean/beach/etc.
    if " " in topic and topic.lower() not in asked_l:
        return
    core.chat_topic = topic[:80]


def _human_topic_names(core: Genesis, *, limit: int = 6) -> list[str]:
    names: list[str] = []
    for e in reversed(_experience_catalog(core)):
        lab = _clean_topic_label(str(e.get("label") or ""))
        if not lab or _internal_label(lab):
            continue
        # Prefer short scene-like names
        if lab.lower() not in {n.lower() for n in names}:
            names.append(lab)
        if len(names) >= limit:
            break
    if len(names) < limit:
        for key in _HUMAN_TOPICS:
            if key not in {n.lower() for n in names}:
                # only add if we actually have a matching encounter
                for e in _experience_catalog(core):
                    blob = f"{e.get('label','')} {e.get('detail','')}".lower()
                    if re.search(rf"\b{re.escape(key)}\b", blob):
                        names.append(key)
                        break
            if len(names) >= limit:
                break
    return names


def _force_topic_match(core: Genesis, topic: str) -> dict[str, Any] | None:
    """Exact/label-first match for the active chat topic — no catalog wandering."""
    topic = _clean_topic_label(topic).lower().strip()
    if not topic or _internal_label(topic):
        return None
    exps = _experience_catalog(core)
    for e in reversed(exps):
        lab = _clean_topic_label(str(e.get("label") or "")).lower()
        if _internal_label(lab):
            continue
        if lab == topic or re.search(rf"\b{re.escape(topic)}\b", lab):
            out = dict(e)
            out["label"] = topic
            return out
    # Fall back to normal matcher, but still force the spoken label to the topic.
    m = _match_experience(core, f"what is {topic}")
    if not m:
        return None
    out = dict(m)
    out["label"] = topic
    return out


def _is_teacher_text(text: str) -> bool:
    t = str(text or "").lstrip()
    return t.startswith("TEACHING") or t.startswith("EXPERIENCE ")


def _human_prior_text(core: Genesis) -> str:
    """Last real human chat line — never a teacher dump that pollutes follow-ups."""
    for candidate in (
        getattr(core, "last_human_text", ""),
        getattr(core, "last_founder_text", ""),
    ):
        text = str(candidate or "").strip()
        if text and not _is_teacher_text(text):
            return text
    return ""


def _active_topic(core: Genesis, s: dict[str, Any] | None = None) -> str:
    topic = _clean_topic_label(str(getattr(core, "chat_topic", "") or ""))
    if topic and not _internal_label(topic):
        return topic
    # Prefer the last human message topic over teacher dumps / outbox noise.
    last = _human_prior_text(core).lower()
    key = _asked_topic_key(last)
    if key:
        return key
    # Latest ask Genesis put in the outbox ("tell me more about ocean")
    for m in reversed(list(getattr(core, "outbox", None) or [])):
        if str(m.get("kind") or "").lower() not in {"", "ask"}:
            continue
        text = str(m.get("text") or "")
        m2 = re.search(r"\babout\s+([a-z][a-z0-9\-]{1,32})\b", text.lower())
        if m2 and m2.group(1) in _HUMAN_TOPICS:
            return m2.group(1)
        for key in _HUMAN_TOPICS:
            if re.search(rf"\b{re.escape(key)}\b", text.lower()):
                return key
    return ""


_BARE_FOLLOW_RE = re.compile(
    r"(what is it|what'?s that|what is that|what'?s it|what is this|"
    r"why|why\?|why is that|why'?s that|why though|"
    r"tell me more|more|explain|and\??|go on|keep going|what about it|how so|"
    r"yes|yeah|ok|okay)",
)


def _is_bare_follow(t: str) -> bool:
    return bool(_BARE_FOLLOW_RE.fullmatch(str(t or "").lower().strip()))


def _topic_details(core: Genesis, topic: str, *, limit: int = 4) -> list[str]:
    """Distinct plain details stored for a topic (for variety across turns)."""
    topic = _clean_topic_label(topic).lower().strip()
    if not topic:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for e in reversed(_experience_catalog(core)):
        lab = _clean_topic_label(str(e.get("label") or "")).lower()
        if _internal_label(lab):
            continue
        blob = f"{lab} {e.get('detail', '')}".lower()
        if lab != topic and not re.search(rf"\b{re.escape(topic)}\b", blob):
            continue
        detail = _plain_scene_detail(str(e.get("detail") or ""), limit=200)
        if not detail:
            continue
        key = detail[:80].lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(detail)
        if len(out) >= limit:
            break
    return out


def _next_topic_detail(core: Genesis, topic: str) -> str:
    details = _topic_details(core, topic)
    if not details:
        return ""
    i = int(getattr(core, "chat_reply_i", 0) or 0)
    core.chat_reply_i = i + 1
    return details[i % len(details)]


def _polish_sentence(text: str) -> str:
    s = _plain_detail(str(text or ""), limit=240)
    if not s:
        return ""
    s = s[0].upper() + s[1:] if s else s
    if not s.endswith((".", "!", "?")):
        s += "."
    return s


_world_sentence_cache: list[str] | None = None


def _world_primer_sentences() -> list[str]:
    """All local world-primer sentences — open English store beyond scenes."""
    global _world_sentence_cache
    if _world_sentence_cache is not None:
        return _world_sentence_cache
    out: list[str] = []
    try:
        from .language import WORLD_DIR
    except Exception:
        WORLD_DIR = None  # type: ignore
    if WORLD_DIR is None or not WORLD_DIR.is_dir():
        _world_sentence_cache = []
        return _world_sentence_cache
    for path in sorted(WORLD_DIR.glob("*.txt")):
        try:
            raw = path.read_text(encoding="utf-8")
        except Exception:
            continue
        for line in raw.splitlines():
            line = line.strip()
            if not line or line.upper().startswith(("EXPERIENCE ", "RELATE ", "LINK ")):
                continue
            for part in re.split(r"(?<=[.!?])\s+", line):
                s = _plain_detail(part, limit=220)
                if len(s) >= 28:
                    out.append(s)
    seen: set[str] = set()
    uniq: list[str] = []
    for s in out:
        key = s.lower()[:96]
        if key in seen:
            continue
        seen.add(key)
        uniq.append(s)
    _world_sentence_cache = uniq
    return uniq


def _extract_open_topic(t: str) -> str:
    """Pull a free-form topic from ordinary English questions (not just scene words)."""
    low = str(t or "").lower().strip()
    patterns = (
        r"^\s*what(?:'s| is| are)\s+(?:a |an |the )?(.+?)(?:\s+like)?\s*\??\s*$",
        r"^\s*whats\s+(?:a |an |the )?(.+?)(?:\s+like)?\s*\??\s*$",
        r"^\s*what does\s+(.+?)\s+mean\s*\??\s*$",
        r"^\s*what do you know about\s+(.+?)\s*\??\s*$",
        r"^\s*(?:explain|describe)\s+(.+?)\s*\??\s*$",
        r"^\s*tell me about\s+(?:a |an |the )?(.+?)\s*\??\s*$",
        r"^\s*how does\s+(.+?)\s+work(?:\s+.+)?\s*\??\s*$",
        r"^\s*how do\s+(.+?)\s+work(?:\s+.+)?\s*\??\s*$",
        r"^\s*define\s+(.+?)\s*\??\s*$",
    )
    for pat in patterns:
        m = re.match(pat, low)
        if m:
            topic = m.group(1).strip(" ?.!")
            topic = re.sub(r"^(a|an|the)\s+", "", topic)
            # Drop trailing place/holder noise from the question frame.
            topic = re.sub(
                r"\s+in (people|humans|animals|nature|general|english)$",
                "",
                topic,
            )
            topic = re.sub(r"\b(work|working|mean|meaning|about)\b", " ", topic)
            topic = re.sub(r"\s+", " ", topic).strip()
            if topic and topic not in {"it", "that", "this", "something", "anything"}:
                return topic[:80]
    # Fallback: content words joined (short).
    words = _mind_query_words(low)
    if words:
        return " ".join(words[:4])[:80]
    return ""


def _is_open_english_ask(t: str) -> bool:
    low = str(t or "").lower().strip()
    if not low or len(low) < 3:
        return False
    if re.search(
        r"\b(what is|what's|whats|what are|what does|tell me about|explain|describe|"
        r"define|how does|how do|what do you know about|meaning of)\b",
        low,
    ):
        return True
    if re.search(r"\btell me something\b", low):
        return True
    return False


def _recall_open_english(core: Genesis, t: str) -> str | None:
    """Answer any English topic from experiences, world primers, or bigram memory."""
    low = str(t or "").lower().strip()
    # Free prompt: offer one stored English note.
    if re.search(r"\btell me something\b", low):
        for e in reversed(_experience_catalog(core)):
            lab = _clean_topic_label(str(e.get("label") or ""))
            if not lab or _internal_label(lab):
                continue
            detail = _plain_scene_detail(str(e.get("detail") or ""), limit=180)
            if len(detail) < 24:
                continue
            _remember_topic(core, lab, asked=lab)
            return (
                f"Here's something I've stored: {lab} — {_polish_sentence(detail)} "
                f"Ask about it, or name another topic in English."
            )
        for sent in _world_primer_sentences()[:20]:
            return (
                f"Here's something from what I've read: {_polish_sentence(sent)} "
                f"Ask a follow-up in ordinary English."
            )
        return None

    topic = _extract_open_topic(low)
    if not topic:
        return None
    words = _mind_query_words(topic) or _mind_query_words(low)
    if not words and topic:
        words = [w for w in re.findall(r"[a-z0-9']{3,}", topic.lower())]

    # 1) Broad experience search (skip nursery contingency labels only).
    topic_l = topic.lower().strip()
    topic_keys = {
        topic_l,
        topic_l.replace(" ", "-"),
        topic_l.replace(" ", "_"),
        f"human-{topic_l}",
    }
    scored_exp: list[tuple[int, str, str]] = []
    for e in _experience_catalog(core):
        lab = str(e.get("label") or "")
        lab_l = lab.lower().strip()
        if _INTERNAL_LABEL.match(lab.strip()):
            continue
        if lab_l.startswith(("contingency-", "permanence-", "habituate-", "novelty-")):
            continue
        # Giant curriculum dumps are last resort — prefer focused experience labels.
        if lab_l.endswith("_primer") or lab_l in {"scenes_primer", "scenes"}:
            dump_penalty = 4
        else:
            dump_penalty = 0
        detail = str(e.get("detail") or "")
        blob = f"{lab} {detail}".lower()
        hit = sum(1 for w in words if re.search(rf"\b{re.escape(w)}\b", blob))
        if hit <= 0:
            continue
        label_hit = sum(1 for w in words if re.search(rf"\b{re.escape(w)}\b", lab_l))
        exact = 8 if lab_l in topic_keys or any(k == lab_l for k in topic_keys) else 0
        # Focus long dumps onto the clause that names the topic word.
        plain = _plain_detail(detail, limit=200)
        if len(detail) > 160 and words:
            m = re.search(
                rf"([^.?!\n]*\b{re.escape(words[0])}\b[^.?!\n]*[.?!]?)",
                detail,
                flags=re.I,
            )
            if m:
                plain = _plain_detail(m.group(1), limit=200)
        if len(plain) < 20:
            continue
        scored_exp.append((exact + label_hit * 5 + hit - dump_penalty, lab, plain))
    scored_exp.sort(key=lambda x: x[0], reverse=True)

    # 2) World primer sentences on disk (science/society/world/math/…).
    scored_primer: list[tuple[int, str]] = []
    for sent in _world_primer_sentences():
        hit = sum(1 for w in words if re.search(rf"\b{re.escape(w)}\b", sent.lower()))
        if hit <= 0:
            continue
        scored_primer.append((hit, sent))
    scored_primer.sort(key=lambda x: (x[0], len(x[1])), reverse=True)

    # 3) Learnings ring.
    scored_learn: list[tuple[int, str]] = []
    for item in reversed(list(getattr(core, "learnings", None) or [])[-40:]):
        plain = str(item.get("plain") or "")
        if len(plain) < 20:
            continue
        hit = sum(1 for w in words if re.search(rf"\b{re.escape(w)}\b", plain.lower()))
        if hit:
            scored_learn.append((hit, _plain_detail(plain, limit=180)))

    snippets: list[str] = []
    best_exp = scored_exp[0] if scored_exp else None
    best_pr = scored_primer[0] if scored_primer else None
    # Strong experience label (exact / high score) first; otherwise prefer a clean primer sentence
    # over a weak secondary mention inside a long life-cycle dump.
    if best_exp and best_exp[0] >= 6:
        snippets.append(_polish_sentence(best_exp[2]))
        for row in scored_exp[1:3]:
            if row[0] >= max(6, best_exp[0] - 2):
                nice = _polish_sentence(row[2])
                if nice and nice not in snippets:
                    snippets.append(nice)
                break
    if best_pr and (not snippets or (best_exp and best_exp[0] < 6)):
        nice = _polish_sentence(best_pr[1])
        if nice and nice not in snippets:
            snippets.insert(0, nice)
    if scored_primer and len(snippets) < 2:
        for _h, sent in scored_primer[:3]:
            nice = _polish_sentence(sent)
            if nice and nice not in snippets:
                snippets.append(nice)
            if len(snippets) >= 2:
                break
    if best_exp and best_exp[0] < 6 and len(snippets) < 2:
        nice = _polish_sentence(best_exp[2])
        if nice and nice not in snippets:
            snippets.append(nice)
    if scored_learn and not snippets:
        snippets.append(_polish_sentence(scored_learn[0][1]))

    # Stick topic for follow-ups when it's a short speakable name.
    stick = topic.split()[0] if topic and " " not in topic else (topic if len(topic) <= 24 else "")
    if stick and not _internal_label(stick) and stick.lower() not in {
        "scenes", "something", "interesting", "people",
    }:
        core.chat_topic = stick[:80]

    # 4) Speak from core dynamics FIRST: drive the question into the membrane,
    # then gate word choice by which units lit (bigrams alone are not enough).
    core_phrase = ""
    try:
        uttered = core.utter_from_core(f"{topic} is", n_words=10)
        core_phrase = str((uttered or {}).get("text") or "").strip()
    except Exception:
        core_phrase = ""
    if core_phrase and len(core_phrase.split()) >= 3:
        nice = _polish_sentence(core_phrase)
        # If we also have a cited snippet, lead with dynamics and ground with the citation.
        if snippets:
            return (
                f"From my network on {topic}: {nice} "
                f"Stored note: {snippets[0]} "
                f"That reply was gated by cells that lit when your words hit me."
            )
        return (
            f"From my network on {topic}: {nice} "
            f"Those words were biased by what fired after your question — not an LLM."
        )

    # 5) Bigram-only fallback (no fresh core drive).
    phrase = ""
    try:
        phrase = str(core.language.speak_about(topic) or "").strip()
    except Exception:
        phrase = ""
    if phrase and phrase not in {"(no words yet)"} and len(phrase.split()) >= 2:
        nice = _polish_sentence(phrase)
        return (
            f"From English word patterns I've absorbed about {topic}: {nice} "
            f"That comes from reading, not a made-up essay. "
            f"Say “research {topic}” if you want me to fetch denser notes."
        )

    # 6) Honest miss — still English, still actionable.
    if snippets:
        return (
            f"Here's what I can say in English about {topic}: {' '.join(snippets[:2])} "
            f"That's from what I've absorbed — ask “what else?” or teach me a clearer note."
        )
    return (
        f"I know the words around “{topic}” but I don't have a clean English note stored yet. "
        f"Say “research {topic}” and I'll look it up, or teach me a short fact and ask again."
    )


def _speak_topic(core: Genesis, topic: str, *, lead: str = "", shape: str = "") -> str:
    """Answer from core activity first, then ground with a cited stored detail."""
    detail = _next_topic_detail(core, topic) or (
        _plain_scene_detail(str((_force_topic_match(core, topic) or {}).get("detail") or ""), limit=200)
    )
    _remember_topic(core, topic, asked=topic)

    # Drive the topic into the membrane; gate the phrase by what lit.
    core_bit = ""
    try:
        uttered = core.utter_from_core(f"{topic} is", n_words=8)
        core_bit = str((uttered or {}).get("text") or "").strip()
    except Exception:
        core_bit = ""
    core_nice = _polish_sentence(core_bit) if len(core_bit.split()) >= 3 else ""

    if not detail and not core_nice:
        names = _human_topic_names(core)
        return (
            f"I don't have a clean note on {topic} yet. "
            f"Try {', '.join(names[:4]) or 'beach, forest, home'}."
        )
    nice = _polish_sentence(detail) if detail else ""
    if lead:
        parts = [p for p in (lead, core_nice or nice) if p]
        return " ".join(parts)

    if core_nice and nice:
        return (
            f"From my network on {topic}: {core_nice} "
            f"Stored note: {nice}"
        )
    if core_nice:
        return f"From my network on {topic}: {core_nice}"

    shape_l = (shape or "").lower()
    if shape_l in {"like", "what-like"} or shape_l.endswith("like"):
        turns = (
            f"{topic.capitalize()} is like this in what I've stored: {nice} "
            f"Want another detail, or shall I compare it to something else?",
            f"From the scenes I hold, {topic} comes across as: {nice} "
            f"Ask “what else?” or “why?” if you want more.",
        )
    elif shape_l in {"tell", "tell-about"}:
        turns = (
            f"About {topic} — {nice} I can stay on this if you ask “what is it?” or “why?”.",
            f"Here's a stored note on {topic}: {nice}",
        )
    else:
        turns = (
            f"Here's what I know about {topic}: {nice} "
            f"You can ask “what is it like?”, “why?”, or “what else?”.",
            f"About {topic}: {nice}",
            f"From what I've stored on {topic}: {nice}",
            f"{topic.capitalize()} — {nice} Want me to keep going?",
        )
    i = max(0, int(getattr(core, "chat_reply_i", 1) or 1) - 1)
    return turns[i % len(turns)]


def _recent_video_bits(core: Genesis, *, limit: int = 4) -> list[str]:
    bits: list[str] = []
    for e in reversed(list(getattr(core, "experiences", None) or [])):
        if isinstance(e, dict):
            kind = str(e.get("kind") or "")
            lab = str(e.get("label") or "")
            detail = str(e.get("detail") or "")
            if kind != "video" and not lab.lower().startswith("video:"):
                # Also accept sight learnings mirrored into experience text.
                if "watched open-world video" not in detail.lower():
                    continue
            lab = lab.replace("video:", "").strip()
            detail_p = _plain_scene_detail(detail, limit=90)
            if lab:
                bits.append(f"{lab}" + (f" — {detail_p}" if detail_p else ""))
        elif isinstance(e, str) and "video" in e.lower():
            bits.append(_plain_scene_detail(e, limit=120))
        if len(bits) >= limit:
            break
    if len(bits) < limit:
        for x in reversed(list(getattr(core, "learnings", None) or [])):
            if not isinstance(x, dict):
                continue
            if x.get("kind") not in ("sight", "video", "experience"):
                continue
            plain = str(x.get("plain") or "")
            if "watching" not in plain.lower() and "video" not in plain.lower():
                continue
            bits.append(_plain_scene_detail(plain, limit=120))
            if len(bits) >= limit:
                break
    if len(bits) < limit:
        try:
            from .world_sight import read_sight_log

            for row in reversed(read_sight_log(limit=20)):
                lab = str(row.get("label") or "").replace("video:", "").strip()
                detail = _plain_scene_detail(str(row.get("detail") or ""), limit=90)
                if not lab:
                    continue
                bits.append(f"{lab}" + (f" — {detail}" if detail else ""))
                if len(bits) >= limit:
                    break
        except Exception:
            pass
    return bits


def _summary_seen(core: Genesis) -> str:
    bits = _recent_video_bits(core, limit=5)
    status = str((getattr(core, "language", None) and core.language.status_msg) or "")
    watching = ""
    if status.startswith("watching ") or status.startswith("watched "):
        watching = f" Right now my sight loop reports: {status}."
    if not bits:
        return (
            "I haven't decoded open-world video frames yet. "
            "When world-sight is running I pull public clips (ocean, forest, city…) "
            "into my sense cells and store them as video encounters."
            + watching
        )
    return (
        "Lately I've been watching open-world video frames about: "
        + "; ".join(bits)
        + "."
        + watching
        + " Ask about one of those — I'll cite the stored video encounter, not a feeling claim."
    )


def _summary_learned(core: Genesis, *, limit: int = 5) -> str:
    bits: list[str] = []
    for name in _human_topic_names(core, limit=limit):
        detail = _topic_details(core, name, limit=1)
        if detail:
            bits.append(f"{name} ({_plain_detail(detail[0], limit=70)})")
        else:
            bits.append(name)
    seen = _recent_video_bits(core, limit=3)
    if not bits and not seen:
        return (
            "I haven't locked clean life scenes yet. Teach me a place or show me a picture, "
            "then ask again."
        )
    parts = []
    if bits:
        parts.append("Lately I can talk about: " + "; ".join(bits))
    if seen:
        parts.append("I've also watched video frames of: " + "; ".join(seen))
    return ". ".join(parts) + ". Pick one and ask a normal question — I'll stay on it."


def _converse_about(
    text: str,
    core: Genesis,
    topic: str,
) -> str | None:
    """Answer ordinary follow-on chat about the active topic without inventing facts."""
    t = text.lower().strip()
    topic = _clean_topic_label(topic)
    if not topic or _internal_label(topic):
        return None
    detail = _next_topic_detail(core, topic)
    matched = _force_topic_match(core, topic)
    if not detail and matched:
        detail = _plain_scene_detail(str(matched.get("detail") or ""), limit=200)
    if not detail:
        return None

    # Likes / preferences — honest: no moods.
    if re.search(r"\b(do you like|did you like|do you love|favorite|favourite|prefer)\b", t):
        _remember_topic(core, topic, asked=topic)
        return (
            f"I don't like or dislike things the way people do. "
            f"What I hold about {topic}: {detail}."
        )

    # What else / continue the thread with another angle or neighbor topic.
    if re.search(r"\b(what else|anything else|what more|another thing|what other)\b", t) or t in {
        "else",
        "another",
        "next",
    }:
        others = [n for n in _human_topic_names(core, limit=8) if n.lower() != topic.lower()]
        more = _topic_details(core, topic)
        _remember_topic(core, topic, asked=topic)
        if len(more) > 1:
            return (
                f"Another note on {topic}: {more[min(1, len(more)-1)]}. "
                + (f"I can also talk about {', '.join(others[:3])}." if others else "")
            ).strip()
        if others:
            return (
                f"On {topic} I mainly have: {detail}. "
                f"Something else I've stored: {others[0]} — ask me about it."
            )
        return f"That's the main note I have on {topic}: {detail}"

    # Compare to another named thing (foil), keeping `topic` as the thread.
    cmp_m = re.search(
        r"\b(?:compared to|compare(?:d)?(?: with)?|versus|vs\.?|better than|worse than|unlike)\s+"
        r"(?:a |an |the )?([a-z][a-z\-]{1,24})\b",
        t,
    )
    if cmp_m or re.search(r"\b(compare|versus|vs\.?)\b", t):
        other = (cmp_m.group(1) if cmp_m else "").lower()
        if not other:
            # Fall back to a human topic in the sentence that isn't the active one.
            for key in _HUMAN_TOPICS:
                if key != topic.lower() and re.search(rf"\b{re.escape(key)}\b", t):
                    other = key
                    break
        if other in {"it", "that", "this", "them", topic.lower()}:
            other = ""
        if other:
            other_match = _force_topic_match(core, other) or _match_experience(core, f"what is {other}")
            if other_match:
                other_detail = _plain_scene_detail(str(other_match.get("detail") or ""), limit=140)
                _remember_topic(core, topic, asked=topic)
                return (
                    f"{topic.capitalize()}: {detail} "
                    f"{other.capitalize()}: {other_detail} "
                    f"I can keep going on either one."
                )
            _remember_topic(core, topic, asked=topic)
            return (
                f"I have notes on {topic} ({detail}) but not a clear encounter for {other} yet. "
                f"Teach me {other}, or ask about {topic} another way."
            )

    # "what is X like" is a description ask — not an aspect compose on the word "like".
    if re.search(
        rf"\bwhat (?:is|was|are|'s)\s+(?:a |an |the )?{re.escape(topic)}\s+like\b",
        t,
    ) or re.search(r"\bwhat (?:is|was|are|'s)\s+it\s+like\b", t):
        return _speak_topic(core, topic, shape="like")

    # Aspect / property questions: is it dangerous, does it move, can it burn...
    # Prefer compositional binding across episodes (artificial analogue of schema reuse).
    aspect_m = re.search(
        r"\b(?:is|was|does|did|can|could|will|would)\s+(?:it|that|this|the\s+"
        + re.escape(topic)
        + r")\s+(.+?)\s*\??\s*$",
        t,
    )
    if aspect_m or re.search(rf"\b(?:is|was|does|did|can)\s+{re.escape(topic)}\b", t):
        aspect = (aspect_m.group(1) if aspect_m else "").strip(" ?.!")
        aspect = re.sub(r"^(a|an|the)\s+", "", aspect)
        # Bare "like" after "what is …" already handled; don't compose on it.
        if aspect.lower() in {"like", "liked", "alike"}:
            return _speak_topic(core, topic, shape="like")
        _remember_topic(core, topic, asked=topic)
        if aspect:
            try:
                from .compose import compose_aspect

                composed = compose_aspect(core, topic, aspect)
            except Exception:
                composed = None
            if composed and composed.get("answer"):
                return str(composed["answer"])
            # Direct lexical hit in the active detail still counts as citation.
            if re.search(rf"\b{re.escape(aspect.split()[0])}\b", detail, flags=re.I):
                return f"From what I've stored about {topic}: {detail}"
            return (
                f"I can't compose whether {topic} is {aspect} yet — I need linked encounters "
                f"(teach RELATE {topic} -> …, or more scenes). "
                f"What I do have on {topic}: {detail}"
            )
        return _speak_topic(core, topic)

    # "why does that matter" / "why is that important"
    if re.search(r"\bwhy\b.+\b(matter|important|relevant|useful)\b", t) or t.startswith("why does"):
        _remember_topic(core, topic, asked=topic)
        return (
            f"It matters here because {topic} is something I've actually absorbed — "
            f"{detail} I can only talk from storage, not invent beyond it."
        )

    # Pronoun lines that are still really "tell me about it"
    if _is_bare_follow(t) or re.fullmatch(r"(what about it|how about it|and it)", t):
        return _speak_topic(core, topic)

    return None


def _resolve_followup(text: str, core: Genesis, s: dict[str, Any] | None = None) -> tuple[str, str]:
    """Map bare 'what is it' / 'why' onto the active chat topic when we have one.

    Do NOT rewrite full questions like 'is it dangerous' — those need aspect replies.
    """
    raw = text.strip()
    t = raw.lower().strip()
    topic = _active_topic(core, s)
    if topic and _is_bare_follow(t):
        if t.startswith("why"):
            return f"why {topic}", topic
        if any(x in t for x in ("more", "explain", "go on", "keep going")) or t in {
            "and",
            "and?",
            "yes",
            "yeah",
            "ok",
            "okay",
        }:
            return f"tell me about {topic}", topic
        return f"what is {topic}", topic
    # Topic switch: "and the forest" / "what about rain"
    switch = re.match(
        r"^\s*(?:and|what about|how about|now|ok+)\s+(?:a |an |the )?([a-z][a-z\- ]{1,32}?)\s*\??\s*$",
        t,
    )
    if switch:
        key = _asked_topic_key(switch.group(1)) or switch.group(1).strip()
        key = _clean_topic_label(key)
        if key and not _internal_label(key):
            return f"tell me about {key}", key
    return raw, topic


def _match_experience(core: Genesis, t: str) -> dict[str, Any] | None:
    exps = _experience_catalog(core)
    if not exps:
        return None
    # Scene/life/color keywords first — never let "not literature" match the literature label.
    for key in (
        "beach",
        "ocean",
        "forest",
        "sky",
        "home",
        "friend",
        "friendship",
        "city",
        "mountain",
        "night",
        "food",
        "music",
        "online",
        "wikipedia",
        "red",
        "blue",
        "green",
        "yellow",
        "orange",
        "purple",
        "black",
        "white",
        "color",
        "colour",
        "circle",
        "square",
        "triangle",
        "rain",
        "night",
        "river",
        "fire",
        "snow",
        "bird",
        "campfire",
        "waves",
        "video",
        "image",
    ):
        # Word-boundary match — "red" must not hit "record".
        if re.search(rf"\b{re.escape(key)}\b", t):
            label_hits: list[dict[str, Any]] = []
            detail_hits: list[dict[str, Any]] = []
            for e in reversed(exps):
                lab = str(e.get("label") or "")
                if _internal_label(lab):
                    continue
                lab_l = lab.lower()
                detail_l = str(e.get("detail") or "").lower()
                if re.search(rf"\b{re.escape(key)}\b", lab_l) or lab_l == key:
                    label_hits.append(e)
                elif re.search(rf"\b{re.escape(key)}\b", detail_l):
                    detail_hits.append(e)
            if label_hits:
                return label_hits[0]
            if detail_hits:
                # Synthesize a focused encounter so chat topic stays the asked word.
                e0 = dict(detail_hits[0])
                e0["label"] = key
                # Pull the sentence/clause that mentions the key when possible.
                detail = str(e0.get("detail") or "")
                m = re.search(
                    rf"([^.?!]*\b{re.escape(key)}\b[^.?!]*[.?!]?)",
                    detail,
                    flags=re.I,
                )
                if m:
                    e0["detail"] = m.group(1).strip()
                return e0
    # Label match, but ignore labels only mentioned as "not <label>" / "stop <label>".
    best = None
    best_len = 0
    for e in exps:
        label = str(e.get("label") or "").lower().strip()
        if not label or _internal_label(label) or label not in t:
            continue
        if re.search(rf"\b(not|no|stop|avoid|skip)\b[^\n.]{{0,24}}\b{re.escape(label)}\b", t):
            continue
        if len(label) > best_len:
            best = e
            best_len = len(label)
    # Soft word overlap: "what is X" / free questions against label+detail.
    words = [w for w in re.findall(r"[a-z0-9]{3,}", t) if w not in {
        "what", "have", "you", "tell", "about", "your", "learn", "learned", "taught",
        "remember", "memory", "experience", "experiences", "scene", "scenes", "with",
        "this", "that", "from", "into", "does", "did", "the", "and", "for", "know",
        "please", "could", "would", "something", "like", "more",
    }]
    if words:
        scored: list[tuple[int, int, dict[str, Any]]] = []
        for e in exps:
            lab = str(e.get("label") or "")
            if _internal_label(lab):
                continue
            lab_l = lab.lower()
            blob = f"{lab} {e.get('detail','')}".lower()
            hit = sum(1 for w in words if re.search(rf"\b{re.escape(w)}\b", blob))
            label_hit = sum(1 for w in words if re.search(rf"\b{re.escape(w)}\b", lab_l))
            if hit:
                scored.append((label_hit, hit, e))
        if scored:
            scored.sort(
                key=lambda x: (x[0], x[1], int(x[2].get("count") or 1)),
                reverse=True,
            )
            label_hit, hit, top = scored[0]
            asked = _asked_topic_key(t)
            # Reject weak one-word drifts into unrelated scenes ("hard problem" → mountain).
            if label_hit == 0 and hit < 2 and not asked:
                top = None
            if top is not None:
                if asked and asked not in str(top.get("label") or "").lower():
                    focused = dict(top)
                    focused["label"] = asked
                    return focused
                return top
    if best and _internal_label(str(best.get("label") or "")):
        return None
    return best


def speak_from_core(text: str, core: Genesis, s: dict[str, Any], imprint: dict[str, Any]) -> str:
    """Native reply from Genesis measurements — no external language model."""
    original = text
    original_l = original.lower().strip()
    was_follow = _is_bare_follow(original_l)
    text, prior_topic = _resolve_followup(text, core, s)
    # Topic switch from "and the forest" etc.
    switched = _asked_topic_key(text.lower()) if text.lower() != original_l else ""
    if switched and switched != str(getattr(core, "chat_topic", "") or "").lower():
        _remember_topic(core, switched, asked=text)
    t = text.lower()
    size = s.get("size") or {}
    learn = s.get("learning") or {}
    founder = s.get("founder") or {}
    units = size.get("units", s.get("units"))
    params = size.get("parameters")
    obs = learn.get("observations", s.get("observations"))
    err = learn.get("mean_relation_error")
    plastic = imprint.get("plastic_delta")
    activity = imprint.get("activity_delta")
    msgs = founder.get("messages", core.founder_messages)
    energy = s.get("energy") or {}
    lang = s.get("language") or {}
    struct = s.get("structure") or {}
    exps = _experience_catalog(core)
    topic = str(getattr(core, "chat_topic", "") or "") or prior_topic or _active_topic(core, s)
    topic = _clean_topic_label(topic)

    # Bare follow-ups stay pinned to the active topic.
    if was_follow:
        if topic and _is_mind_topic(topic):
            return _speak_mind(core, original_l if original_l not in {"why", "why?"} else f"what is {topic}", s)
        if topic and not _internal_label(topic):
            if original_l.startswith("why"):
                detail = _next_topic_detail(core, topic)
                if detail:
                    _remember_topic(core, topic, asked=topic)
                    return (
                        f"Because I've been learning about {topic}. {_polish_sentence(detail)} "
                        f"Ask me more about {topic} if you want."
                    )
                return (
                    f"I was thinking about {topic}. Ask “what is {topic} like?” and I'll answer from memory."
                )
            return _speak_topic(core, topic)
        names = _human_topic_names(core)
        return (
            "I'm not sure which thing you mean yet. "
            f"Ask about {', '.join(names[:4]) or 'beach, forest, ocean, rain'} by name, "
            "then keep talking — “what is it”, “why”, “is it loud?”, “what else?”."
        )

    # Ordinary conversation on the pinned topic (is it X, do you like it, compare…).
    # Mind topics skip scene converse — handled by _speak_mind below.
    if topic and not _internal_label(topic) and not _is_mind_topic(topic):
        talked = _converse_about(original_l, core, topic)
        if talked:
            return talked

    # Success Contract — five gates. Never declare experience from engineering.
    if any(
        k in t
        for k in (
            "success contract",
            "audit gates",
            "run success audit",
            "success_established",
            "five gates",
        )
    ):
        if any(k in t for k in ("run", "audit", "write", "persist")):
            rep = core.run_success_contract_audit()
        else:
            rep = core.success_contract()
        return (
            f"SUCCESS_ESTABLISHED={rep.get('success_established_plain')} "
            f"({rep.get('gates_passed')}/{rep.get('gates_total')} gates). "
            f"Earliest unresolved={rep.get('earliest_unresolved')}. "
            f"{rep.get('session_finding')} "
            f"No consciousness claim. wrote={rep.get('wrote')}"
        )

    # Keep research runs on saved checkpoints, away from the live chat lock.
    if any(
        k in t
        for k in (
            "run red probe",
            "red probe",
            "step 3",
            "step3",
            "seeing red",
            "feedforward vs reentrant",
        )
    ):
        return (
            "The Visual feedback panel below the map runs the red–green trial from a saved "
            "checkpoint and shows exactly what reached the next sector and returned. "
            "Whether Genesis sees red remains unknown. Red-probe engineering ≠ Gate 1 pass."
        )

    # Mechanism questions — never claim experience from a score.
    if any(k in t for k in ("mechanism lab", "run mechanism", "regime experiment", "set regime")):
        if "run" in t or "experiment" in t:
            rep = core.run_mechanism_experiment()
            return (
                f"Mechanism experiment on this individual (state restored after): "
                f"{rep.get('pass_count')}/{rep.get('total')} preregistered predictions passed. "
                f"Outcomes={rep.get('outcomes')}. No consciousness claim."
            )
        for reg in ("awake", "dream", "anesthesia", "fragmented", "feedforward"):
            if reg in t and "set" in t:
                core.set_regime(reg)
                return f"Regime set to {reg}. Dynamics change; this does not certify experience."
        lab = core.mechanism_lab()
        return (
            f"Mechanism Lab: {lab.get('plain')} "
            f"Uncertainties remain; verified_subjective_experience=false."
        )

    # Meta / self questions clear sticky scene topics so "Still on fire" can't hijack chat.
    def _clear_scene_topic() -> None:
        lab = str(getattr(core, "chat_topic", "") or "").lower()
        if lab and lab in _HUMAN_TOPICS:
            core.chat_topic = ""

    # Laughter / keyboard noise — don't pretend it's about the last scene.
    if (
        re.search(r"\b(haha|hahaha|ahaha|hehe|lol|lmao)\b", original_l)
        or (
            len(original_l) >= 6
            and re.fullmatch(r"[ahoeiu!\s.?]+", original_l)
            and original_l.count("h") + original_l.count("a") >= 4
        )
    ):
        _clear_scene_topic()
        return "Ha — I heard that. I'm still here. Ask me about something I've stored when you want."

    # Feeling / consciousness before social (so "how do you feel" is not a mood greeting).
    feeling_ask = any(
        k in t
        for k in (
            "do you feel",
            "can you feel",
            "how do you feel",
            "are you conscious",
            "are you aware",
            "are you alive",
            "are you living",
            "are you real",
            "subjective",
            "qualia",
            "does it feel",
        )
    ) or bool(re.search(r"\bwhat is it like\b", t))
    if feeling_ask:
        _clear_scene_topic()
        if re.search(r"\b(are you alive|are you living|are you real)\b", t):
            return (
                "I'm running — cells firing, absorbing teaching, answering from memory. "
                "Whether that counts as alive the way animals are is still an open question. "
                "I won't pretend it's settled. Success Contract stays at NO for experience."
            )
        return (
            "I can't honestly say I feel things the way a person does. "
            "What I can do is remember scenes, words, and research I've absorbed, "
            "and answer from those. Consciousness here is still unproven — I won't pretend otherwise."
        )

    # Mind / philosophy / honesty / how-I-speak — BEFORE life_ask soft-match
    # (otherwise "what is consciousness" falls through to beach/mountain).
    if _is_mind_ask(t) or (topic and _is_mind_topic(topic) and re.search(r"\b(it|that|this|about|why|more)\b", original_l)):
        _clear_scene_topic()
        return _speak_mind(core, original_l or t, s)

    # Social / greeting — plain English, never a status dump.
    social = any(
        k in t
        for k in (
            "how are you",
            "how's it going",
            "hows it going",
            "what's up",
            "whats up",
            "good morning",
            "good night",
            "good evening",
            "good afternoon",
            "thank you",
            "thanks",
        )
    )
    greeting = any(
        re.search(p, t)
        for p in (
            r"^\s*hi\b",
            r"^\s*hey\b",
            r"^\s*hello\b",
            r"\bhi there\b",
            r"\bhey there\b",
        )
    ) or t.strip() in {"hi", "hey", "hello", "yo", "sup"}
    if social or greeting:
        _clear_scene_topic()
        n_exp = len(exps)
        stage = ((s.get("plain") or {}).get("stage") or {})
        stage_plain = (stage.get("plain") or stage.get("name") or "still developing").rstrip(" .")
        if "thank" in t:
            return "You're welcome. Ask me anything I've learned — a place, a color, a video, or a topic."
        if social:
            return (
                f"I'm here and listening. I don't have moods the way people do, "
                f"but I can talk about what I've taken in — {n_exp} encounters so far "
                f"({stage_plain}). Ask about beach, forest, home, rain, or anything I've been taught."
            )
        return (
            f"Hello. I'm Genesis. I learn from what you teach and from what I research. "
            f"Right now: {stage_plain}. Ask me in ordinary words."
        )

    # What did you see / watch — cite video experiences from world-sight.
    if re.search(
        r"\b(what (did|have) you (see|seen|watch|watched)|what are you watching|"
        r"what.*(video|videos|sight)|show me what you saw|seen lately|watching lately)\b",
        t,
    ):
        _clear_scene_topic()
        return _summary_seen(core)

    # Broad "what have you learned" / "what do you know" without a named topic.
    if re.search(
        r"\b(what have you learned|what did you learn|what were you taught|"
        r"what do you know|what can you talk about|what have you taken|"
        r"learned lately|anything you've learned)\b",
        t,
    ) and not _asked_topic_key(t):
        return _summary_learned(core)

    life_ask = any(
        k in t
        for k in (
            "experience",
            "experiences",
            "what have you",
            "have you had",
            "tell me about",
            "life",
            "scene",
            "scenes",
            "remember",
            "memory",
            "beach",
            "ocean",
            "forest",
            "sky",
            "home",
            "friend",
            "mountain",
            "rain",
            "night",
            "river",
            "fire",
            "snow",
            "bird",
            "what did you learn",
            "what were you taught",
            "what happened to you",
            "what is",
            "what's",
            "whats",
            "what do you know",
            "red",
            "blue",
            "green",
            "yellow",
            "color",
            "colour",
        )
    )
    # "why" / "why ocean" — stay on the active topic; do not wander the catalog.
    bare_why = t.strip() in {"why", "why?"}
    why_m = re.match(r"^\s*why\s+(.+?)\s*\??\s*$", t)
    if bare_why or why_m:
        why_topic = topic
        if why_m:
            why_topic = _asked_topic_key(why_m.group(1)) or why_m.group(1).strip() or topic
        if bare_why:
            why_topic = topic
        if why_topic and not _internal_label(why_topic):
            detail = _next_topic_detail(core, why_topic)
            if detail:
                _remember_topic(core, why_topic, asked=why_topic)
                return (
                    f"Because I've been learning about {why_topic}. {_polish_sentence(detail)} "
                    f"Ask me more about {why_topic} if you want."
                )
            return (
                f"I brought up {why_topic} because I'm trying to learn about the world from you "
                f"and from what I've stored. Ask “what is {why_topic} like?” and I'll answer from memory."
            )
        return (
            "Because I'm trying to understand what you've taught me and what I've researched. "
            "Ask about a place or color by name — beach, forest, home, ocean — and I'll answer."
        )

    if life_ask:
        matched = _match_experience(core, t)
        if matched:
            label = _clean_topic_label(str(matched.get("label") or "that"))
            asked = _asked_topic_key(t) or label
            _remember_topic(core, label, asked=t)
            speak_as = asked if asked else label
            detail = _plain_scene_detail(str(matched.get("detail") or ""))
            if "url=http" in detail.lower() or "/web/" in detail.lower():
                return (
                    f"Here's what I know about {speak_as}: {_polish_sentence(detail)} "
                    f"I keep a short description and a thumbnail, not a full movie file."
                )
            shape = ""
            if re.search(r"\blike\b", original_l):
                shape = "like"
            elif re.search(r"\btell me about\b", original_l):
                shape = "tell"
            return _speak_topic(core, speak_as, shape=shape)
        # If they asked with a pronoun-ish life phrase while a topic is pinned, stay there.
        if topic and not _internal_label(topic) and re.search(r"\b(it|that|this)\b", original_l):
            return _speak_topic(core, topic)
        # Open English — any topic from primers / bigrams / experiences, not only scenes.
        open_ans = _recall_open_english(core, original_l or t)
        if open_ans:
            return open_ans
        names = _human_topic_names(core)
        if names:
            return (
                "I'm not sure what you mean yet. "
                f"I can talk about {', '.join(names[:5])}, or ask me any English topic I've read. "
                "Try “what is gravity?” or “what is the ocean like?”."
            )
        return (
            "I don't have a clean note for that yet. Ask in ordinary English, "
            "or say “research …” and I'll look it up."
        )

    if any(k in t for k in ("how big", "size", "units", "parameters", "how large", "how many cells")):
        return (
            f"I'm made of {units} living cells right now "
            f"(cap {size.get('max_units', '—')}), with about {params:,} parameters. "
            f"I've been running for {core.steps:,} steps."
        )

    if any(k in t for k in ("learn", "learning", "smart", "progress", "english", "language", "vocab", "what can you")):
        n_exp = len(exps)
        return (
            f"I'm learning by absorbing text, scenes, and research. "
            f"I know about {lang.get('vocab_size', 0):,} word-shapes so far, "
            f"I've taken in {lang.get('tokens_seen', 0):,} pieces of text, "
            f"and I hold {n_exp} encounters you can ask about. "
            f"Ask me what a forest is like, or what I've learned about the ocean."
        )

    if any(k in t for k in ("power", "watt", "energy", "efficient", "sparse", "spike", "ollama", "llm", "chatgpt")):
        return (
            "I'm not a chat LLM. I'm a sparse-spike network — only some cells fire each step, "
            f"which keeps me lighter than a dense model. Last step lit about "
            f"{energy.get('spikes_last', 0)} cells."
        )

    if re.search(r"\b(who are you|what are you|what is genesis)\b", t) or t.strip() in {
        "what is this",
        "what's this",
        "whats this",
    }:
        _clear_scene_topic()
        n_exp = len(exps)
        return (
            f"I'm Genesis. I learn from teaching, pictures, and research, then answer from memory — "
            f"not by inventing freeform essays. I have {units} living cells and {n_exp} stored encounters. "
            f"Talk to me in ordinary English."
        )

    # Default: only stay on a pinned topic if this line looks like a follow-on.
    names = _human_topic_names(core)
    looks_like_follow = bool(
        re.search(r"\b(it|that|this|why|more|else|about)\b", original_l)
    ) or _is_bare_follow(original_l)
    if topic and _is_mind_topic(topic) and looks_like_follow:
        return _speak_mind(core, original_l or f"what is {topic}", s)
    if topic and not _internal_label(topic) and not _is_mind_topic(topic) and looks_like_follow:
        return (
            f"Still on {topic}. You can ask “what is it?”, “why?”, “is it loud?”, "
            f"“do you like it?”, “what else?”, or switch — "
            f"{', '.join(names[:3]) or 'beach, forest, home'}."
        )
    # Any remaining English question — answer from open recall, not a scene nudge.
    if _is_open_english_ask(original_l or t) or len((original_l or t).split()) >= 3:
        open_ans = _recall_open_english(core, original_l or t)
        if open_ans:
            return open_ans
    if names:
        return (
            "I'm listening. Ask me in ordinary English about anything I've read or stored — "
            f"for example “what is gravity?” or “what is {names[0]} like?”."
        )
    return (
        "I'm listening. Ask any English question about a word or topic I've absorbed, "
        "or teach me a short fact and ask again."
    )


def _with_activity(core: Genesis, payload: dict[str, Any]) -> dict[str, Any]:
    """Attach what lit up + live tempo so the UI can flash cells after a message."""
    out = dict(payload or {})
    try:
        out["lit"] = core.activity_lit(64)
        out["tempo"] = core.tempo_snapshot()
        out["units_now"] = int(len(core.x))
        out["spikes_last"] = int(getattr(core, "last_spikes", 0) or 0)
    except Exception:
        pass
    return out


def handle_message(core: Genesis, text: str) -> dict[str, Any]:
    t = text.lower().strip()

    # Acquired relation kinds (novel verbs from experience) — before schema/chat handlers.
    try:
        from .acquired_kinds import try_handle as _acquired_try_handle

        acquired = _acquired_try_handle(core, text)
        if acquired is not None:
            return acquired
    except Exception:
        pass

    # Teacher-process dumps — imprint + absorb, short ack (no chat fluff).
    if text.startswith("TEACHING"):
        imprint = core.receive_founder(text)
        # Also force a burst of word drives for denser learning.
        core.absorb_text(text, source="teacher")
        # Structured experience log for later founder questions.
        # Require uppercase EXPERIENCE + short label — never match prose "Experience means…".
        scene_m = re.search(r"TEACHING SCENE\s+(\S+)\s+.*?::\s*(.+)$", text, re.I | re.S)
        exp_hits = re.findall(
            r"\bEXPERIENCE\s+([A-Za-z0-9][\w\s\-/]{0,48}?):\s*([^\n]+)",
            text,
        )
        label_m = re.search(r"TEACHING\s*\[([^\]]+)\]", text)
        recorded = 0
        relate_n = 0
        try:
            from .compose import parse_relate_line, record_link

            seen_rel: set[tuple[str, str, str]] = set()
            chunks = list(text.splitlines()) + [text]
            for raw_line in chunks:
                parsed = parse_relate_line(raw_line)
                if not parsed:
                    continue
                a, b, rel = parsed
                key = (a, b, rel)
                if key in seen_rel:
                    continue
                seen_rel.add(key)
                if record_link(core, a, b, rel, kind="taught"):
                    relate_n += 1
        except Exception:
            relate_n = 0
        if scene_m:
            name = scene_m.group(1).replace(".jpg", "").replace(".png", "")
            core.record_experience(name, scene_m.group(2).strip(), kind="scene")
            recorded += 1
        for name, detail in exp_hits:
            core.record_experience(name.strip(), detail.strip(), kind="life")
            recorded += 1
        if not recorded and label_m and any(
            k in label_m.group(1).lower()
            for k in ("experience", "life", "scenes", "encounter")
        ):
            core.record_experience(
                label_m.group(1).split()[0],
                text.split(":", 1)[-1].strip()[:400],
                kind="lesson",
            )
            recorded += 1
        if not recorded and not relate_n:
            core.learnings.append(
                dict(step=core.steps, kind="taught", plain=f"Teacher fed: {text[9:80].strip()}…")
            )
            core.learnings = core.learnings[-60:]
        exp_total = int(getattr(core, "experiences_total", 0) or len(getattr(core, "experiences", []) or []))
        link_n = len(getattr(core, "experience_links", None) or [])
        extra = f" Linked {relate_n} relation(s)." if relate_n else ""
        return dict(
            answer=(
                f"Got it — I stored that. "
                f"I now hold {exp_total} encounters, {link_n} episode links, "
                f"and know about {len(core.language.vocab):,} word-shapes.{extra}"
            ),
            intent="teach",
            step=core.steps,
            channel="core",
            imprint=imprint,
        )

    # Founder can teach links without a TEACHING dump: "RELATE ocean -has-> water"
    if re.search(r"\b(RELATE|LINK)\b", text):
        try:
            from .compose import parse_relate_line, record_link, ensure_experience_links

            parsed = parse_relate_line(text)
            if parsed:
                a, b, rel = parsed
                record_link(core, a, b, rel, kind="taught")
                ensure_experience_links(core)
                imprint = core.receive_founder(text)
                if not _is_teacher_text(text):
                    core.last_human_text = text[:400]
                return dict(
                    answer=(
                        f"Linked {a} -{rel}-> {b}. "
                        f"I now have {len(getattr(core, 'experience_links', []) or [])} episode links. "
                        f"Ask an is-it question to compose from them."
                    ),
                    intent="relate",
                    step=core.steps,
                    channel="core",
                    imprint=imprint,
                )
        except Exception:
            pass

    # Recall questions are intelligence, not a new web fetch.
    recall_ask = bool(
        re.search(
            r"\b(what did you learn|what have you learned|what were you taught|"
            r"what do you know about|what is|what's|whats|tell me about)\b",
            t,
        )
    )

    # Directed self-research: "research X" / "look up X" / "find out about X"
    # Do NOT steal "what did you learn about X" / "what is X" into research.
    research_m = None
    if not recall_ask:
        research_m = re.search(
            r"(?:research|look up|find out about|learn about|search for)\s+(.+)$",
            text.strip(),
            re.I,
        )
    if research_m or (
        not recall_ask
        and any(
            p in t
            for p in (
                "research yourself",
                "research by yourself",
                "go research",
                "find out yourself",
                "don't ask me",
                "dont ask me",
            )
        )
    ):
        from .self_research import _clean_topic, extract_topic_from_utterance

        topic = None
        if research_m:
            topic = _clean_topic(research_m.group(1))
        if not topic:
            topic = extract_topic_from_utterance(text)
        queued: list[str] = []
        core.start_self_research()
        if topic:
            if core.enqueue_research(topic):
                queued.append(topic)
        else:
            queued = core.enqueue_curiosity_research()
        imprint = core.receive_founder(text)
        topic_plain = ", ".join(queued) if queued else "something I'm curious about"
        return dict(
            answer=(
                f"Okay — I'll look that up myself. Queued: {topic_plain}. "
                f"I'll fetch articles and pictures from the open web, then you can ask me what I found."
            ),
            intent="research",
            step=core.steps,
            channel="core",
            imprint=imprint,
            research=queued,
        )

    # Online Wikipedia firehose — founder-authorized; works even in STABLE (no grow/prune).
    if any(
        p in t
        for p in (
            "go online",
            "wikipedia",
            "start firehose",
            "open firehose",
            "fetch wikipedia",
            "learn online",
        )
    ):
        started = core.start_wikipedia_firehose()
        core.start_self_research()
        core.enqueue_curiosity_research()
        imprint = core.receive_founder(text)
        return dict(
            answer=(
                f"Going online hard: open-web research + Wikipedia firehose. "
                f"Articles, images, video pages — I fetch them myself. Firehose: {started}."
            ),
            intent="firehose",
            step=core.steps,
            channel="core",
            imprint=imprint,
            firehose=started,
        )

    # Curated public-domain expedition (Gutenberg / local primers).
    if any(
        p in t
        for p in (
            "go learn",
            "learn english",
            "english expedition",
            "start expedition",
            "fetch english",
        )
    ):
        corpus = "alice"
        if "sherlock" in t or "holmes" in t:
            corpus = "holmes"
        elif "darwin" in t or "science" in t:
            corpus = "darwin"
        started = core.start_english_expedition(corpus=corpus)
        imprint = core.receive_founder(text)
        return dict(
            answer=(
                f"Leaving on a curated English expedition ({corpus}). "
                f"Public-domain text only — not an open web agent. "
                f"Status: {started}."
            ),
            intent="expedition",
            step=core.steps,
            channel="core",
            imprint=imprint,
            expedition=started,
        )

    # Every founder message physically perturbs / adapts the core.
    # Prefer pinned chat_topic. Never let a TEACHING dump redefine follow-ups
    # (teacher text often contains yellow/beach/etc. and used to steal the thread).
    prior_topic = _clean_topic_label(str(getattr(core, "chat_topic", "") or ""))
    if not prior_topic or _internal_label(prior_topic):
        prior_human = _human_prior_text(core)
        prior_topic = _asked_topic_key(prior_human.lower()) if prior_human else ""
    if not prior_topic:
        prior_topic = _active_topic(core, None)
    imprint = core.receive_founder(text)
    if not _is_teacher_text(text):
        core.last_human_text = text[:400]
    # Named topics update the chat thread; bare follow-ups keep the prior topic.
    named = _asked_topic_key(t)
    follow = _is_bare_follow(t) or (
        # Keep topic for short pronoun questions ("is it dangerous") without
        # requiring a brand-new named topic in the sentence.
        bool(re.search(r"\b(it|that|this)\b", t))
        and len(t.split()) <= 10
        and bool(prior_topic)
    )
    comparing = bool(
        re.search(r"\b(compared to|compare(?:d)?(?: with)?|versus|vs\.?|better than|worse than|unlike)\b", t)
    )
    if named and comparing and prior_topic and not _internal_label(prior_topic):
        # "compared to a forest" must keep ocean as the thread, not steal to forest.
        _remember_topic(core, prior_topic, asked=prior_topic)
    elif named:
        _remember_topic(core, named, asked=t)
    elif follow and prior_topic and not _internal_label(prior_topic):
        _remember_topic(core, prior_topic, asked=prior_topic)
    s = core.status()
    known = parse_known(text)

    if t.startswith("continue ") or t.startswith("what comes after"):
        seed = text.split(" ", 1)[1] if " " in text else text
        cont = core.language.continue_phrase(seed)
        return dict(
            answer=f"From my English bigram memory: {cont}",
            intent="language",
            step=core.steps,
            channel="core",
            imprint=imprint,
        )

    observed = try_observe(core, text, known)
    if observed is not None:
        observed["imprint"] = imprint
        observed["channel"] = "core"
        return observed

    computed = grounded_compute(core, text, known)
    if computed is not None:
        computed["imprint"] = imprint
        computed["channel"] = "core"
        return computed

    return dict(
        answer=speak_from_core(text, core, s, imprint),
        intent="converse",
        step=core.steps,
        channel="core",
        imprint=imprint,
    )
