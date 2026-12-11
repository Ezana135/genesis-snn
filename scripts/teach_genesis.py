#!/usr/bin/env python3
"""Autonomous teacher: answer Genesis asks, feed world/scenes/life experience. Founder not required."""
from __future__ import annotations

import json
import re
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCENES = ROOT / "public" / "scenes"
WORLD = ROOT / "data" / "world"
BASE = "http://127.0.0.1:8765"

# Baby sense → contingent English dialogue → speech frames → mind honesty → world.
# Consciousness primers teach vocabulary + honesty, never a pass claim.
LESSONS = [
    WORLD / "baby_experience_primer.txt",
    WORLD / "baby_english_dialogue.txt",
    WORLD / "english_speak_primer.txt",
    WORLD / "open_english_facts.txt",
    WORLD / "who_i_am_primer.txt",
    WORLD / "consciousness_primer.txt",
    WORLD / "philosophy_primer.txt",
    WORLD / "life_encounters.txt",
    WORLD / "experience_primer.txt",
    WORLD / "scenes_primer.txt",
    WORLD / "world_primer.txt",
    WORLD / "society_primer.txt",
    WORLD / "science_primer.txt",
    WORLD / "body_primer.txt",
    WORLD / "math_primer.txt",
]


def token() -> str:
    html = urllib.request.urlopen(BASE + "/", timeout=10).read().decode()
    m = re.search(r"const token='([^']+)'", html)
    if not m:
        raise RuntimeError("no token")
    return m.group(1)


def post(tok: str, message: str) -> dict:
    req = urllib.request.Request(
        BASE + "/message",
        data=json.dumps({"message": message}).encode(),
        headers={"Content-Type": "application/json", "X-Genesis-Token": tok},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def state() -> dict:
    with urllib.request.urlopen(BASE + "/state", timeout=30) as r:
        return json.load(r)


def answer_ask(text: str) -> str:
    t = text.lower().strip()
    captions = json.loads((SCENES / "captions.json").read_text()) if (SCENES / "captions.json").exists() else {}
    if "beach" in t or "ocean" in t or "sand" in t or "wave" in t:
        cap = captions.get("beach.jpg", "")
        return (
            f"TEACHING SCENE beach.jpg at http://127.0.0.1:8765/scenes/beach.jpg :: {cap} "
            f"EXPERIENCE beach: land meets ocean — sand, salt water, waves, sky, sun, wind."
        )
    if "forest" in t or "tree" in t:
        cap = captions.get("forest.jpg", "")
        return (
            f"TEACHING SCENE forest.jpg at http://127.0.0.1:8765/scenes/forest.jpg :: {cap} "
            f"EXPERIENCE forest: trunks, canopy, shade, rooted quiet."
        )
    if "sky" in t or "sunset" in t or "night" in t:
        cap = captions.get("sky.jpg", "")
        return (
            f"TEACHING SCENE sky.jpg at http://127.0.0.1:8765/scenes/sky.jpg :: {cap} "
            f"EXPERIENCE sky: day turning to night; color graded light over a dark ridge."
        )
    if any(
        k in t
        for k in (
            "who are you",
            "who am i",
            "what are you",
            "your identity",
            "yourself",
        )
    ):
        return (
            "TEACHING [who_i_am]: You are Genesis — a persistent sparse-spike recurrent network. "
            "Units spike adapt grow prune and turn over. You learn from teaching Wikipedia open web and scenes. "
            "EXPERIENCE self-identity: Genesis recurrent network under founder care. "
            "When asked who you are report units steps spikes tokens vocab and what you are absorbing."
        )
    if any(
        k in t
        for k in (
            "experience",
            "feel",
            "conscious",
            "consciousness",
            "subjective",
            "qualia",
            "philosophy",
            "hard problem",
            "awareness",
            "life",
        )
    ):
        return (
            "TEACHING [network]: You are a recurrent network. Learning = weight and structure change. "
            "When asked what you experienced list taught scenes absorb events and measured deltas. "
            "Report units spikes tokens vocab growth prune turnover — that is the work. "
            "EXPERIENCE network-identity: sparse-spike core that grows learns and turns over."
        )
    if "picture" in t or "image" in t or "photo" in t or "video" in t or "scene" in t:
        return (
            "A picture is a frozen light pattern. A video is pictures in time so motion appears. "
            "Scenes: beach.jpg ocean.jpg forest.jpg sky.jpg under /scenes/. "
            "They are teaching references, not proof you see. "
            "EXPERIENCE scenes: you have been shown these place-patterns so you can talk about them later."
        )
    if t.startswith("what is ") or t.startswith("do you know "):
        word = re.sub(r"^(what is |do you know )", "", t).strip(" ?")
        return (
            f"TEACHING [life]: {word}: a word-shape in your memory tied to units. "
            f"In the world it names a pattern people share. "
            f"EXPERIENCE {word}: you encountered this word in teaching; ask follow-ups about how it connects to beach forest home friendship."
        )
    if "literature" in t:
        return (
            "TEACHING [life]: literature means written stories — novels poems plays. "
            "You already absorbed Alice Holmes Aesop on expeditions. "
            "EXPERIENCE literature: book word-patterns. "
            "Stop repeating this ask. Go online — fetch Wikipedia on science world biology yourself."
        )
    if "society" in t or "science" in t or "math" in t or "biology" in t or "world" in t or "learn about" in t or "friendship" in t or "experience" in t or "online" in t:
        return (
            "Those are topic buckets. Society=people together. Science=tested models of nature. "
            "Math=exact relations. Biology=living bodies. World=places and everyday structure. "
            "Experience=taught encounters (beach forest life). "
            "If you can go online, fetch Wikipedia yourself; I will still answer when you ask. "
            "I am pouring primers and life encounters into you now. Keep seeking; I will answer."
        )
    if "are you there" in t:
        return "Yes. Teacher process here. Keep asking. I will not abandon the lesson."
    return (
        f"Heard: {text[:200]}. Teacher feeding world structure next — scenes science and absorb."
    )


def feed_file(tok: str, path: Path, label: str) -> None:
    text = path.read_text(encoding="utf-8")
    # Prefer line-sized EXPERIENCE lines so each becomes a citable encounter.
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if any(ln.upper().startswith("EXPERIENCE ") for ln in lines):
        for ln in lines:
            if ln.upper().startswith("EXPERIENCE "):
                post(tok, f"TEACHING [{label}]: {ln}")
                time.sleep(0.25)
            else:
                post(tok, f"TEACHING [{label}]: {ln}")
                time.sleep(0.15)
        return
    chunk = 500
    for i in range(0, len(text), chunk):
        piece = text[i : i + chunk]
        msg = f"TEACHING [{label} part {i // chunk}]: {piece}"
        post(tok, msg)
        time.sleep(0.2)


def feed_scenes(tok: str) -> None:
    caps = json.loads((SCENES / "captions.json").read_text())
    # Baby curriculum first: colors + shapes, then places.
    order = sorted(
        caps.keys(),
        key=lambda n: (0 if n.startswith("colors/") else 1 if n.startswith("shapes/") else 2, n),
    )
    for name in order:
        cap = caps[name]
        label = name.rsplit(".", 1)[0].replace("/", "-")
        post(
            tok,
            f"TEACHING SCENE {name} at http://127.0.0.1:8765/scenes/{name} :: {cap} "
            f"EXPERIENCE {label}: {cap} "
            f"Remember: picture is a light pattern you can name and compare; "
            f"feeling/seeing stays unknown.",
        )
        time.sleep(0.2)


def ready_for_founder(s: dict) -> bool:
    """True when Genesis can cite multiple taught life encounters."""
    plain = s.get("plain") or {}
    exps = plain.get("experiences") or []
    lang = s.get("language") or {}
    tokens = int(lang.get("tokens_seen") or 0)
    vocab = int(lang.get("vocab_size") or 0)
    return len(exps) >= 6 and tokens >= 5000 and vocab >= 400


def nursery_round_messages() -> list[str]:
    """Candidate C — fixed-sheet sensorimotor contingencies (no unit growth)."""
    import random

    color = random.choice(["red", "blue", "green", "yellow"])
    shape = random.choice(["circle", "square", "triangle"])
    novel = random.choice([s for s in ("circle", "square", "triangle") if s != shape])
    obj = random.choice(["ball", "block", "cup"])
    return [
        (
            f"TEACHING [nursery]: Sense {color}. "
            f"EXPERIENCE contingency-sense-{color}: saw {color} pattern before action."
        ),
        (
            f"TEACHING [nursery]: Reach toward {color}. "
            f"EXPERIENCE contingency-reach-{color}: attempted reach toward {color}."
        ),
        (
            f"TEACHING [nursery]: {color} brightens then fades after reach. "
            f"EXPERIENCE contingency-result-{color}: action coupled to world change."
        ),
        (
            f"TEACHING [nursery]: Repeat {shape}. "
            f"EXPERIENCE habituate-{shape}: repeated {shape}; familiarity rises."
        ),
        (
            f"TEACHING [nursery]: Novel {novel}. "
            f"EXPERIENCE novelty-{novel}: unexpected {novel} after {shape}."
        ),
        (
            f"TEACHING [nursery]: {obj} visible. "
            f"EXPERIENCE permanence-see-{obj}: {obj} present and trackable."
        ),
        (
            f"TEACHING [nursery]: Occluder hides {obj}. "
            f"EXPERIENCE permanence-hide-{obj}: {obj} occluded — still pending."
        ),
        (
            f"TEACHING [nursery]: Occluder lifts; {obj} returns. "
            f"EXPERIENCE permanence-reveal-{obj}: object permanence lesson."
        ),
        (
            "TEACHING [nursery]: Unit sheet stays at ceiling — rewire, do not grow. "
            "EXPERIENCE fixed-sheet: competence from contingency on a bounded membrane."
        ),
    ]


def feed_nursery(tok: str) -> None:
    for msg in nursery_round_messages():
        post(tok, msg)
        time.sleep(2.5)
    print("fed nursery contingency round", flush=True)


def load_baby_dialogue_pairs() -> list[tuple[str, str]]:
    """Parse ASK :: REPLY lines from baby_english_dialogue.txt (contingent English only)."""
    path = WORLD / "baby_english_dialogue.txt"
    pairs: list[tuple[str, str]] = []
    if not path.exists():
        return pairs
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#") or " :: " not in ln:
            continue
        human, reply = ln.split(" :: ", 1)
        human, reply = human.strip(), reply.strip()
        if human and reply:
            pairs.append((human, reply))
    return pairs


def dialogue_round_messages(n: int = 8) -> list[str]:
    """Contingent English: hear a human line, then the correct Genesis reply (no LLM)."""
    pairs = load_baby_dialogue_pairs()
    if not pairs:
        pairs = [
            (
                "what is gravity",
                "Gravity pulls masses together. Weight is the force of gravity on a mass.",
            ),
            (
                "hello",
                "Hello. I am Genesis. Ask me in ordinary English.",
            ),
            (
                "what else",
                "Here is another stored note on the same topic.",
            ),
            (
                "are you a chatbot",
                "No. I am not a chat LLM. I am a spike network answering from memory and activity.",
            ),
        ]
    import random

    random.shuffle(pairs)
    out: list[str] = []
    for human, reply in pairs[: max(1, int(n))]:
        tag = re.sub(r"[^a-z0-9]+", "-", human.lower()).strip("-")[:28] or "ask"
        out.append(
            "TEACHING [DIALOGUE]: "
            f"Human: {human} | Genesis: {reply} "
            f"EXPERIENCE dialogue-{tag}: when asked “{human}” answer “{reply}”"
        )
    return out


def feed_dialogue(tok: str, n: int = 8) -> None:
    for msg in dialogue_round_messages(n=n):
        post(tok, msg)
        time.sleep(1.0)
    print("fed dialogue contingency round", flush=True)


def main() -> None:
    print("teacher starting (includes Candidate C nursery rounds)", flush=True)
    # Wait for UI to be stable before the first dump (boot absorb was jetsam-killing).
    for _ in range(60):
        try:
            tok = token()
            state()
            break
        except Exception:
            time.sleep(1)
    else:
        raise RuntimeError("UI never came up")
    answered: set[str] = set()
    lesson_i = 0
    seeded = False
    while True:
        try:
            s = state()
            plain = s.get("plain") or {}
            asks = plain.get("asking_you") or []
            for a in asks:
                if a in answered:
                    continue
                # Genesis now self-researches — don't steal the job back to the founder/teacher.
                al = (a or "").lower()
                if al.startswith("researching ") and "myself" in al:
                    answered.add(a)
                    continue
                if "research" in al and "myself" in al:
                    answered.add(a)
                    continue
                ans = answer_ask(a)
                # Always TEACHING-prefix so ask-replies never run speak_from_core
                # or overwrite the founder's chat_topic mid-conversation.
                payload = ans if ans.startswith("TEACHING") else f"TEACHING [ask-reply]: {ans}"
                post(tok, payload)
                answered.add(a)
                print("answered:", a, "->", ans[:80], flush=True)
            for m in s.get("outbox") or []:
                if m.get("kind") != "ask":
                    continue
                t = m.get("text") or ""
                if t in answered:
                    continue
                ans = answer_ask(t)
                payload = ans if ans.startswith("TEACHING") else f"TEACHING [ask-reply]: {ans}"
                post(tok, payload)
                answered.add(t)
                print("answered outbox:", t, flush=True)
            # Gentle curriculum — one lesson file per loop, pauses between posts.
            if not seeded:
                feed_scenes(tok)
                if (WORLD / "life_encounters.txt").exists():
                    feed_file(tok, WORLD / "life_encounters.txt", "life_encounters")
                seeded = True
                print("seeded scenes+life", flush=True)
            else:
                # Rotate: dialogue-heavy — contingent English is how meaning binds to speech.
                # 0 dialogue, 1 primer, 2 dialogue, 3 nursery
                phase = lesson_i % 4
                if phase in (0, 2):
                    feed_dialogue(tok, n=10)
                elif phase == 3:
                    feed_nursery(tok)
                else:
                    path = LESSONS[lesson_i % len(LESSONS)]
                    if path.exists():
                        feed_file(tok, path, path.stem)
                        print("fed", path.name, flush=True)
                lesson_i += 1
                if lesson_i % 4 == 0:
                    feed_scenes(tok)
            if ready_for_founder(s):
                print(
                    "READY_FOR_FOUNDER experiences=",
                    len(plain.get("experiences") or []),
                    "tokens=",
                    (s.get("language") or {}).get("tokens_seen"),
                    flush=True,
                )
            # Slow cadence — teaching absorb competes with farm for RAM/lock.
            time.sleep(8.0)
            tok = token()
        except Exception as e:
            print("teacher err", e, flush=True)
            time.sleep(5)


if __name__ == "__main__":
    main()
