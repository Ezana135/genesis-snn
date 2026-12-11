"""Autonomous world learning from curated public-domain sources + local packs.

No founder trigger required. No open web agent — fixed allowlisted URLs / local files only.
"""
from __future__ import annotations

import json
import pathlib
import re
import urllib.request
from collections import Counter, defaultdict
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[2]
CORPUS_DIR = ROOT / "data" / "language"
WORLD_DIR = ROOT / "data" / "world"

# Curated public-domain allowlist only. Genesis picks these itself.
CURATED_SOURCES: list[tuple[str, str, str, str]] = [
    # name, url_or_local, domain, note — prefer mirrors that usually 200
    ("alice", "https://www.gutenberg.org/files/11/11-0.txt", "literature", "Alice in Wonderland"),
    ("holmes", "https://www.gutenberg.org/files/1661/1661-0.txt", "literature", "Sherlock Holmes"),
    ("aesop", "https://www.gutenberg.org/cache/epub/21/pg21.txt", "literature", "Aesop's Fables"),
    ("darwin", "https://www.gutenberg.org/cache/epub/1228/pg1228.txt", "science", "Origin of Species"),
    ("jekyll", "https://www.gutenberg.org/files/43/43-0.txt", "literature", "Jekyll and Hyde"),
    ("wells_time", "https://www.gutenberg.org/files/35/35-0.txt", "science", "The Time Machine"),
    ("pride", "https://www.gutenberg.org/files/1342/1342-0.txt", "literature", "Pride and Prejudice"),
    ("local_world", "local:world_primer.txt", "world", "Bundled world primer"),
    ("local_science", "local:science_primer.txt", "science", "Bundled science primer"),
    ("local_society", "local:society_primer.txt", "society", "Bundled society primer"),
    ("local_math", "local:math_primer.txt", "math", "Bundled math primer"),
    ("local_body", "local:body_primer.txt", "biology", "Bundled body primer"),
    ("local_experience", "local:experience_primer.txt", "experience", "What experience is"),
    ("local_scenes", "local:scenes_primer.txt", "scenes", "Beach forest city life scenes"),
]

TOKEN_RE = re.compile(r"[a-z']+")
MAX_FETCH_BYTES = 2_000_000
MAX_TOKENS_PER_EXPEDITION = 40_000


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def _write_bundled_primers() -> None:
    WORLD_DIR.mkdir(parents=True, exist_ok=True)
    primers = {
        "world_primer.txt": """
the sun is a star. earth orbits the sun. the moon orbits the earth.
water freezes at zero celsius and boils at one hundred celsius.
there are seven continents: africa antarctica asia europe north america south america australia.
the ocean covers most of the planet. rivers flow to the sea.
people live in cities and villages. language lets people share ideas.
day and night come from earth rotating. seasons come from earth's tilt.
fire needs fuel and oxygen. plants make food from sunlight.
animals eat plants or other animals. humans are animals that use tools.
""",
        "science_primer.txt": """
force equals mass times acceleration. energy is conserved.
electric current is charge flowing through a conductor.
gravity pulls masses together. light is electromagnetic radiation.
atoms make molecules. cells make organisms. dna carries hereditary information.
the scientific method tests ideas against observation and experiment.
heat is the motion of particles. sound is vibration through a medium.
magnets attract iron. circuits need a closed path.
stars fuse hydrogen into helium. galaxies contain billions of stars.
""",
        "society_primer.txt": """
families care for children. friends share time and trust.
laws coordinate large groups. trade exchanges goods and services.
stories teach and entertain. music and art shape feeling and meaning.
schools pass knowledge across generations. work builds what people need.
kindness and honesty help groups survive. conflict needs repair.
maps describe places. calendars describe time. money measures exchange.
questions drive learning. answers can be wrong and improved.
""",
        "math_primer.txt": """
numbers count and measure. addition joins amounts. subtraction takes away.
multiplication repeats addition. division splits into equal parts.
a prime has only itself and one as factors. zero is the empty quantity.
a line has length without width. a triangle has three sides.
pi relates a circle circumference to its diameter.
equations say two expressions are equal. proofs justify claims step by step.
infinity is larger than any finite count. probability weighs uncertain events.
""",
        "body_primer.txt": """
the heart pumps blood. lungs exchange oxygen and carbon dioxide.
the brain coordinates sensing and action. nerves carry signals.
bones support the body. muscles pull on bones to move.
stomach and intestines digest food. the liver cleans and stores.
skin protects and senses touch. eyes detect light. ears detect sound.
immune cells fight infection. sleep restores the body and mind.
genes influence traits. development turns a cell into an organism.
""",
    }
    for name, body in primers.items():
        path = WORLD_DIR / name
        if not path.exists():
            path.write_text(body.strip() + "\n", encoding="utf-8")


def ensure_corpus(name: str = "alice") -> pathlib.Path:
    _write_bundled_primers()
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    path = CORPUS_DIR / f"{name}.txt"
    if path.exists() and path.stat().st_size > 200:
        return path
    source = next((s for s in CURATED_SOURCES if s[0] == name), CURATED_SOURCES[0])
    _, loc, domain, note = source
    if loc.startswith("local:"):
        src = WORLD_DIR / loc.split(":", 1)[1]
        text = src.read_text(encoding="utf-8")
    else:
        req = urllib.request.Request(loc, headers={"User-Agent": "GenesisResearch/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                raw = r.read(MAX_FETCH_BYTES)
        except Exception as e:
            # Fall back to a local primer so a dead URL never stalls development.
            fallback = WORLD_DIR / "world_primer.txt"
            text = (
                f"source {name} unavailable ({e}). "
                + fallback.read_text(encoding="utf-8")
                + "\n"
                + (WORLD_DIR / "science_primer.txt").read_text(encoding="utf-8")
            )
            path.write_text(text, encoding="utf-8")
            (CORPUS_DIR / f"{name}.meta.json").write_text(
                json.dumps(dict(name=name, source=loc, domain=domain, note=note, error=str(e)), indent=2),
                encoding="utf-8",
            )
            return path
        text = raw.decode("utf-8", errors="ignore")
        start = text.find("*** START OF")
        end = text.find("*** END OF")
        if start != -1:
            text = text[start:]
            nl = text.find("\n")
            text = text[nl + 1 :] if nl != -1 else text
        if end != -1:
            text = text[:end]
    path.write_text(text, encoding="utf-8")
    (CORPUS_DIR / f"{name}.meta.json").write_text(
        json.dumps(dict(name=name, source=loc, domain=domain, note=note, bytes=len(text)), indent=2),
        encoding="utf-8",
    )
    return path


class LanguageMind:
    """Word→unit mapping + bigram memory; drives autonomous world learning."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.counts: Counter[str] = Counter()
        self.bigrams: dict[str, Counter[str]] = defaultdict(Counter)
        self.tokens_seen = 0
        self.expeditions = 0
        self.last_source = ""
        self.last_preview: list[str] = []
        self.busy = False
        self.status_msg = "idle"
        self.visited: dict[str, int] = {}  # corpus -> tokens absorbed
        self.autonomous = True
        self.last_auto_step = 0
        self.domain_tokens: Counter[str] = Counter()

    def dump(self) -> dict[str, Any]:
        top = self.counts.most_common(12)
        # Cap visited dump — firehose can create tens of thousands of wiki keys.
        visited_items = list(self.visited.items())
        visited_tail = dict(visited_items[-40:])
        return dict(
            vocab_size=len(self.vocab),
            vocab=len(self.vocab),
            tokens_seen=self.tokens_seen,
            expeditions=self.expeditions,
            last_source=self.last_source,
            top_words=[w for w, _ in top],
            busy=self.busy,
            status=self.status_msg,
            status_msg=self.status_msg,
            autonomous=self.autonomous,
            visited_count=len(self.visited),
            visited=visited_tail,
            domains=dict(self.domain_tokens),
            sample_continuations=self.sample_continuations(),
            catalog=[dict(name=n, domain=d, note=note) for n, _, d, note in CURATED_SOURCES],
        )

    def load(self, d: dict[str, Any]) -> None:
        self.vocab = {str(k): int(v) for k, v in (d.get("vocab") or {}).items()}
        self.counts = Counter({str(k): int(v) for k, v in (d.get("counts") or {}).items()})
        raw = d.get("bigrams") or {}
        self.bigrams = defaultdict(Counter)
        for a, nxt in raw.items():
            self.bigrams[str(a)] = Counter({str(b): int(c) for b, c in nxt.items()})
        self.tokens_seen = int(d.get("tokens_seen", 0))
        self.expeditions = int(d.get("expeditions", 0))
        self.last_source = d.get("last_source", "")
        self.visited = {str(k): int(v) for k, v in (d.get("visited") or {}).items()}
        self.domain_tokens = Counter({str(k): int(v) for k, v in (d.get("domains") or {}).items()})
        self.autonomous = bool(d.get("autonomous", True))
        self.last_auto_step = int(d.get("last_auto_step", 0))

    def serialize(self) -> dict[str, Any]:
        big = {}
        for a, ctr in self.bigrams.items():
            big[a] = dict(ctr.most_common(24))
        # Persist enough vocab to reach developmental stage-4 (integrated needs ≥20k).
        # Old 8k/6k caps silently blocked integrated forever across saves.
        vocab_cap = int(__import__("os").environ.get("GENESIS_VOCAB_SAVE_CAP", "50000"))
        counts_cap = int(__import__("os").environ.get("GENESIS_COUNTS_SAVE_CAP", "40000"))
        return dict(
            vocab=dict(list(self.vocab.items())[: max(8000, vocab_cap)]),
            counts=dict(self.counts.most_common(max(6000, counts_cap))),
            bigrams=big,
            tokens_seen=self.tokens_seen,
            expeditions=self.expeditions,
            last_source=self.last_source,
            visited=self.visited,
            domains=dict(self.domain_tokens),
            autonomous=self.autonomous,
            last_auto_step=self.last_auto_step,
        )

    def next_corpus(self) -> tuple[str, str]:
        """Pick least-visited curated source (domain, name). Prefer locals if many remote fails."""
        best = None
        best_score = None
        for name, loc, domain, _ in CURATED_SOURCES:
            score = self.visited.get(name, 0)
            # Bias toward untouched local primers when remotes keep failing.
            if loc.startswith("local:") and score == 0:
                score = -1
            if best_score is None or score < best_score:
                best = (name, domain)
                best_score = score
        return best or ("local_world", "world")

    def word_units(self, word: str, n_units: int, span: int = 5) -> list[int]:
        if word not in self.vocab:
            self.vocab[word] = len(self.vocab)
        h = abs(hash(word))
        base = h % max(n_units, 1)
        return [(base + i * 7) % n_units for i in range(span)]

    def drive_for_word(self, word: str, n_units: int) -> Any:
        import numpy as np

        u = np.zeros(n_units)
        for i, idx in enumerate(self.word_units(word, n_units)):
            u[idx] += 0.55 * (1.0 - 0.08 * i)
        return u

    def observe_transition(self, prev: str | None, word: str, domain: str | None = None) -> None:
        self.counts[word] += 1
        self.tokens_seen += 1
        if domain:
            self.domain_tokens[domain] += 1
        if prev:
            self.bigrams[prev][word] += 1

    def predict_next(self, word: str, k: int = 5) -> list[tuple[str, float]]:
        ctr = self.bigrams.get(word)
        if not ctr:
            return []
        total = sum(ctr.values()) or 1
        return [(w, c / total) for w, c in ctr.most_common(k)]

    def sample_continuations(self, seeds: list[str] | None = None) -> list[str]:
        seeds = seeds or [w for w, _ in self.counts.most_common(5)]
        out = []
        for s in seeds[:3]:
            chain = [s]
            cur = s
            for _ in range(6):
                nxt = self.predict_next(cur, k=3)
                if not nxt:
                    break
                cur = nxt[0][0]
                chain.append(cur)
            if len(chain) > 1:
                out.append(" ".join(chain))
        return out

    def continue_phrase(self, text: str, n: int = 8) -> str:
        from .voice import anti_repeat_chain

        toks = tokenize(text)
        if not toks:
            return "(no words yet)"
        cur = toks[-1]
        prefix = toks[-3:-1]
        chain = anti_repeat_chain(self.predict_next, cur, n=n)
        return " ".join(prefix + chain)

    def speak_about(self, topic: str, n: int = 12) -> str:
        """Build a short English phrase about a topic from bigram memory (no LLM)."""
        from .voice import anti_repeat_chain

        toks = tokenize(topic)
        if not toks:
            return ""
        # Prefer the content word with the richest outgoing bigrams.
        def _rich(w: str) -> int:
            ctr = self.bigrams.get(w)
            return sum(ctr.values()) if ctr else 0

        seeds = sorted(set(toks), key=_rich, reverse=True)
        stop = {
            "the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "is", "are",
            "was", "were", "be", "what", "how", "why", "who", "when", "where", "which",
            "does", "did", "do", "mean", "about", "like", "tell", "explain",
        }
        seeds = [w for w in seeds if w not in stop] or seeds
        best = ""
        for seed in seeds[:4]:
            if seed not in self.vocab and _rich(seed) <= 0:
                continue
            # Prefer "X is …" when that transition exists.
            chain: list[str]
            if (self.bigrams.get(seed) or {}).get("is", 0) > 0:
                chain = anti_repeat_chain(self.predict_next, "is", n=max(4, n - 1))
                chain = [seed] + chain
            else:
                chain = anti_repeat_chain(self.predict_next, seed, n=n)
            if len(chain) < 2:
                continue
            phrase = " ".join(chain)
            # Skip nearly-empty glue chains.
            content = [w for w in chain if w not in stop]
            if len(content) < 2:
                continue
            if len(phrase) > len(best):
                best = phrase
        return best
