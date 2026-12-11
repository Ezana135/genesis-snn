"""Persistent Genesis individual: recurrent core + coupled learning + curiosity."""
from __future__ import annotations

import json
import math
import os
import pathlib
import threading
import time
from typing import Any

import numpy as np

from .curiosity import CuriosityController
from .environments import FAMILY_INDEX, LAWS, WORLD, sample_inputs
from .language import LanguageMind, ensure_corpus, tokenize
from .learning import OperatorBank, Relation
from .voice import compose_outreach, voice_stage

ROOT = pathlib.Path(__file__).resolve().parents[2]
ANCESTRAL = ROOT / "checkpoints" / "ancestral_seed_import.npz"
# Hard ceiling — grow/prune inside this bound. Override with GENESIS_MAX_UNITS.
MAX_UNITS = int(os.environ.get("GENESIS_MAX_UNITS", "16384"))  # raise via env; keep RAM headroom
MIN_UNITS = 64
# Operator-controlled per-launch budget. Override with GENESIS_MAX_SESSION.
MAX_SESSION = int(os.environ.get("GENESIS_MAX_SESSION", "5000000"))
SEED = 20
STATE_VERSION = 5
DTYPE = np.float32

# Sparse spike substrate — silence is cheap; spikes + synapses cost energy.
SPIKE_THRESH = 0.85  # default; each unit has its own adaptive thresh
SPIKE_RESET = -0.15
REFRACTORY_STEPS = 3
MEMBRANE_LEAK = 0.94
SYNAPSE_EPS = 0.025  # |weight| below this is treated as silent (no event)
TARGET_FIRE_RATE = 0.08  # homeostasis target spikes/step per unit
E_LEAK = 0.002  # relative energy per unit per step (baseline metabolism)
E_SPIKE = 1.0  # relative energy per spike
E_SYNAPSE = 0.04  # relative energy per delivered synaptic event
# Toy conversion from relative energy units → rough core-only watt proxy.
# Not a wall-meter reading; useful for sparse-vs-dense comparison on this process.
WATT_PER_REL_ENERGY_PER_SEC = 2.0e-5


class Genesis:
    keys = (
        "W",
        "A",
        "x",
        "f",
        "h",
        "q",
        "m",
        "slow",
        "rate",
        "recent",
        "v",
        "refract",
        "trace",
        "thresh",
        "fire_hz",
        "born",  # step a unit was created — newborns get a maturation grace before prune
    )

    def __init__(self, path: str | pathlib.Path, seed: int = SEED):
        self.path = pathlib.Path(path)
        self.seed = seed
        self.rng = np.random.default_rng(seed + 2026)
        self.steps = 0
        self.events: list[dict[str, Any]] = []
        self.pending: list[Any] = []
        self.counts = np.zeros(len(WORLD), int)
        self.growth: list[dict[str, Any]] = []
        self.rels = [Relation(len(k), fam) for k, _, fam in WORLD]
        self.bank = OperatorBank()
        for r in self.rels:
            self.bank.seed_relation(r)
        self.curiosity = CuriosityController(len(WORLD))
        self.lock = threading.RLock()
        # Founder /message waiters — firehose + develop yield so chat isn't stuck 20s+.
        self._msg_wait = 0
        # Defer np.savez_compressed off the /message lock (compressed W+A is ~7s at n=6144).
        self._save_needed = False
        self.session_steps = 0
        self.error: str | None = None
        self.leaders: set[int] = set()
        self.window: list[np.ndarray] = []
        self.last_growth_step = 0
        self.mode_budget = dict(external=0, revisit=0, internal=0)
        self.founder_messages = 0
        self.founder_imprints: list[dict[str, Any]] = []
        self.last_founder_text = ""
        self.last_human_text = ""  # last non-TEACHING founder chat line (follow-ups)
        self.chat_topic = ""  # last human-usable talk topic for "what is it" / "why"
        self.plastic_at_boot = None  # set after load/bootstrap
        self.prev_spikes: list[int] = []
        self.energy_total = 0.0
        self.spike_total = 0
        self.synapse_total = 0
        self.last_spikes = 0
        self.last_active = 0
        self.last_synapses = 0
        self.last_energy = 0.0
        self.last_dense_ops = 0
        self.last_sparse_ops = 0
        self.energy_window: list[float] = []
        self.prune_events: list[dict[str, Any]] = []
        self.prune_graveyard: list[dict[str, Any]] = []  # what was actually removed
        self.last_prune_step = 0
        self.language = LanguageMind()
        self._lang_thread: threading.Thread | None = None
        self.outbox: list[dict[str, Any]] = []
        self.last_speak_step = 0
        self.learnings: list[dict[str, Any]] = []
        # Taught/lived encounters the founder can ask about.
        self.experiences: list[dict[str, Any]] = []
        # Lifetime encounter count — the UI chart must not freeze at the ring-buffer cap.
        self.experiences_total: int = 0
        # Lifetime structural events — ring buffers are capped; UI must use these totals.
        self.growth_events_total: int = 0
        self.prune_events_total: int = 0
        # Episode graph for compositional answers (RELATE / shared features).
        self.experience_links: list[dict[str, Any]] = []
        # Acquired relation kinds (experience → new representation kinds).
        self.acquired_kinds: dict[str, Any] = {"kinds": {}, "edges": [], "chains": []}
        self.unit_history: list[dict[str, Any]] = []  # {step, units, t, added?}
        # Continuous development samples (not only grow/prune) — for the live chart.
        self.development_log: list[dict[str, Any]] = []
        self._status_cache: dict[str, Any] | None = None
        self._graph_cache: dict[str, Any] | None = None
        self._graph_cache_step: int = -1
        # Wall-clock tempo marks for spikes/steps/tokens per second.
        self._tempo_wall = time.time()
        self._tempo_step = 0
        self._tempo_spikes = 0
        self._tempo_tokens = 0
        self._tempo_growth = 0
        self._tempo_prune = 0
        self._last_tempo: dict[str, Any] = {}
        self._last_lit: list[int] = []
        self._last_dev_sample_step = -10_000
        # Mechanism Lab substrate (causal, not SE checklist).
        self.regime = "awake"  # awake|dream|anesthesia|fragmented|feedforward
        self.workspace = np.zeros(8, dtype=DTYPE)
        self.self_state = np.zeros(16, dtype=DTYPE)
        self.sensory_trace = np.zeros(0, dtype=DTYPE)  # filled in _ensure_spike_state
        self.endogenous_drive_ema = 0.0
        self.exogenous_drive_ema = 0.0
        self.mechanism_experiments: list[dict[str, Any]] = []
        self.red_probe_experiments: list[dict[str, Any]] = []
        self.last_red_probe: dict[str, Any] | None = None
        self.last_turnover_step = -10_000
        self._firehose_on = False
        self._research_on = False
        self._sight_on = False
        self._research_recent: list[str] = []
        self.last_research_step = 0
        self.last_sight_step = 0
        import queue as _queue

        self._research_q: _queue.Queue = _queue.Queue(maxsize=24)

        if self.path.exists():
            self._load()
        else:
            self._bootstrap_from_ancestral()
        self._ensure_spike_state()
        if self.plastic_at_boot is None:
            self.plastic_at_boot = float(np.linalg.norm(self.A))

    def _bootstrap_from_ancestral(self) -> None:
        """Load public ancestral seed if present; otherwise start a fresh sparse sheet."""
        if ANCESTRAL.is_file():
            with np.load(ANCESTRAL, allow_pickle=False) as z:
                i = list(z["seeds"]).index(self.seed)
                for k in ("W", "A", "x", "f", "h", "q", "m"):
                    setattr(self, k, z[k][i].copy())
            self.slow = np.zeros_like(self.x)
            self.rate = np.ones_like(self.x) * 0.001
            self.recent = np.zeros_like(self.x)
            return
        self._init_fresh_sheet()

    def _init_fresh_sheet(self) -> None:
        """Cold start for clones without checkpoints/ancestral_seed_import.npz."""
        n = max(MIN_UNITS, 128)
        scale = 0.08 / max(1.0, np.sqrt(n))
        self.W = (self.rng.normal(0.0, scale, size=(n, n))).astype(DTYPE)
        np.fill_diagonal(self.W, 0.0)
        # Sparse-ish: zero most synapses
        mask = self.rng.random((n, n)) < 0.08
        np.fill_diagonal(mask, False)
        self.W *= mask.astype(DTYPE)
        self.A = np.zeros((n, n), dtype=DTYPE)
        self.x = self.rng.normal(0.0, 0.05, size=n).astype(DTYPE)
        self.f = np.full(n, 0.2, dtype=DTYPE)
        self.h = np.zeros(n, dtype=DTYPE)
        self.q = np.full(n, 0.2, dtype=DTYPE)
        self.m = np.full(n, 0.5, dtype=DTYPE)
        self.slow = np.zeros(n, dtype=DTYPE)
        self.rate = np.ones(n, dtype=DTYPE) * 0.001
        self.recent = np.zeros(n, dtype=DTYPE)

    def _ensure_spike_state(self) -> None:
        n = len(self.x)
        # Cast core tensors to float32 for bigger nets / faster BLAS.
        for k in ("W", "A", "x", "f", "h", "q", "m", "slow", "rate", "recent"):
            if hasattr(self, k):
                setattr(self, k, np.asarray(getattr(self, k), dtype=DTYPE))
        if not hasattr(self, "v") or getattr(self, "v", None) is None or len(self.v) != n:
            self.v = (np.tanh(self.x) * 0.4).astype(DTYPE)
        else:
            self.v = np.asarray(self.v, dtype=DTYPE)
        if not hasattr(self, "refract") or getattr(self, "refract", None) is None or len(self.refract) != n:
            self.refract = np.zeros(n, dtype=np.int16)
        if not hasattr(self, "workspace") or getattr(self, "workspace", None) is None:
            self.workspace = np.zeros(8, dtype=DTYPE)
        if not hasattr(self, "self_state") or getattr(self, "self_state", None) is None:
            self.self_state = np.zeros(16, dtype=DTYPE)
        if not hasattr(self, "sensory_trace") or getattr(self, "sensory_trace", None) is None or len(self.sensory_trace) != n:
            self.sensory_trace = np.zeros(n, dtype=DTYPE)
        else:
            self.sensory_trace = np.asarray(self.sensory_trace, dtype=DTYPE)
        if not hasattr(self, "regime"):
            self.regime = "awake"
        if not hasattr(self, "mechanism_experiments"):
            self.mechanism_experiments = []
        if not hasattr(self, "red_probe_experiments"):
            self.red_probe_experiments = []
        if not hasattr(self, "last_red_probe"):
            self.last_red_probe = None
        if not hasattr(self, "trace") or getattr(self, "trace", None) is None or len(self.trace) != n:
            self.trace = np.zeros(n, dtype=DTYPE)
        else:
            self.trace = np.asarray(self.trace, dtype=DTYPE)
        if not hasattr(self, "thresh") or getattr(self, "thresh", None) is None or len(self.thresh) != n:
            self.thresh = np.full(n, SPIKE_THRESH, dtype=DTYPE)
        else:
            self.thresh = np.asarray(self.thresh, dtype=DTYPE)
        if not hasattr(self, "fire_hz") or getattr(self, "fire_hz", None) is None or len(self.fire_hz) != n:
            self.fire_hz = np.zeros(n, dtype=DTYPE)
        else:
            self.fire_hz = np.asarray(self.fire_hz, dtype=DTYPE)
        if not hasattr(self, "born") or getattr(self, "born", None) is None or len(self.born) != n:
            # Legacy states: treat everyone as mature (born=0).
            self.born = np.zeros(n, dtype=np.int32)
        else:
            self.born = np.asarray(self.born, dtype=np.int32)

    def _load(self) -> None:
        with np.load(self.path, allow_pickle=False) as z:
            for k in ("W", "A", "x", "f", "h", "q", "m", "slow", "rate", "recent"):
                setattr(self, k, z[k].copy())
            for k in ("v", "refract", "trace", "thresh", "fire_hz", "born"):
                if k in z.files:
                    setattr(self, k, z[k].copy())
            d = json.loads(str(z["meta"]))
        if d.get("version", 2) > STATE_VERSION:
            raise RuntimeError(f"Unsupported state version {d.get('version')}")
        self.seed = d["seed"]
        self.steps = d["steps"]
        self.events = d["events"]
        self.growth = d["growth"]
        counts = np.array(d["counts"], int)
        if len(counts) < len(WORLD):
            counts = np.r_[counts, np.zeros(len(WORLD) - len(counts), int)]
        self.counts = counts
        self.pending = d.get("pending", [])
        self.rng.bit_generator.state = d["rng"]
        self.leaders = set(d.get("leaders", []))
        self.window = [np.array(w) for w in d.get("window", [])]
        self.last_growth_step = self.growth[-1]["step"] if self.growth else 0
        # Relations may grow if new ports were added after older checkpoints.
        saved = d.get("rels", [])
        for i, rd in enumerate(saved):
            if i < len(self.rels):
                self.rels[i].load(rd)
        if "bank" in d:
            self.bank.load(d["bank"])
        if "curiosity" in d:
            self.curiosity.load(d["curiosity"])
        self.mode_budget = d.get("mode_budget", self.mode_budget)
        self.founder_messages = int(d.get("founder_messages", 0))
        self.founder_imprints = list(d.get("founder_imprints", []))
        self.last_founder_text = d.get("last_founder_text", "")
        self.last_human_text = str(d.get("last_human_text", getattr(self, "last_human_text", "")) or "")
        self.chat_topic = str(d.get("chat_topic", getattr(self, "chat_topic", "")) or "")
        self.plastic_at_boot = float(d.get("plastic_norm", np.linalg.norm(self.A)))
        self.energy_total = float(d.get("energy_total", 0.0))
        self.spike_total = int(d.get("spike_total", 0))
        self.synapse_total = int(d.get("synapse_total", 0))
        self.prev_spikes = list(d.get("prev_spikes", []))
        self.prune_events = list(d.get("prune_events", []))
        self.prune_graveyard = list(d.get("prune_graveyard", []))[-200:]
        self.last_prune_step = int(d.get("last_prune_step", 0))
        # Lifetime totals (never freeze at ring-buffer length in the UI).
        uh = list(d.get("unit_history", []) or [])
        uh_removed = sum(int(h.get("removed") or 0) for h in uh if isinstance(h, dict))
        uh_added = sum(int(h.get("added") or 0) for h in uh if isinstance(h, dict))
        self.prune_events_total = max(
            int(d.get("prune_events_total", 0) or 0),
            len(self.prune_events),
            uh_removed,
        )
        # growth list loaded earlier as self.growth
        grow_len = len(getattr(self, "growth", None) or [])
        self.growth_events_total = max(
            int(d.get("growth_events_total", 0) or 0),
            grow_len,
            uh_added,
        )
        if "language" in d:
            self.language.load(d["language"])
        self.outbox = list(d.get("outbox", []))[-80:]
        self.last_speak_step = int(d.get("last_speak_step", 0))
        self.learnings = list(d.get("learnings", []))[-60:]
        self.experiences = list(d.get("experiences", []))[-200:]
        # Prefer persisted lifetime total; otherwise reconstruct from stored counts.
        stored_total = int(d.get("experiences_total", 0) or 0)
        counted = sum(int(x.get("count", 1) or 1) for x in self.experiences)
        self.experiences_total = max(stored_total, counted, len(self.experiences))
        self.experience_links = list(d.get("experience_links", []))[-400:]
        try:
            from .acquired_kinds import restore as _restore_acquired_kinds

            _restore_acquired_kinds(self, d.get("acquired_kinds"))
        except Exception:
            self.acquired_kinds = {"kinds": {}, "edges": [], "chains": []}
        try:
            from .compose import ensure_experience_links

            ensure_experience_links(self)
        except Exception:
            pass
        self.unit_history = list(d.get("unit_history", self.unit_history))[-800:]
        self.development_log = list(d.get("development_log", []) or [])
        self._trim_development_span()

    def record_experience(self, label: str, detail: str, kind: str = "taught") -> None:
        """Store a citable encounter (scene/lesson). Not a claim of feeling."""
        from .compose import extract_features, ensure_experience_links

        label = (label or "encounter").strip().lower()[:80]
        detail = (detail or "").strip()[:400]
        if not detail:
            return
        features = extract_features(label, detail)
        # Dedup recent identical labels with similar detail.
        for prev in self.experiences[-12:]:
            if prev.get("label") == label and prev.get("detail", "")[:80] == detail[:80]:
                prev["step"] = self.steps
                prev["count"] = int(prev.get("count", 1)) + 1
                prev["features"] = features or prev.get("features") or []
                self.experiences_total = int(getattr(self, "experiences_total", 0) or 0) + 1
                ensure_experience_links(self)
                return
        self.experiences.append(
            dict(
                step=self.steps,
                kind=kind,
                label=label,
                detail=detail,
                count=1,
                features=features,
            )
        )
        self.experiences = self.experiences[-200:]
        self.experiences_total = int(getattr(self, "experiences_total", 0) or 0) + 1
        self.learnings.append(
            dict(step=self.steps, kind="experience", plain=f"Experienced/taught: {label} — {detail[:120]}")
        )
        self.learnings = self.learnings[-60:]
        ensure_experience_links(self)

    def event(self, kind: str, **info: Any) -> None:
        self.events.append(dict(step=self.steps, kind=kind, **info))
        self.events = self.events[-240:]

    def influence(self) -> np.ndarray:
        E = 2.5 * self.W + self.A
        g = np.clip(1.6 - 1.3 * self.f, 0.25, 1.6)
        z = np.tanh(E @ (g * self.x) - 0.85 * self.h - 1.5 * self.slow)
        return np.linalg.norm(0.25 * (1 - z * z)[:, None] * E * g[None, :], axis=0)

    def core_summary(self) -> np.ndarray:
        """Fixed-size digest of current core state for coupled prediction/learning."""
        x = self.x
        n = len(x)
        chunks = np.array_split(x, 4)
        means = [float(np.mean(c)) for c in chunks]
        norms = [float(np.linalg.norm(c) / max(len(c), 1)) for c in chunks]
        return np.tanh(np.array(means + norms, dtype=float))

    def attention_gate(self, port: int) -> float:
        inf = self.influence()
        # Units near port-indexed loci acquire influence that gates learning updates.
        idx = (np.arange(8) + port * 7) % len(inf)
        local = float(np.mean(inf[idx]))
        global_max = float(np.max(inf) + 1e-9)
        hist = 0.5 + 0.5 * np.tanh(self.rels[port].progress)
        return float(np.clip(0.25 + 0.75 * (local / global_max) * hist, 0.08, 1.0))

    def dense_pressure(
        self, drive: np.ndarray | None = None, *, blocked_projection: tuple[slice, slice] | None = None
    ) -> None:
        """Full n×n matmuls — this is what pushes Activity Monitor past one-core 100%."""
        n = len(self.x)
        x = self.x.astype(DTYPE, copy=False)
        hx = self.W @ x
        ax = self.A @ x
        if blocked_projection is not None:
            target, source = blocked_projection
            hx[target] -= self.W[target, source] @ x[source]
            ax[target] -= self.A[target, source] @ x[source]
        y = np.tanh(2.5 * hx + ax + (0 if drive is None else drive) - 0.85 * self.h)
        self.x = np.clip(0.85 * self.x + 0.15 * y, -1.5, 1.5).astype(DTYPE)
        self.last_dense_ops = int(n * n * 2)
        self.last_sparse_ops = int(n * n * 2)

    def core_step(
        self,
        u: np.ndarray | None = None,
        adapt: bool = True,
        *,
        blocked_projection: tuple[slice, slice] | None = None,
        record_history: bool = True,
        forced_input_spikes: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        """Spike step + optional dense matrix pressure (multi-core BLAS)."""
        from .mechanism import (
            apply_regime_post_spike,
            filter_synaptic_posts,
            mechanism_drive,
            recurrent_scale,
            update_self_and_workspace,
        )

        n = len(self.x)
        raw = np.zeros(n, dtype=DTYPE) if u is None else np.asarray(u, dtype=DTYPE)
        # Workspace / self-state / endogenous drive participate in the membrane update.
        drive = mechanism_drive(self, raw)
        g = np.clip(1.6 - 1.3 * self.f, 0.25, 1.6)
        rscale = recurrent_scale(self)

        # Dense path: founder wants the whole machine, not one-core sparse silence.
        if os.environ.get("GENESIS_DENSE", "1") != "0" and rscale > 0:
            self.dense_pressure(drive, blocked_projection=blocked_projection)
        elif os.environ.get("GENESIS_DENSE", "1") != "0" and rscale <= 0:
            # Feedforward control: external/endo drive only, no W/A pressure.
            y = np.tanh(drive - 0.85 * self.h)
            self.x = np.clip(0.85 * self.x + 0.15 * y, -1.5, 1.5).astype(DTYPE)

        # Leak + external drive (O(n) metabolism — unavoidable baseline).
        self.v *= MEMBRANE_LEAK
        self.v += drive
        self.v -= 0.04 * self.h + 0.08 * self.slow
        self.refract = np.maximum(0, self.refract - 1)
        self.trace *= 0.92

        # Event delivery: prior spikes + top active rate-units (bounded, sparse).
        syn_events = 0
        active_posts: set[int] = set(int(i) for i in np.where(np.abs(drive) > 1e-6)[0])
        emitters = list(self.prev_spikes) if rscale > 0 else []
        spike_emitters = set(emitters)
        rate_cand = np.flatnonzero(np.abs(self.x) > 0.12) if rscale > 0 else np.asarray([], dtype=int)
        if rate_cand.size:
            if rate_cand.size > 10:
                rate_cand = rate_cand[np.argsort(np.abs(self.x[rate_cand]))[-10:]]
            for pre in rate_cand:
                if int(pre) not in spike_emitters:
                    emitters.append(int(pre))
        for pre in emitters:
            col = rscale * (2.5 * self.W[:, pre] + self.A[:, pre])
            mask = (np.abs(col) >= SYNAPSE_EPS) & (self.refract == 0)
            if blocked_projection is not None:
                target, source = blocked_projection
                if source.start <= pre < source.stop:
                    mask[target] = False
            posts = np.flatnonzero(mask)
            posts = filter_synaptic_posts(self, int(pre), posts)
            if posts.size == 0:
                continue
            scale = float(g[pre])
            if pre not in spike_emitters:
                scale *= 0.35 * abs(float(self.x[pre]))  # soft rate event, weaker than a spike
            self.v[posts] += col[posts] * scale
            syn_events += int(posts.size)
            active_posts.update(int(p) for p in posts)

        # Fire where membrane crossed *per-unit* threshold and not refractory.
        can_fire = (self.refract == 0) & (self.v >= self.thresh)
        if forced_input_spikes is not None:
            inputs, fired_inputs = forced_input_spikes
            can_fire[inputs] = False
            can_fire[fired_inputs] = True
        spikes_idx = np.flatnonzero(can_fire)
        spike_vec = np.zeros(n)
        if spikes_idx.size:
            self.v[spikes_idx] = SPIKE_RESET
            self.refract[spikes_idx] = REFRACTORY_STEPS
            spike_vec[spikes_idx] = 1.0
            self.trace[spikes_idx] += 1.0

        # Rate code for downstream modules (curiosity / influence / UI).
        y = 0.88 * self.x + 0.12 * (2.0 * spike_vec - 0.05)
        y = np.clip(y, -1.5, 1.5)

        # Frequency tracking + threshold homeostasis (when to fire).
        self.fire_hz = 0.995 * self.fire_hz + 0.005 * spike_vec
        if adapt:
            # Too hot → harder to fire; too quiet → easier. Bounded.
            self.thresh += 0.002 * (self.fire_hz - TARGET_FIRE_RATE)
            self.thresh = np.clip(self.thresh, 0.35, 1.6)
            self.f += 0.021 * (spike_vec - self.f)
            self.h += 0.05 * (y - self.h)
            self.slow += 0.003 * (y - self.slow)
            self.q += 0.02 * ((y - self.x) ** 2 - self.q)
            self.m += 0.006 * (0.1 + 0.8 * np.tanh(self.q) - self.m)
            self.rate += 0.002 * (0.0005 + 0.004 * np.minimum(self.q, 1) - self.rate)
            # STDP-like: only rows/cols touched by spikes (sparse plasticity / strength).
            if spikes_idx.size:
                pre_elig = self.trace
                for post in spikes_idx:
                    dw = self.rate[post] * (1.0 - self.m[post]) * pre_elig
                    self.A[post, :] += dw
                    self.A[post, post] = 0.0
                self.A *= 0.9992
                cap = 0.35 * np.linalg.norm(self.W, axis=1)
                self.A *= np.minimum(1, cap / np.maximum(np.linalg.norm(self.A, axis=1), 1e-12))[:, None]
            self.recent += 0.05 * (spike_vec - self.recent)

        # Energy model: leak all units + spikes + synaptic events.
        dense_ops = n * n  # what the old dense matrix multiply cost every step
        sparse_ops = n + syn_events + int(spikes_idx.size) * max(int(spikes_idx.size), 1)
        step_energy = E_LEAK * n + E_SPIKE * float(spikes_idx.size) + E_SYNAPSE * syn_events
        self.energy_total += step_energy
        self.spike_total += int(spikes_idx.size)
        self.synapse_total += syn_events
        self.last_spikes = int(spikes_idx.size)
        self.last_active = len(active_posts) + int(spikes_idx.size)
        self.last_synapses = syn_events
        self.last_energy = step_energy
        self.last_dense_ops = dense_ops
        self.last_sparse_ops = sparse_ops
        self.energy_window.append(step_energy)
        self.energy_window = self.energy_window[-64:]

        self.prev_spikes = [int(i) for i in spikes_idx]
        self.x = y
        # Mechanism hooks: higher-order + workspace update; regime OFF-periods etc.
        update_self_and_workspace(self, spikes_idx)
        apply_regime_post_spike(self, spikes_idx)
        self.steps += 1
        self.session_steps += 1
        if record_history and self.steps % 3 == 0:
            inf = self.influence()
            self.leaders.add(int(np.argmax(inf)))
            self.window.append(y.copy())
            self.window = self.window[-128:]

    def _utility_scores(self) -> np.ndarray:
        """Per-unit usefulness — fire + influence proxy + plastic strength."""
        fire = self.fire_hz / (float(self.fire_hz.max()) + 1e-9)
        strength = np.linalg.norm(self.A, axis=1) + np.linalg.norm(self.A, axis=0)
        strength = strength / (float(strength.max()) + 1e-9)
        # Cheap influence proxy (full influence() is O(n²) — too heavy for every prune).
        act = np.abs(self.x) / (float(np.abs(self.x).max()) + 1e-9)
        return 0.45 * fire + 0.35 * act + 0.20 * strength

    def _mature_mask(self) -> np.ndarray:
        """Units past maturation grace — newborns are protected from prune (human-like)."""
        grace = max(32, int(os.environ.get("GENESIS_MATURE_STEPS", "200")))
        age = int(self.steps) - np.asarray(self.born, dtype=np.int32)
        return age >= grace

    def _grow_units(self, k: int, rank: float = 1.0, kind: str = "growth") -> dict[str, Any] | None:
        """Append k new units wired from recent activity (or noise if window thin)."""
        if k <= 0:
            return None
        n = len(self.x)
        if n + k > MAX_UNITS:
            k = MAX_UNITS - n
        if k <= 0:
            return None
        try:
            if len(self.window) >= 2:
                H = np.asarray(self.window, dtype=DTYPE)
                H = H - H.mean(0)
                _, s, V = np.linalg.svd(H, full_matrices=False)
                p = s * s
                rank = float((p.sum() ** 2) / (p @ p + 1e-12))
                base = V[: min(k, V.shape[0])]
                if base.shape[0] < k:
                    extra = self.rng.normal(0, 0.1, size=(k - base.shape[0], n)).astype(DTYPE)
                    base = np.vstack([base, extra])
            else:
                base = self.rng.normal(0, 0.1, size=(k, n)).astype(DTYPE)
            base = np.asarray(base, dtype=DTYPE)
            W = np.zeros((n + k, n + k), dtype=DTYPE)
            W[:n, :n] = self.W
            W[n:, :n] = 0.55 * base
            W[:n, n:] = 0.18 * base.T
            W[n:, n:] = np.eye(k, dtype=DTYPE) * 0.2
            self.W = W
            self.A = np.pad(self.A, ((0, k), (0, k)))
            self.x = np.concatenate([self.x, np.tanh(base @ self.x[:n]).astype(DTYPE)])
            for name, value in [
                ("f", 0.2),
                ("h", 0.0),
                ("q", 0.2),
                ("m", 0.5),
                ("slow", 0.0),
                ("rate", 0.001),
                ("recent", 0.0),
            ]:
                setattr(self, name, np.concatenate([getattr(self, name), np.full(k, value, dtype=DTYPE)]))
            self.v = np.concatenate([self.v, np.zeros(k, dtype=DTYPE)])
            self.refract = np.concatenate([self.refract, np.zeros(k, dtype=np.int16)])
            self.trace = np.concatenate([self.trace, np.zeros(k, dtype=DTYPE)])
            self.thresh = np.concatenate([self.thresh, np.full(k, SPIKE_THRESH, dtype=DTYPE)])
            self.fire_hz = np.concatenate([self.fire_hz, np.zeros(k, dtype=DTYPE)])
            self.born = np.concatenate([self.born, np.full(k, int(self.steps), dtype=np.int32)])
            self.window = []
            self.last_growth_step = self.steps
            rec = dict(step=self.steps, units=len(self.x), effective_rank=float(rank), added=k, kind=kind)
            self.growth.append(rec)
            self.growth = self.growth[-240:]
            self.growth_events_total = int(getattr(self, "growth_events_total", 0) or 0) + 1
            self.unit_history.append(
                dict(
                    step=self.steps,
                    units=len(self.x),
                    added=k,
                    kind=kind,
                    spikes=int(self.last_spikes),
                    spike_ids=self.spike_frame(320),
                    t=time.time(),
                )
            )
            self.unit_history = self.unit_history[-800:]
            self.event(kind, units=rec["units"], effective_rank=rec["effective_rank"], added=k)
            return rec
        except MemoryError:
            self.language.status_msg = f"grow MemoryError at n={len(self.x)}"
            return None

    def maybe_grow(self, force: bool = False) -> dict[str, Any] | None:
        # Never realloc W/A while the founder (or teacher) is waiting on /message.
        if int(getattr(self, "_msg_wait", 0) or 0) > 0:
            return None
        n = len(self.x)
        # At / near ceiling: do developmental turnover (replace weak), not +1/-1 farce.
        if n >= MAX_UNITS:
            return self.maybe_turnover(force=force) if force else None
        if n >= MAX_UNITS - 8:
            # Leave headroom; tiny fills create newborn→instant-prune churn.
            return self.maybe_turnover(force=True) if force else None
        # Freeze size in stable mode — grow realloc of W/A is a jetsam peak.
        # GENESIS_ALLOW_GROW=1 permits bounded growth while STABLE still blocks prune.
        if os.environ.get("GENESIS_STABLE", "0") == "1":
            if os.environ.get("GENESIS_ALLOW_GROW", "0") != "1":
                return None
        if not force and (self.steps - self.last_growth_step < 2 or len(self.window) < 2):
            return None
        if len(self.window) < 2:
            return None
        H = np.asarray(self.window, dtype=DTYPE)
        H = H - H.mean(0)
        if not force and float(np.mean(H * H)) < 1e-6:
            return None
        burst = int(os.environ.get("GENESIS_GROW_BURST", "256"))
        if n >= 8192:
            burst = min(burst, 128)
        elif n >= 4096:
            burst = min(burst, 192)
        elif n >= 2048:
            burst = min(burst, 256)
        k = min(burst, MAX_UNITS - n)
        if k < 4:
            return None  # refuse joke-sized growth
        return self._grow_units(k, kind="growth")

    def spike_frame(self, limit: int = 320) -> list[int]:
        """Compact which-units-fired snapshot for timeline scrubbing (not just a count).

        Subsample with a fixed unit-id modulus (from network size), so the same
        cell keeps the same scrub membership whenever it fires. Frames diverge
        only when different cells spiked — not when spike-*count* changes the stride.
        """
        n = len(self.x)
        spikes = [int(i) for i in (self.prev_spikes or []) if 0 <= int(i) < n]
        if not spikes:
            return []
        lim = max(8, min(int(limit), 420))
        if len(spikes) <= lim:
            return sorted(spikes)
        mod = max(1, max(n, 1) // lim)  # e.g. 6144/320 → every 19th id slot
        spread = [i for i in spikes if (i % mod) == 0]
        hot = sorted(
            spikes,
            key=lambda i: float(self.fire_hz[i]) if i < len(self.fire_hz) else 0.0,
            reverse=True,
        )[:48]
        out = sorted(set(spread) | set(hot))
        if len(out) > lim:
            # Prefer modulus-stable spread; trim hottest extras last.
            spread_set = set(spread)
            stable = [i for i in out if i in spread_set][:lim]
            if len(stable) < lim:
                for i in hot:
                    if i not in stable:
                        stable.append(i)
                    if len(stable) >= lim:
                        break
            out = sorted(stable)[:lim]
        return out

    def unit_scores(self) -> np.ndarray:
        n = len(self.x)
        inf = self.influence()
        strength = np.linalg.norm(self.A, axis=1) + np.linalg.norm(self.A, axis=0)
        score = 0.45 * (self.fire_hz / (self.fire_hz.max() + 1e-9))
        score += 0.35 * (inf / (inf.max() + 1e-9))
        score += 0.20 * (strength / (strength.max() + 1e-9))
        return score

    def graph_snapshot(self, max_edges: int = 2500, selected: int | None = None) -> dict[str, Any]:
        """Exact current units + strongest synapses (full n² is too big to ship raw)."""
        n = len(self.x)
        # Large nets: skip O(n²) influence — it freezes develop + makes Firing now look stuck.
        fast = n >= 2048 or os.environ.get("GENESIS_FAST_GRAPH", "1") == "1"
        if fast:
            fire_n = self.fire_hz / (float(self.fire_hz.max()) + 1e-9)
            # Plastic proxy without full n²: sample row norms of A (diag is ~0 under STDP).
            if n:
                step = max(1, n // 256)
                sample = np.arange(0, n, step, dtype=np.int64)[:256]
                row_n = np.linalg.norm(self.A[sample], axis=1)
                strength = np.zeros(n, dtype=DTYPE)
                strength[sample] = row_n
                # Spread sample strength to neighbors so every unit gets a hint.
                for i, v in zip(sample, row_n):
                    lo, hi = max(0, int(i) - step), min(n, int(i) + step + 1)
                    strength[lo:hi] = np.maximum(strength[lo:hi], float(v))
                strength = strength / (float(strength.max()) + 1e-9)
            else:
                strength = fire_n
            inf = 0.80 * fire_n + 0.20 * strength
            scores = inf
        else:
            inf = self.influence()
            strength = np.linalg.norm(self.A, axis=1) + np.linalg.norm(self.A, axis=0)
            scores = 0.45 * (self.fire_hz / (self.fire_hz.max() + 1e-9))
            scores = scores + 0.35 * (inf / (inf.max() + 1e-9))
            scores = scores + 0.20 * (strength / (strength.max() + 1e-9))
        # Layout: fibonacci sphere (true 3D) — radius nudged by influence/score.
        # Old ring layout made "Firing now" look like a flat yellow hoop.
        golden = math.pi * (3.0 - math.sqrt(5.0))
        # Mark bottom quartile as weak so Connections reflects live cull candidates.
        q_weak = float(np.quantile(scores, 0.25)) if n else 0.12
        prune_mark = scores <= q_weak
        spike_set = set(self.prev_spikes)
        # Soft operational sectors (not anatomical brain regions).
        region_names = (
            "ingest",
            "sense",
            "relate",
            "memory",
            "language",
            "plan",
            "act",
            "regulate",
        )
        nodes = []
        for i in range(n):
            y = 1.0 - (i / max(n - 1, 1)) * 2.0
            r_xz = math.sqrt(max(0.0, 1.0 - y * y))
            theta = golden * i
            rad = 0.72 + 0.28 * float(inf[i] / (inf.max() + 1e-9))
            region_id = int((i / max(n, 1)) * 8) % 8
            nodes.append(
                dict(
                    id=i,
                    x=float(rad * r_xz * math.cos(theta)),
                    y=float(rad * y),
                    z=float(rad * r_xz * math.sin(theta)),
                    fire=float(self.fire_hz[i]),
                    thresh=float(self.thresh[i]),
                    activity=float(self.x[i]),
                    influence=float(inf[i]),
                    score=float(scores[i]),
                    weak=bool(prune_mark[i]),
                    prune_risk=bool(prune_mark[i]),  # legacy key
                    spiking=i in spike_set,
                    region=region_names[region_id],
                    region_id=region_id,
                )
            )

        def edge_w(i: int, j: int) -> float:
            return float(2.5 * self.W[i, j] + self.A[i, j])

        if selected is not None and 0 <= selected < n:
            edges = []
            for j in range(n):
                if j == selected:
                    continue
                w = edge_w(j, selected)
                if abs(w) >= SYNAPSE_EPS:
                    edges.append(dict(s=int(selected), t=int(j), w=w))
                w2 = edge_w(selected, j)
                if abs(w2) >= SYNAPSE_EPS:
                    edges.append(dict(s=int(selected), t=int(j), w=w2))
        else:
            # Sample top-|w| without materializing abs(E) for huge n: use row-wise peaks.
            want = min(max_edges, max(n * 4, 1))
            edges = []
            if n >= 2:
                # Take a few strongest incoming synapses per sampled unit.
                # Full n-row argpartition at 6k units freezes develop for minutes.
                # Sample denser so Connections view has real wire coverage (cap still want).
                per = max(1, min(4, want // max(n // 4, 1) + 1))
                if fast and n > 512:
                    row_cap = min(1024, max(512, want))
                    stride = max(1, n // row_cap)
                    row_ids = list(range(0, n, stride))[:row_cap]
                else:
                    row_ids = list(range(n))
                for i in row_ids:
                    row = 2.5 * self.W[i] + self.A[i]
                    row = row.copy()
                    row[i] = 0.0
                    if per >= n - 1:
                        idx = np.argsort(-np.abs(row))[: n - 1]
                    else:
                        idx = np.argpartition(-np.abs(row), per)[:per]
                    for j in idx:
                        w = float(row[j])
                        if abs(w) < SYNAPSE_EPS:
                            continue
                        edges.append(dict(s=int(j), t=i, w=w))
                edges.sort(key=lambda e: abs(e["w"]), reverse=True)
                edges = edges[:max_edges]
        # Growth speed from history
        growth_per_k_steps = None
        if len(self.unit_history) >= 2:
            a, b = self.unit_history[0], self.unit_history[-1]
            ds = max(b["step"] - a["step"], 1)
            growth_per_k_steps = 1000.0 * (b["units"] - a["units"]) / ds
        return dict(
            step=self.steps,
            units=n,
            max_units=MAX_UNITS,
            nodes=nodes,
            edges=edges,
            edge_mode="selected" if selected is not None else f"top_{len(edges)}_by_abs_weight",
            synapse_eps=SYNAPSE_EPS,
            prune_count=int(prune_mark.sum()),
            spiking_now=list(self.prev_spikes),
            growth_events=int(getattr(self, "growth_events_total", 0) or len(self.growth)),
            prune_events=int(getattr(self, "prune_events_total", 0) or len(self.prune_events)),
            growth_events_recent=len(self.growth),
            prune_events_recent=len(self.prune_events),
            unit_history=self.unit_history[-800:],
            development=list(self.development_log),
            growth_per_1000_steps=growth_per_k_steps,
            prune_graveyard=list(self.prune_graveyard[-240:]),
            regions=self.region_report(),
            tempo=self.tempo_snapshot(),
            note=(
                "Cells=units, connections=real W+A synapses, regions=operational sectors "
                "(not anatomical brain lobes). Pruned=units actually removed."
            ),
        )

    def tempo_snapshot(self) -> dict[str, Any]:
        """How fast development is running right now, plus why we can't just crank it."""
        now = time.time()
        dt = max(now - float(self._tempo_wall or now), 1e-6)
        steps = int(self.steps) - int(self._tempo_step or 0)
        spikes = int(self.spike_total) - int(self._tempo_spikes or 0)
        tokens = int(self.language.tokens_seen) - int(self._tempo_tokens or 0)
        growth = int(len(self.growth)) - int(self._tempo_growth or 0)
        prune = int(len(self.prune_events)) - int(self._tempo_prune or 0)
        # Refresh mark every ~1.5s so rates stay live without jittering every call.
        if dt >= 1.5 or not self._last_tempo:
            self._last_tempo = dict(
                wall_dt_s=round(dt, 3),
                steps_per_sec=round(steps / dt, 2),
                spikes_per_sec=round(spikes / dt, 1),
                spikes_per_step=int(self.last_spikes),
                tokens_per_sec=round(tokens / dt, 2),
                growth_events_per_sec=round(growth / dt, 3),
                prune_events_per_sec=round(prune / dt, 3),
                units=int(len(self.x)),
                max_units=int(MAX_UNITS),
                mean_fire_hz=float(self.fire_hz.mean()) if len(self.fire_hz) else 0.0,
                burst=int(os.environ.get("GENESIS_STEPS_BURST", "32")),
                why_not_faster=[
                    f"Unit ceiling {MAX_UNITS} (RAM guard — W/A are n×n float32; raising cap needs free RAM).",
                    f"STEPS_BURST={os.environ.get('GENESIS_STEPS_BURST', '32')} · BLAS threads={os.environ.get('OPENBLAS_NUM_THREADS', '1')}.",
                    "Firehose + develop share one lock; founder messages now jump the queue.",
                    "Turnover replaces weak units inside the ceiling (grow·prune cards count those events).",
                ],
            )
            self._tempo_wall = now
            self._tempo_step = int(self.steps)
            self._tempo_spikes = int(self.spike_total)
            self._tempo_tokens = int(self.language.tokens_seen)
            self._tempo_growth = int(len(self.growth))
            self._tempo_prune = int(len(self.prune_events))
        return dict(self._last_tempo)

    def activity_lit(self, limit: int = 64) -> list[int]:
        """Units that just fired — what should light up after a message/step."""
        spikes = list(self.prev_spikes or [])
        if not spikes:
            return []
        # Prefer highest-fire among current spikes.
        ranked = sorted(spikes, key=lambda i: float(self.fire_hz[i]) if i < len(self.fire_hz) else 0.0, reverse=True)
        lit = ranked[: max(1, min(limit, len(ranked)))]
        self._last_lit = lit
        return lit

    def refresh_graph_cache(self, max_edges: int = 1200) -> dict[str, Any]:
        """Refresh default (unselected) graph snapshot for /graph when the lock is busy."""
        # Cap edges hard — argpartition over full n² allocates multi‑hundred‑MB temps.
        snap = self.graph_snapshot(max_edges=min(max_edges, 1200), selected=None)
        self._graph_cache = snap
        self._graph_cache_step = self.steps
        return snap

    def refresh_graph_spike_flags(self) -> None:
        """Cheap live update: patch spiking/fire on cached nodes without O(n²) rebuild."""
        cache = self._graph_cache
        if not cache or not cache.get("nodes"):
            return
        spike_set = set(self.prev_spikes or [])
        n = len(self.x)
        for nd in cache["nodes"]:
            i = int(nd.get("id", -1))
            if i < 0 or i >= n:
                continue
            nd["spiking"] = i in spike_set
            nd["fire"] = float(self.fire_hz[i])
            nd["activity"] = float(self.x[i])
        cache["spiking_now"] = list(self.prev_spikes or [])
        cache["step"] = int(self.steps)
        cache["tempo"] = self.tempo_snapshot()
        cache["prune_graveyard"] = list(self.prune_graveyard[-240:])
        # Keep scrub timeline fresh even when full graph rebuild is deferred.
        cache["unit_history"] = list(self.unit_history[-800:])
        cache["development"] = list(self.development_log)
        cache["units"] = int(n)
        cache["growth_events"] = int(getattr(self, "growth_events_total", 0) or len(self.growth))
        cache["prune_events"] = int(getattr(self, "prune_events_total", 0) or len(self.prune_events))

    def _cull_units(self, drop_ids: list[int], score: np.ndarray, kind: str = "prune") -> dict[str, Any] | None:
        """Remove listed unit ids and remap tensors. Caller chooses who dies."""
        if not drop_ids:
            return None
        n = len(self.x)
        drop_set = set(int(i) for i in drop_ids)
        golden = math.pi * (3.0 - math.sqrt(5.0))
        for i in list(drop_set)[:64]:
            sector = int((i / max(n, 1)) * 8) % 8
            # Record last sphere slot so Connections can draw removed ghosts in place.
            y = 1.0 - (i / max(n - 1, 1)) * 2.0
            r_xz = math.sqrt(max(0.0, 1.0 - y * y))
            theta = golden * i
            rad = 0.9
            self.prune_graveyard.append(
                dict(
                    step=self.steps,
                    id=i,
                    score=float(score[i]) if i < len(score) else 0.0,
                    fire=float(self.fire_hz[i]) if i < len(self.fire_hz) else 0.0,
                    region=f"sector-{sector}",
                    region_id=sector,
                    x=float(rad * r_xz * math.cos(theta)),
                    y=float(rad * y),
                    z=float(rad * r_xz * math.sin(theta)),
                    t=time.time(),
                )
            )
        self.prune_graveyard = self.prune_graveyard[-240:]
        keep = np.array([i for i in range(n) if i not in drop_set], dtype=int)
        if keep.size < MIN_UNITS:
            return None
        for name in (
            "x",
            "f",
            "h",
            "q",
            "m",
            "slow",
            "rate",
            "recent",
            "v",
            "refract",
            "trace",
            "thresh",
            "fire_hz",
            "born",
        ):
            setattr(self, name, getattr(self, name)[keep])
        self.W = self.W[np.ix_(keep, keep)]
        self.A = self.A[np.ix_(keep, keep)]
        remap = {int(old): int(new) for new, old in enumerate(keep)}
        self.prev_spikes = [remap[i] for i in self.prev_spikes if i in remap]
        self.leaders = {remap[i] for i in self.leaders if i in remap}
        self.window = []
        self.last_prune_step = self.steps
        removed = int(n - keep.size)
        mean_rm = float(np.mean([score[i] for i in drop_set if i < len(score)])) if drop_set else 0.0
        rec = dict(
            step=self.steps,
            removed=removed,
            units=len(self.x),
            mean_score_removed=mean_rm,
            removed_ids=[int(i) for i in list(drop_set)[:32]],
            kind=kind,
        )
        self.prune_events.append(rec)
        self.prune_events = self.prune_events[-120:]
        self.prune_events_total = int(getattr(self, "prune_events_total", 0) or 0) + 1
        self.unit_history.append(
            dict(
                step=self.steps,
                units=len(self.x),
                removed=removed,
                kind=kind,
                spikes=int(self.last_spikes),
                spike_ids=self.spike_frame(320),
                t=time.time(),
            )
        )
        self.unit_history = self.unit_history[-800:]
        self.event(kind, removed=removed, units=rec["units"])
        return rec


    def _replace_units_in_place(self, ids: list[int], score: np.ndarray) -> dict[str, Any] | None:
        """Ceiling turnover without W/A realloc — reset weak slots and rewire rows/cols.

        Dense ix_ cull+grow needs ~hundreds of MB free and silently fails under pressure.
        In-place replace keeps n fixed and lets composition change every step.
        """
        ids = [int(i) for i in ids if 0 <= int(i) < len(self.x)]
        if len(ids) < 1:
            return None
        n = len(self.x)
        golden = math.pi * (3.0 - math.sqrt(5.0))
        for i in ids[:64]:
            sector = int((i / max(n, 1)) * 8) % 8
            y = 1.0 - (i / max(n - 1, 1)) * 2.0
            r_xz = math.sqrt(max(0.0, 1.0 - y * y))
            theta = golden * i
            rad = 0.9
            self.prune_graveyard.append(
                dict(
                    step=self.steps,
                    id=i,
                    score=float(score[i]) if i < len(score) else 0.0,
                    fire=float(self.fire_hz[i]) if i < len(self.fire_hz) else 0.0,
                    region=f"sector-{sector}",
                    region_id=sector,
                    x=float(rad * r_xz * math.cos(theta)),
                    y=float(rad * y),
                    z=float(rad * r_xz * math.sin(theta)),
                    t=time.time(),
                )
            )
        self.prune_graveyard = self.prune_graveyard[-240:]
        # Activity prototype for new wiring
        act = np.tanh(np.asarray(self.x, dtype=DTYPE))
        act = act / (float(np.linalg.norm(act)) + 1e-9)
        for i in ids:
            noise = self.rng.normal(0, 0.08, size=n).astype(DTYPE)
            row = (0.45 * act + 0.25 * noise).astype(DTYPE)
            row[i] = 0.0
            self.W[i, :] = row
            self.W[:, i] = (0.18 * row).astype(DTYPE)
            self.W[i, i] = 0.2
            self.A[i, :] = 0.0
            self.A[:, i] = 0.0
            self.x[i] = float(np.tanh(row @ self.x))
            self.f[i] = 0.2
            self.h[i] = 0.0
            self.q[i] = 0.2
            self.m[i] = 0.5
            self.slow[i] = 0.0
            self.rate[i] = 0.001
            self.recent[i] = 0.0
            self.v[i] = 0.0
            self.refract[i] = 0
            self.trace[i] = 0.0
            self.thresh[i] = SPIKE_THRESH
            self.fire_hz[i] = 0.0
            self.born[i] = int(self.steps)
        removed = len(ids)
        mean_rm = float(np.mean([score[i] for i in ids if i < len(score)])) if ids else 0.0
        rec = dict(
            step=self.steps,
            removed=removed,
            units=n,
            mean_score_removed=mean_rm,
            removed_ids=[int(i) for i in ids[:32]],
            kind="turnover_prune",
        )
        self.prune_events.append(rec)
        self.prune_events = self.prune_events[-120:]
        self.prune_events_total = int(getattr(self, "prune_events_total", 0) or 0) + 1
        self.last_prune_step = self.steps
        grow_rec = dict(
            step=self.steps,
            units=n,
            effective_rank=1.0,
            added=removed,
            kind="turnover_grow",
        )
        self.growth.append(grow_rec)
        self.growth = self.growth[-240:]
        self.growth_events_total = int(getattr(self, "growth_events_total", 0) or 0) + 1
        self.unit_history.append(
            dict(
                step=self.steps,
                units=n,
                removed=removed,
                added=removed,
                kind="turnover_inplace",
                spikes=int(self.last_spikes),
                spike_ids=self.spike_frame(320),
                t=time.time(),
            )
        )
        self.unit_history = self.unit_history[-800:]
        self.event("turnover_prune", removed=removed, units=n)
        self.event("turnover_grow", added=removed, units=n)
        return dict(removed=removed, added=removed, units=n)

    def maybe_turnover(self, force: bool = False) -> dict[str, Any] | None:
        """Developmental turnover near the ceiling — replace weak mature units, not +1/-1.

        1. Protect immature newborns (maturation grace).
        2. Reset a real batch of the weakest *mature* unit slots in place (no W realloc).
        3. Net size stays at the ceiling; composition tracks experience every eligible step.
        """
        if os.environ.get("GENESIS_STABLE", "0") == "1":
            return None
        # In-place turnover is cheap — do not block on msg_wait (realloc path still checks).
        n = len(self.x)
        if n < max(MIN_UNITS + 32, int(MAX_UNITS * 0.85)):
            return None  # still in net-growth phase
        gap = max(1, int(os.environ.get("GENESIS_TURN_EVERY", "1")))
        since = self.steps - int(getattr(self, "last_turnover_step", -10_000))
        if since < gap:
            return None
        score = self._utility_scores()
        mature = self._mature_mask()
        eligible = np.flatnonzero(mature)
        if eligible.size < 16:
            self.language.status_msg = f"turnover wait mature={int(eligible.size)}"
            return None
        turn = int(os.environ.get("GENESIS_TURN_BURST", os.environ.get("GENESIS_GROW_BURST", "64")))
        turn = max(8, min(turn, n // 12, max(8, eligible.size // 2), 128))
        order = eligible[np.argsort(score[eligible])]
        # Take the weakest mature batch even if quantile filter is thin.
        q = float(np.quantile(score[eligible], 0.25))
        weak = [int(i) for i in order if score[i] <= q][:turn]
        if len(weak) < 8:
            weak = [int(i) for i in order[:turn]]
        if len(weak) < 8:
            self.language.status_msg = f"turnover wait weak={len(weak)}"
            return None
        # Prefer in-place replace (works under low free RAM). Fall back to cull+grow once.
        try:
            replaced = self._replace_units_in_place(weak, score)
        except MemoryError:
            replaced = None
            self.language.status_msg = f"turnover MemoryError in-place at n={n}"
        if replaced is None:
            try:
                cull = self._cull_units(weak, score, kind="turnover_prune")
                if cull is None:
                    return None
                grown = self._grow_units(len(weak), kind="turnover_grow")
                replaced = dict(
                    removed=cull.get("removed", 0),
                    added=(grown or {}).get("added", 0),
                    units=len(self.x),
                )
            except MemoryError:
                self.language.status_msg = f"turnover MemoryError realloc at n={n}"
                return None
        self.last_turnover_step = self.steps
        rec = dict(
            step=self.steps,
            removed=replaced.get("removed", 0),
            added=replaced.get("added", 0),
            units=replaced.get("units", len(self.x)),
            kind="turnover",
        )
        self.event(
            "turnover",
            removed=rec["removed"],
            added=rec["added"],
            units=rec["units"],
        )
        self.language.status_msg = (
            f"turnover -{rec['removed']}/+{rec['added']} → {rec['units']} units (replace weak)"
        )
        return rec


    def maybe_prune(self, force: bool = False) -> dict[str, Any] | None:
        """Remove low-utility *mature* units — never murder newborns for being quiet yet."""
        if os.environ.get("GENESIS_STABLE", "0") == "1":
            return None
        n = len(self.x)
        if n <= MIN_UNITS:
            return None
        # Near ceiling: paired turnover, not solo 1-unit prune.
        if n >= MAX_UNITS - 8:
            return self.maybe_turnover(force=force)
        if not force and self.steps - self.last_prune_step < 12:
            return None
        score = self._utility_scores()
        mature = self._mature_mask()
        eligible = np.flatnonzero(mature)
        if eligible.size < 8:
            return None
        prune_div = max(8, int(os.environ.get("GENESIS_PRUNE_DIV", "32")))
        drop_n = max(16, n // prune_div)
        drop_n = min(drop_n, max(16, n // 16), eligible.size // 2)
        order = eligible[np.argsort(score[eligible])]
        q = float(np.quantile(score[eligible], 0.25))
        drop = [int(i) for i in order if score[i] <= q][:drop_n]
        if len(drop) < 8:
            return None
        return self._cull_units(drop, score, kind="prune")

    def sensory_drive(self, port: int, v: np.ndarray, y: float) -> np.ndarray:
        u = np.zeros(len(self.x))
        vals = np.tanh(np.log(np.r_[v, y]))
        u[(np.arange(len(vals)) + port * 7) % len(u)] = 0.16 * vals
        return u

    def encounter(
        self,
        port: int | None = None,
        forced: tuple[np.ndarray, float] | None = None,
        adapt: bool = True,
    ) -> None:
        if port is None:
            port = int(self.rng.integers(0, len(WORLD)))
        keys, out, fam = WORLD[port]
        if forced is None:
            v = sample_inputs(self.rng, len(keys))
            y = float(LAWS[port](v))
        else:
            v, y = forced
        gate = self.attention_gate(port)
        summary = self.core_summary()
        self.rels[port].observe(v, y, gate=gate, core_summary=summary)
        self.bank.absorb(fam, self.rels[port].mix, self.rels[port].progress)
        self.counts[port] += 1
        self.curiosity.last_port = port
        u = self.sensory_drive(port, v, y)
        self.core_step(u, adapt=adapt)
        self.event(
            "encounter",
            port=out,
            family=fam,
            gate=gate,
            inputs=dict(zip(keys, map(float, v))),
            observed=y,
            representation_weights=self.rels[port].mix.tolist(),
            mode=self.curiosity.last_mode,
        )

    def founder_drive(self, text: str) -> np.ndarray:
        """Map founder text into membrane drive — can evoke spikes, not dense chat."""
        n = len(self.x)
        u = np.zeros(n, dtype=DTYPE)
        raw = text.lower().encode("utf-8", errors="ignore")[:400]
        if not raw:
            return u
        for i, b in enumerate(raw):
            u[(i * 11 + b) % n] += (b / 255.0 - 0.5) * 0.35
        # Cheap hot-unit boost — never call influence() here (allocates full E=2.5W+A).
        hz = getattr(self, "fire_hz", None)
        if hz is not None and len(hz) == n:
            top = np.argpartition(hz, -8)[-8:]
            u[top] += 0.2 * np.tanh(hz[top])
        return np.clip(u, -1.2, 1.2)

    def receive_founder(self, text: str) -> dict[str, Any]:
        """Your message becomes a real sensory event that changes Genesis."""
        # Sampled plastic proxy — full norm(A) is fine (~3ms); avoid influence() entirely.
        sample = np.linspace(0, max(len(self.x) - 1, 0), num=min(64, len(self.x)), dtype=int)
        before = float(np.linalg.norm(self.A[sample]))
        x_before = self.x.copy()
        u = self.founder_drive(text)
        self.core_step(u, adapt=True)
        # One settling step (was 3) — each dense core_step is expensive at n=6144.
        self.core_step(adapt=True)
        # Also fold founder words into English memory (light).
        prev = None
        for w in tokenize(text)[:48]:
            self.language.observe_transition(prev, w)
            prev = w
        after = float(np.linalg.norm(self.A[sample]))
        self.founder_messages += 1
        self.last_founder_text = text[:400]
        imprint = dict(
            step=self.steps,
            preview=text[:120],
            plastic_delta=after - before,
            activity_delta=float(np.linalg.norm(self.x - x_before)),
        )
        self.founder_imprints.append(imprint)
        self.founder_imprints = self.founder_imprints[-80:]
        self.event("founder", preview=imprint["preview"], plastic_delta=imprint["plastic_delta"])
        # Do NOT save under the /message lock — compressed W+A rewrite is ~7s and
        # freezes Send. Develop loop flushes when _save_needed is set.
        self._save_needed = True
        return imprint

    def absorb_text(self, text: str, source: str = "founder") -> dict[str, Any]:
        """Stream English tokens into membrane + bigram memory (bounded)."""
        from .language import MAX_TOKENS_PER_EXPEDITION

        # Cap teaching dumps so one TEACHING post cannot pin the lock for a minute.
        # At n=6144 dense core_step is costly — keep teacher absorbs short.
        soft_cap = 64 if source == "teacher" or text.startswith("TEACHING") else MAX_TOKENS_PER_EXPEDITION
        # Dialogue contingency: stronger / denser absorb so Q→A English reshapes the core.
        if "DIALOGUE" in text.upper() or source == "dialogue":
            soft_cap = min(120, max(soft_cap, 96))
            source = "dialogue"
        toks = tokenize(text)[: min(MAX_TOKENS_PER_EXPEDITION, soft_cap)]
        prev = None
        n = len(self.x)
        drive_every = 1 if n < 1024 else (2 if n < 3072 else (4 if source == "dialogue" else 8))
        pending = np.zeros(n, dtype=DTYPE)
        for i, w in enumerate(toks):
            if int(getattr(self, "_msg_wait", 0) or 0) > 0 and i > 0:
                break  # founder Send waiting — free the lock
            self.language.observe_transition(prev, w)
            pending += self.language.drive_for_word(w, n).astype(DTYPE)
            prev = w
            if (i + 1) % drive_every == 0 or i + 1 == len(toks):
                self.core_step(np.clip(pending, -1.5, 1.5), adapt=True)
                pending = np.zeros(len(self.x), dtype=DTYPE)
                n = len(self.x)
            # Never grow/prune inside absorb_text — W realloc under /message freezes Send.
        self.language.last_source = source
        self.language.last_preview = toks[:12]
        return dict(tokens=len(toks), vocab=len(self.language.vocab), units=len(self.x))

    def utter_from_core(self, seed: str, n_words: int = 10) -> dict[str, Any]:
        """Generate English from current core activity + learned transitions (no LLM).

        1) Drive seed words into the membrane and take a settle step (plasticity on).
        2) Read out a word chain biased by (bigram prediction × unit heat of each word).
        The utterance is conditioned on what actually lit after the question hit the core.
        """
        toks = tokenize(seed or "")[:16]
        if not toks:
            return dict(text="", method="empty", spikes=int(self.last_spikes))
        n = len(self.x)
        drive = np.zeros(n, dtype=DTYPE)
        for w in toks:
            drive += self.language.drive_for_word(w, n).astype(DTYPE)
        self.core_step(np.clip(drive / max(len(toks), 1), -1.5, 1.5), adapt=True)
        # One cheap settle so recurrent activity spreads (no second adapt — keep /message light).
        self.core_step(adapt=False)

        activity = np.abs(self.x.astype(np.float64))
        spike_set = set(int(i) for i in (self.prev_spikes or []))
        stop = {
            "the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "is", "are",
            "was", "were", "be", "what", "how", "why", "who", "when", "where", "which",
            "does", "did", "do", "mean", "about", "like", "tell", "explain", "please",
        }

        def word_heat(w: str) -> float:
            ids = self.language.word_units(w, n, span=5)
            if not ids:
                return 0.0
            heat = float(sum(activity[i] for i in ids)) / len(ids)
            if any(i in spike_set for i in ids):
                heat *= 1.5
            return heat

        # Start from the richest content seed (or last token).
        content = [w for w in toks if w not in stop]
        cur = max(content, key=word_heat) if content else toks[-1]
        chain: list[str] = [cur]
        used = {cur}
        for _ in range(max(3, int(n_words))):
            opts = self.language.predict_next(cur, k=14) or []
            if not opts:
                break
            scored: list[tuple[float, str]] = []
            for w, p in opts:
                if w in used and w not in {"the", "a", "of", "to", "and", "is", "in"}:
                    continue
                # Core activity gates the statistical continuation.
                score = float(p) * (0.25 + word_heat(w))
                # Slight preference for staying on seed content words early.
                if w in content:
                    score *= 1.25
                scored.append((score, w))
            if not scored:
                break
            scored.sort(key=lambda x: x[0], reverse=True)
            nxt = scored[0][1]
            chain.append(nxt)
            used.add(nxt)
            cur = nxt

        text = " ".join(chain).strip()
        return dict(
            text=text,
            method="core_activity_bigram",
            spikes=int(self.last_spikes),
            seed=" ".join(toks[:6]),
            lit=int(len(spike_set)),
        )

    def start_expedition(self, corpus: str | None = None, reason: str = "autonomous") -> dict[str, Any]:
        """Self-start a curated world expedition. Founder does not need to ask."""
        if self.language.busy:
            return dict(ok=False, error="expedition already running")
        if corpus is None:
            corpus, domain = self.language.next_corpus()
        else:
            from .language import CURATED_SOURCES

            domain = next((d for n, _, d, _ in CURATED_SOURCES if n == corpus), "world")
        self.language.busy = True
        self.language.status_msg = f"fetching {corpus} ({domain})"
        self.language.last_auto_step = self.steps

        def run() -> None:
            try:
                path = ensure_corpus(corpus)
                self.language.status_msg = f"reading {path.name}"
                text = path.read_text(encoding="utf-8", errors="ignore")
                from .language import MAX_TOKENS_PER_EXPEDITION

                toks = tokenize(text)[:MAX_TOKENS_PER_EXPEDITION]
                chunk = 64
                prev = None
                for i in range(0, len(toks), chunk):
                    if int(getattr(self, "_msg_wait", 0) or 0) > 0:
                        import time as _t

                        _t.sleep(0.2)
                        continue
                    piece = toks[i : i + chunk]
                    with self.lock:
                        prev = self.absorb_token_chunk(piece, domain=domain, prev=prev)
                        try:
                            self.maybe_speak()
                        except Exception:
                            pass
                        if i % 256 == 0:
                            self.maybe_prune(force=False)
                        self.language.status_msg = (
                            f"auto {domain}:{corpus} {min(i + chunk, len(toks))}/{len(toks)}"
                        )
                        self.refresh_status_cache()
                with self.lock:
                    self.language.expeditions += 1
                    self.language.visited[corpus] = self.language.visited.get(corpus, 0) + len(toks)
                    self.language.last_source = f"{reason}:{domain}:{corpus}"
                    self.language.last_preview = toks[:12]
                    self.language.status_msg = "seeking next"
                    self.language.busy = False
                    self.event(
                        "expedition",
                        corpus=corpus,
                        domain=domain,
                        reason=reason,
                        tokens=len(toks),
                        vocab=len(self.language.vocab),
                        units=len(self.x),
                    )
                    self.learnings.append(
                        dict(
                            step=self.steps,
                            kind="expedition",
                            plain=f"Finished {domain} material ({corpus}): +{len(toks)} pieces of text.",
                        )
                    )
                    self.learnings = self.learnings[-60:]
                    self.save()
            except Exception as e:
                with self.lock:
                    # Mark visited so we rotate past bad sources instead of stalling.
                    self.language.visited[corpus] = self.language.visited.get(corpus, 0) + 1
                    self.language.busy = False
                    self.language.status_msg = f"skip {corpus}: {e}"
                    self.language.last_auto_step = self.steps
                    # Don't freeze the whole being on one bad URL.
                    if self.error and str(self.error).startswith("expedition:"):
                        self.error = None

        self._lang_thread = threading.Thread(target=run, daemon=True)
        self._lang_thread.start()
        self.event("expedition_start", corpus=corpus, domain=domain, reason=reason)
        return dict(ok=True, corpus=corpus, domain=domain, reason=reason)

    def start_english_expedition(self, corpus: str = "alice") -> dict[str, Any]:
        return self.start_expedition(corpus=corpus, reason="manual")

    def maybe_autonomous_learn(self) -> dict[str, Any] | None:
        """Curiosity gate: self-research always; curated expeditions when not STABLE."""
        # Self-research works in STABLE — no grow/prune, just fetch+absorb.
        if os.environ.get("GENESIS_SELF_RESEARCH", "1") != "0":
            self.start_self_research()
            if self.steps - self.last_research_step >= 40:
                self.enqueue_curiosity_research()
        if os.environ.get("GENESIS_STABLE", "0") == "1":
            return None
        if not self.language.autonomous:
            return None
        if self.language.busy:
            return None
        # Founder wants Wikipedia firehose as primary — don't let tiny primers hog the lock.
        if getattr(self, "_firehose_on", False):
            gap = 5000
        else:
            gap = 10 if self.language.expeditions == 0 else 80
        if self.steps - self.language.last_auto_step < gap and self.language.expeditions > 0:
            return None
        if getattr(self, "_firehose_on", False) and self.language.expeditions > 0:
            return None
        return self.start_expedition(reason="autonomous")

    def start_self_research(self) -> dict[str, Any]:
        """Background worker: Genesis researches topics itself (Wikipedia/DDG/Gutenberg/local)."""
        if getattr(self, "_research_on", False):
            return dict(ok=True, already=True)
        if os.environ.get("GENESIS_SELF_RESEARCH", "1") == "0":
            return dict(ok=False, error="self research disabled")
        self._research_on = True
        import queue as _queue
        import time as _t

        def worker() -> None:
            from .self_research import research_topic

            while self._research_on and self.session_steps < MAX_SESSION:
                topic = None
                try:
                    topic = self._research_q.get(timeout=3.0)
                except _queue.Empty:
                    continue
                if not topic:
                    continue
                try:
                    with self.lock:
                        self.language.status_msg = f"researching {topic}"
                        self.refresh_status_cache()
                    arts = research_topic(str(topic), want=4)
                    for art in arts:
                        if not self._research_on:
                            break
                        title = art.get("title") or str(topic)
                        text = art.get("text") or ""
                        kind = art.get("kind") or "article"
                        local = art.get("local") or ""
                        url = art.get("url") or ""
                        toks = tokenize(text)
                        cap = int(os.environ.get("GENESIS_ARTICLE_TOKENS", "800"))
                        toks = toks[: max(200, cap)]
                        if not toks and kind not in ("image", "video"):
                            continue
                        prev = None
                        chunk = 12 if len(self.x) >= 4096 else 24
                        for i in range(0, max(len(toks), 1), chunk):
                            if not toks:
                                break
                            if not self._research_on or self.session_steps >= MAX_SESSION:
                                break
                            if int(getattr(self, "_msg_wait", 0) or 0) > 0:
                                break
                            piece = toks[i : i + chunk]
                            with self.lock:
                                if int(getattr(self, "_msg_wait", 0) or 0) > 0:
                                    break
                                prev = self.absorb_token_chunk(
                                    piece, domain=str(topic)[:40] or "world", prev=prev
                                )
                                self.language.status_msg = (
                                    f"web {topic}: {title[:40]} "
                                    f"{min(i + chunk, len(toks))}/{len(toks)}"
                                )
                                if i % (chunk * 4) == 0:
                                    self.refresh_status_cache()
                            _t.sleep(0.01)
                        if int(getattr(self, "_msg_wait", 0) or 0) > 0:
                            _t.sleep(0.05)
                            continue
                        with self.lock:
                            if int(getattr(self, "_msg_wait", 0) or 0) > 0:
                                continue
                            self.language.visited[f"web:{topic}:{title[:60]}"] = (
                                self.language.visited.get(f"web:{topic}:{title[:60]}", 0)
                                + max(len(toks), 1)
                            )
                            if kind == "image":
                                plain = f"Saw image online for {topic}: {local or url}"
                                self.record_experience(
                                    f"image:{str(topic)[:30]}",
                                    f"{plain}. Pattern stored in encounters.",
                                    kind="image",
                                )
                            elif kind == "video":
                                # Prefer real frame→sense drive when a local clip is available.
                                frames_driven = False
                                clip_path = art.get("clip_path") or art.get("path") or ""
                                if clip_path and os.path.isfile(str(clip_path)):
                                    try:
                                        from .world_sight import extract_frames_rgb, see_frames, re_topic_label

                                        frames = extract_frames_rgb(
                                            __import__("pathlib").Path(str(clip_path)),
                                            n_frames=int(os.environ.get("GENESIS_SIGHT_FRAMES", "8")),
                                        )
                                        if frames:
                                            see_frames(
                                                self,
                                                frames,
                                                label=re_topic_label(str(topic)),
                                                detail=f"{title} {url}".strip(),
                                                caption=text or title,
                                            )
                                            frames_driven = True
                                            self.last_sight_step = self.steps
                                    except Exception:
                                        frames_driven = False
                                if not frames_driven:
                                    plain = f"Found video online for {topic}: {title} {url}"
                                    self.record_experience(
                                        f"video:{str(topic)[:30]}",
                                        f"{plain}. Metadata/thumb absorbed; raw stream not decoded here.",
                                        kind="video",
                                    )
                                else:
                                    plain = f"Watched video frames for {topic}: {title} {url}"
                            else:
                                plain = f"Researched open web: {topic} → {title} ({len(toks)} tokens) {url}"
                                self.record_experience(
                                    str(topic)[:40],
                                    f"Open-web {title}: {text[:180]}",
                                    kind="research",
                                )
                            self.learnings.append(
                                dict(step=self.steps, kind="research", plain=plain[:240])
                            )
                            self.learnings = self.learnings[-80:]
                            self.event(
                                "research",
                                topic=topic,
                                title=title,
                                tokens=len(toks),
                                media=kind,
                                url=url or local,
                            )
                            self.last_research_step = self.steps
                            self.refresh_status_cache()
                except Exception as e:
                    with self.lock:
                        self.language.status_msg = f"research skip: {e}"
                    _t.sleep(2.0)

        threading.Thread(target=worker, daemon=True, name="self-research").start()
        self.event("research_start")
        return dict(ok=True)

    def start_world_sight(self) -> dict[str, Any]:
        """Background: continuously watch open-world videos into the sense sector."""
        from .world_sight import start_world_sight as _start

        return _start(self)

    def enqueue_research(self, topic: str) -> bool:
        topic = (topic or "").strip()
        if not topic:
            return False
        self.start_self_research()
        key = topic.lower()
        if key in {t.lower() for t in self._research_recent[-8:]}:
            return False
        try:
            self._research_q.put_nowait(topic)
        except Exception:
            return False
        self._research_recent.append(topic)
        self._research_recent = self._research_recent[-40:]
        return True

    def enqueue_curiosity_research(self) -> list[str]:
        """Pick under-fed topics and research them without asking the founder."""
        from .self_research import pick_curiosity_topics

        mid = [w for w, c in self.language.counts.most_common(200) if 2 <= c <= 60 and len(w) > 3]
        recent = {t.lower() for t in self._research_recent[-20:]}
        topics = pick_curiosity_topics(dict(self.language.domain_tokens), mid, recent, n=2)
        queued = []
        for t in topics:
            if self.enqueue_research(t):
                queued.append(t)
        return queued

    def tick(self, sensory: bool = True, adapt: bool = True, grow: bool = True) -> None:
        # Endogenous life + rare toy ports. World learning is autonomous (separate thread).
        if sensory and self.session_steps < MAX_SESSION and self.steps % 64 == 0:
            mode, port = self.curiosity.choose(self.rels, self.x, allow_external=True)
            self.mode_budget[mode] = self.mode_budget.get(mode, 0) + 1
            if mode == "internal" or port is None:
                self.core_step(adapt=adapt)
            else:
                self.encounter(port, adapt=adapt)
        else:
            self.core_step(adapt=adapt)
        # Ceiling turnover is in-place + cheap — run even when grow=False (chat bursts).
        near_cap = len(self.x) >= MAX_UNITS - 8
        if near_cap:
            self.maybe_turnover(force=True)
        elif grow:
            farm_on = bool(getattr(self, "_compute_farm", None) and getattr(self._compute_farm, "procs", None))
            lang_hot = self.language.tokens_seen > 0 and (
                self.language.busy or getattr(self, "_firehose_on", False) or farm_on
            )
            self.maybe_grow(force=bool(lang_hot and self.steps % 8 == 0))
        # Solo prune only while climbing; at ceiling turnover owns restructuring.
        if len(self.x) < MAX_UNITS - 8:
            if os.environ.get("GENESIS_DENSE", "1") != "0":
                if self.steps % 40 == 0:
                    self.maybe_prune(force=False)
            elif self.steps % 10 == 0:
                self.maybe_prune(force=self.steps % 20 == 0)
        if self.steps % 5 == 0:
            self.maybe_autonomous_learn()
        if self.steps % 20 == 0:
            self.maybe_speak()
        self.sample_development(every=24)

    def _trim_development_span(self) -> None:
        """Keep dense recent samples + sparse older span so All can reach toward birth.

        Plain [-800:] discarded everything before ~last 20k steps, so All lied as
        'full history' starting near 480k. Sparse middle keeps the earliest retained
        point forever while capping memory.
        """
        dense = 600
        sparse_max = 500
        log = list(self.development_log or [])
        if len(log) <= dense + sparse_max:
            self.development_log = log
            return
        recent = log[-dense:]
        older = log[:-dense]
        if len(older) <= sparse_max:
            self.development_log = older + recent
            return
        keep: list[dict[str, Any]] = [older[0]]
        # Evenly space the rest of the sparse budget across older history.
        n_pick = sparse_max - 1
        for k in range(1, n_pick + 1):
            idx = int(round(k * (len(older) - 1) / n_pick))
            idx = max(1, min(len(older) - 1, idx))
            pt = older[idx]
            if keep and int(pt.get("step") or 0) == int(keep[-1].get("step") or -1):
                continue
            keep.append(pt)
        self.development_log = keep + recent

    def sample_development(self, every: int = 24) -> None:
        """Append a live development point so the chart moves even at the unit ceiling."""
        if self.steps - int(self._last_dev_sample_step) < max(1, int(every)):
            return
        self._last_dev_sample_step = int(self.steps)
        research_hits = sum(
            1
            for x in (self.learnings or [])
            if (x or {}).get("kind") in ("research", "wikipedia")
        )
        research_hits += sum(
            1
            for k in (self.language.visited or {})
            if str(k).startswith(("research:", "web:", "wiki:"))
        )
        rec = dict(
            step=int(self.steps),
            t=time.time(),
            units=int(len(self.x)),
            tokens=int(self.language.tokens_seen),
            vocab=int(len(self.language.vocab)),
            spikes=int(self.last_spikes),
            spike_total=int(self.spike_total),
            experiences=int(getattr(self, "experiences_total", 0) or len(self.experiences or [])),
            experiences_recent=int(len(self.experiences or [])),
            research_hits=int(research_hits),
            growth_events=int(getattr(self, "growth_events_total", 0) or len(self.growth)),
            prune_events=int(getattr(self, "prune_events_total", 0) or len(self.prune_events)),
            mean_fire=float(self.fire_hz.mean()) if len(self.fire_hz) else 0.0,
            se_score=int((self.network_health() or {}).get("score") or 0),
        )
        self.development_log.append(rec)
        self._trim_development_span()
        # Keep unit_history moving too (chart + scrubber), not only on grow/prune.
        # spike_ids = which cells actually fired at this sample — required for honest scrub playback.
        self.unit_history.append(
            dict(
                step=rec["step"],
                units=rec["units"],
                tokens=rec["tokens"],
                vocab=rec["vocab"],
                spikes=rec["spikes"],
                spike_ids=self.spike_frame(320),
                experiences=rec["experiences"],
                growth_events=rec["growth_events"],
                prune_events=rec["prune_events"],
                kind="sample",
                t=rec["t"],
            )
        )
        self.unit_history = self.unit_history[-800:]

    def subjective_lab(self) -> dict[str, Any]:
        """Deprecated alias — redirects to Mechanism Lab (never a consciousness detector)."""
        return self.mechanism_lab()

    def mechanism_lab(self) -> dict[str, Any]:
        """Mechanism Lab report: candidate mechanisms + live dynamics. No experience claim."""
        from .mechanism import mechanism_lab_report

        return mechanism_lab_report(self)

    def run_mechanism_experiment(self) -> dict[str, Any]:
        """Controlled regime experiment on this individual; restores neural state after."""
        from .mechanism import mechanism_lab_report, run_controlled_experiment

        report = run_controlled_experiment(self)
        # Refresh deep cache once after restore so UI shows post-experiment PCI on awake.
        mechanism_lab_report(self, deep=True)
        return report

    def run_red_probe(self) -> dict[str, Any]:
        """Step-3: one red experience × feedforward vs reentrant. Restores state. No experience claim."""
        from .red_probe import run_red_probe_experiment

        report = run_red_probe_experiment(self)
        try:
            self.refresh_status_cache()
        except Exception:
            pass
        return report

    def step3_status(self) -> dict[str, Any]:
        from .red_probe import step3_status

        return step3_status(self)

    def success_contract(self) -> dict[str, Any]:
        """Five-gate Success Contract ledger. Never a consciousness detector."""
        from .success_contract import success_contract_report

        return success_contract_report(self)

    def run_success_contract_audit(self) -> dict[str, Any]:
        """Persist audit JSON + Markdown; does not mutate neural weights."""
        from .success_contract import write_audit_files

        paths = write_audit_files(self)
        report = self.success_contract()
        report["wrote"] = paths
        try:
            self.refresh_status_cache()
        except Exception:
            pass
        return report

    def set_regime(self, name: str) -> str:
        allowed = {"awake", "dream", "anesthesia", "fragmented", "feedforward"}
        name = (name or "awake").strip().lower()
        if name not in allowed:
            name = "awake"
        self.regime = name
        self.event("regime", regime=name)
        return name

    def network_health(self) -> dict[str, Any]:
        """Measurable recurrent-network progress: tokens, vocab, units, encounters, research."""
        exp_total = int(getattr(self, "experiences_total", 0) or len(self.experiences or []))
        research_hits = sum(
            1
            for x in (self.learnings or [])
            if (x or {}).get("kind") in ("research", "wikipedia")
        )
        research_hits += sum(
            1
            for k in (self.language.visited or {})
            if str(k).startswith(("research:", "web:", "wiki:"))
        )
        tokens = int(self.language.tokens_seen)
        vocab = int(len(self.language.vocab))
        units = int(len(self.x))
        gates = [
            dict(id="tokens", label="tokens absorbed", have=tokens, need=500_000),
            dict(id="vocab", label="vocab shapes", have=vocab, need=20_000),
            dict(id="units", label="units", have=units, need=min(MAX_UNITS, 2048)),
            dict(id="encounters", label="stored encounters", have=exp_total, need=40),
            dict(id="research", label="research hits", have=research_hits, need=80),
            dict(id="growth", label="growth events", have=len(self.growth), need=100),
            dict(id="turnover_or_prune", label="prune/turnover events", have=len(self.prune_events), need=20),
        ]
        for g in gates:
            g["have"] = int(g["have"])
            g["need"] = max(1, int(g["need"]))
            g["ratio"] = min(1.0, g["have"] / g["need"])
            g["done"] = g["have"] >= g["need"]
            g["plain"] = f"{g['have']}/{g['need']}"
        score = int(round(100.0 * (sum(g["ratio"] for g in gates) / max(len(gates), 1))))
        ready = all(g["done"] for g in gates)
        missing = [g for g in gates if not g["done"]]
        if ready:
            status = "capacity_ready"
            plain = (
                f"Network capacity gates clear — score {score}/100. "
                f"{units} units, {tokens} tokens, vocab {vocab}."
            )
        else:
            status = "growing"
            nxt = ", ".join(f"{g['label']} {g['plain']}" for g in missing[:3])
            plain = f"Growing network — score {score}/100. Still climbing: {nxt}."
        return dict(
            status=status,
            detected=False,  # never a consciousness flag
            verified=False,
            score=score,
            score_max=100,
            gates=gates,
            missing=[g["id"] for g in missing],
            plain=plain,
            rule="Recurrent sparse-spike network: grow, prune, turn over, absorb. Capacity gates are engineering milestones.",
            lab="network_health_v1",
        )

    def region_report(self) -> list[dict[str, Any]]:
        """Score operational regions (sectors) — how active / plastic / word-linked each is."""
        n = len(self.x)
        if n <= 0:
            return []
        names = (
            "ingest",
            "sense",
            "relate",
            "memory",
            "language",
            "plan",
            "act",
            "regulate",
        )
        spike_set = set(self.prev_spikes or [])
        out: list[dict[str, Any]] = []
        for rid, name in enumerate(names):
            idx = [i for i in range(n) if int((i / max(n, 1)) * 8) % 8 == rid]
            if not idx:
                continue
            fire = float(np.mean(self.fire_hz[idx]))
            act = float(np.mean(np.abs(self.x[idx])))
            spiking = sum(1 for i in idx if i in spike_set)
            # Real plastic proxy: mean |A| outgoing strength (diag(A) is ~0 under STDP).
            sample = np.asarray(idx[:: max(1, len(idx) // 24)][:24], dtype=np.int64)
            if sample.size and self.A.size:
                plas = float(np.mean(np.linalg.norm(self.A[sample], axis=1)))
            else:
                plas = 0.0
            out.append(
                dict(
                    id=rid,
                    name=name,
                    units=len(idx),
                    mean_fire=fire,
                    mean_activity=act,
                    spiking_now=spiking,
                    plastic_diag=plas,
                    plastic=plas,
                    score=float(
                        0.45 * fire
                        + 0.25 * act
                        + 0.20 * (spiking / max(len(idx), 1))
                        + 0.10 * min(1.0, plas / 8.0)
                    ),
                )
            )
        out.sort(key=lambda r: -r["score"])
        return out

    def absorb_token_chunk(self, toks: list[str], domain: str = "wikipedia", prev: str | None = None) -> str | None:
        """Absorb a short token chunk. Caller should hold lock only for this chunk.

        Language memory updates every token; membrane drive every few tokens so
        Wikipedia volume can climb without one core_step-per-word bottleneck.
        """
        n = len(self.x)
        drive_every = 1 if n < 1024 else (2 if n < 3072 else 4)
        pending = np.zeros(n, dtype=DTYPE)
        for i, w in enumerate(toks):
            # Founder /message waiting — stop this chunk so the lock can free.
            if int(getattr(self, "_msg_wait", 0) or 0) > 0 and i > 0:
                if pending.any() and self.session_steps < MAX_SESSION:
                    self.core_step(np.clip(pending, -1.5, 1.5), adapt=True)
                return prev
            self.language.observe_transition(prev, w, domain=domain)
            pending += self.language.drive_for_word(w, n).astype(DTYPE)
            prev = w
            if (i + 1) % drive_every == 0 or i + 1 == len(toks):
                if self.session_steps < MAX_SESSION:
                    self.core_step(np.clip(pending, -1.5, 1.5), adapt=True)
                pending = np.zeros(len(self.x), dtype=DTYPE)
                n = len(self.x)
            # Do not maybe_grow/turnover inside short absorb chunks — at the unit
            # ceiling that reallocates W under the lock and 503s every /message.
        return prev

    def absorb_article(self, title: str, text: str, source: str = "wikipedia") -> int:
        """Ingest a full article. Prefers short lock holds when called from firehose path."""
        toks = tokenize(text)
        if not toks:
            return 0
        cap = int(os.environ.get("GENESIS_ARTICLE_TOKENS", "8000"))
        toks = toks[: max(500, cap)]
        prev = None
        n = len(self.x)
        for i, w in enumerate(toks):
            if int(getattr(self, "_msg_wait", 0) or 0) > 0 and i > 0:
                break
            u = self.language.drive_for_word(w, n).astype(DTYPE)
            if self.session_steps < MAX_SESSION:
                self.core_step(u, adapt=True)
            self.language.observe_transition(prev, w, domain="wikipedia")
            prev = w
            if i % 96 == 0:
                self.maybe_prune(force=False)
                n = len(self.x)
        self.language.visited[f"wiki:{title[:80]}"] = self.language.visited.get(f"wiki:{title[:80]}", 0) + len(toks)
        self.learnings.append(
            dict(step=self.steps, kind="wikipedia", plain=f"Ingested Wikipedia: {title} ({len(toks)} tokens)")
        )
        self.learnings = self.learnings[-80:]
        return len(toks)

    def start_wikipedia_firehose(self) -> dict[str, Any]:
        """Continuous multi-worker Wikipedia exposure — founder-authorized open firehose."""
        if getattr(self, "_firehose_on", False):
            return dict(ok=True, already=True)
        self._firehose_on = True
        # One fetcher + one absorber — stable under macOS memory pressure; volume via loop.
        batches = int(os.environ.get("GENESIS_FIREHOSE_BATCHES", "3"))
        batch_size = int(os.environ.get("GENESIS_FIREHOSE_BATCH_SIZE", "8"))
        article_cap = int(os.environ.get("GENESIS_ARTICLE_TOKENS", "6000"))
        # Tiny chunks at large n so /message can cut in between (and mid-chunk via _msg_wait).
        chunk = 12 if len(self.x) >= 4096 else 32
        import queue as _queue
        import time as _t

        q: _queue.Queue = _queue.Queue(maxsize=40)

        def fetcher() -> None:
            from .wiki_firehose import parallel_firehose

            while self._firehose_on and self.session_steps < MAX_SESSION:
                try:
                    arts = parallel_firehose(batches=batches, batch_size=batch_size)
                    if not arts:
                        with self.lock:
                            self.language.status_msg = "fetch empty/backoff"
                        _t.sleep(2.0)
                        continue
                    for art in arts:
                        if not self._firehose_on:
                            break
                        try:
                            q.put(art, timeout=10)
                        except _queue.Full:
                            break
                except Exception as e:
                    with self.lock:
                        self.language.status_msg = f"fetch skip: {e}"
                    _t.sleep(4.0)

        def absorber() -> None:
            while self._firehose_on and self.session_steps < MAX_SESSION:
                # Yield the core entirely while /message is waiting.
                if int(getattr(self, "_msg_wait", 0) or 0) > 0:
                    _t.sleep(0.2)
                    continue
                try:
                    art = q.get(timeout=1.0)
                except _queue.Empty:
                    continue
                title = art.get("title") or "?"
                toks = tokenize(art.get("text") or "")[: max(500, article_cap)]
                if not toks:
                    continue
                prev = None
                try:
                    for i in range(0, len(toks), chunk):
                        if not self._firehose_on or self.session_steps >= MAX_SESSION:
                            break
                        # Founder Send waiting — drop the rest of this article immediately.
                        if int(getattr(self, "_msg_wait", 0) or 0) > 0:
                            break
                        piece = toks[i : i + chunk]
                        with self.lock:
                            if int(getattr(self, "_msg_wait", 0) or 0) > 0:
                                break
                            prev = self.absorb_token_chunk(piece, domain="wikipedia", prev=prev)
                            if i % (chunk * 8) == 0:
                                self.maybe_prune(force=False)
                            self.language.status_msg = (
                                f"firehose {title} {min(i + chunk, len(toks))}/{len(toks)}"
                            )
                            if i % (chunk * 6) == 0:
                                self.refresh_status_cache()
                        _t.sleep(0.01)
                    # End-of-article bookkeeping — skip entirely if chat waiting.
                    if int(getattr(self, "_msg_wait", 0) or 0) > 0:
                        _t.sleep(0.05)
                        continue
                    with self.lock:
                        if int(getattr(self, "_msg_wait", 0) or 0) > 0:
                            continue
                        self.language.visited[f"wiki:{title[:80]}"] = (
                            self.language.visited.get(f"wiki:{title[:80]}", 0) + len(toks)
                        )
                        self.learnings.append(
                            dict(
                                step=self.steps,
                                kind="wikipedia",
                                plain=f"Ingested Wikipedia: {title} ({len(toks)} tokens)",
                            )
                        )
                        self.learnings = self.learnings[-80:]
                        self.event("wikipedia", title=title, tokens=len(toks))
                        # No maybe_grow/turnover here — W realloc under this lock
                        # freezes /message for tens of seconds. Develop loop owns that.
                        self.refresh_status_cache()
                        # Mark dirty; develop loop owns the compressed save.
                        self._save_needed = True
                except Exception as e:
                    with self.lock:
                        self.language.status_msg = f"absorb skip: {e}"
                    _t.sleep(0.2)

        threading.Thread(target=fetcher, daemon=True, name="wiki-fetch").start()
        threading.Thread(target=absorber, daemon=True, name="wiki-absorb").start()
        self.event("firehose_start", fetchers=1, absorbers=1, batches=batches, batch_size=batch_size)
        return dict(ok=True, fetchers=1, absorbers=1, batches=batches, batch_size=batch_size)

    def maybe_speak(self) -> dict[str, Any] | None:
        """Genesis reaches out on its own — prefers self-research over asking the founder."""
        if self.steps - self.last_speak_step < 25:
            return None
        msg = compose_outreach(self)
        # Convert curiosity asks into self-research — founder should not be the search engine.
        if msg.get("kind") == "ask" and os.environ.get("GENESIS_SELF_RESEARCH", "1") != "0":
            from .self_research import extract_topic_from_utterance

            topic = extract_topic_from_utterance(msg.get("text") or "")
            if topic and self.enqueue_research(topic):
                msg = dict(
                    step=self.steps,
                    text=f"Researching {topic} myself — not waiting on you.",
                    kind="research",
                    stage=msg.get("stage"),
                    from_genesis=True,
                    topic=topic,
                )
                self.learnings.append(
                    dict(
                        step=self.steps,
                        kind="research",
                        plain=f"Chose to research myself: {topic}",
                    )
                )
                self.learnings = self.learnings[-60:]
            else:
                self.learnings.append(
                    dict(step=self.steps, kind="ask", plain=f"Asked you: {msg['text']}")
                )
                self.learnings = self.learnings[-60:]
        self.last_speak_step = self.steps
        self.outbox.append(msg)
        self.outbox = self.outbox[-100:]
        self.event("outreach", outreach_kind=msg["kind"], text=msg["text"][:120])
        return msg

    def plain_status(self) -> dict[str, Any]:
        """Human-readable snapshot — what the UI should show."""
        research_hits = sum(
            1
            for x in (self.learnings or [])
            if (x or {}).get("kind") in ("research", "wikipedia")
        )
        research_hits += sum(
            1
            for k in (self.language.visited or {})
            if str(k).startswith(("research:", "web:", "wiki:"))
        )
        exp_total = int(getattr(self, "experiences_total", 0) or len(self.experiences or []))
        stage = voice_stage(
            self.language.tokens_seen,
            len(self.language.vocab),
            len(self.x),
            experiences=exp_total,
            research_hits=research_hits,
        )
        top = [w for w, _ in self.language.counts.most_common(15)]
        domains = dict(self.language.domain_tokens)
        asking = [m for m in self.outbox if m.get("kind") == "ask"][-5:]
        recent_voice = self.outbox[-12:]
        age = (
            "newborn"
            if self.language.tokens_seen < 1000
            else "child"
            if self.language.tokens_seen < 20000
            else "growing"
        )
        visited = self.language.visited or {}
        domain_sorted = sorted(
            ((str(k), int(v)) for k, v in (domains or {}).items()),
            key=lambda kv: -kv[1],
        )[:24]
        visited_sorted = sorted(
            ((str(k), int(v)) for k, v in visited.items()),
            key=lambda kv: -kv[1],
        )[:40]
        exps = list(self.experiences or [])
        return dict(
            age=age,
            stage=stage,
            size_plain=f"{len(self.x)} units (brain-parts), max {MAX_UNITS}",
            learning_plain=(
                f"Has taken in about {self.language.tokens_seen:,} pieces of text, "
                f"knows {len(self.language.vocab):,} word-shapes, "
                f"finished {self.language.expeditions} learning trips alone."
            ),
            words_it_uses=top,
            topics=domains,
            currently=self.language.status_msg,
            recent_learnings=[x.get("plain") for x in self.learnings[-24:]],
            experience_count=exp_total,
            experience_recent=len(exps),
            research_hit_count=research_hits,
            # Short strings kept for older UI; structured list is the real ledger.
            experiences=[
                f"{x.get('label')}: {x.get('detail', '')[:100]}" for x in exps[-10:]
            ],
            experiences_all=[
                dict(
                    label=str(x.get("label") or ""),
                    detail=str(x.get("detail") or "")[:280],
                    kind=str(x.get("kind") or "experience"),
                    step=int(x.get("step") or 0),
                    count=int(x.get("count") or 1),
                )
                for x in exps
            ],
            done=dict(
                tokens=int(self.language.tokens_seen),
                vocab=int(len(self.language.vocab)),
                expeditions=int(self.language.expeditions),
                units=int(len(self.x)),
                max_units=int(MAX_UNITS),
                growth_events=int(len(self.growth)),
                prune_events=int(len(self.prune_events)),
                research_hits=int(research_hits),
                experience_count=int(exp_total),
                visited_sources=int(len(visited)),
                domains=[{"name": k, "tokens": v} for k, v in domain_sorted],
                top_sources=[{"name": k, "tokens": v} for k, v in visited_sorted],
                recent_events=[
                    {
                        "kind": str(e.get("kind") or ""),
                        "step": int(e.get("step") or 0),
                        "detail": ", ".join(
                            f"{kk}={e[kk]}"
                            for kk in list(e)[:8]
                            if kk not in ("kind", "step")
                        )[:160],
                    }
                    for e in (self.events or [])[-12:]
                ],
            ),
            neurons=self.neuron_leaderboard(12),
            tempo=self.tempo_snapshot(),
            prune_graveyard=list(self.prune_graveyard[-60:]),
            timeline=list(self.unit_history[-800:]),
            development=list(self.development_log),
            regions=self.region_report(),
            lit=self.activity_lit(48),
            subjective=(mech := self.mechanism_lab()),
            mechanism=mech,
            network=self.network_health(),
            regime=getattr(self, "regime", "awake"),
            asking_you=[m.get("text") for m in asking],
            researching=[
                m.get("text")
                for m in self.outbox
                if m.get("kind") == "research"
            ][-5:],
            saying=recent_voice,
            how_hard=(
                f"About {self.last_spikes} spikes this step; "
                f"{100 * (1 - self.last_spikes / max(len(self.x), 1)):.0f}% quiet "
                f"(quiet is cheap)."
            ),
        )

    def neuron_leaderboard(self, k: int = 12) -> dict[str, Any]:
        """Strongest / weakest units for the UI. Prefer live graph-cache scores; else cheap proxy."""
        n = len(self.x)
        k = max(1, min(int(k), max(n, 1)))
        nodes = None
        cache = getattr(self, "_graph_cache", None) or {}
        if cache.get("nodes") and len(cache["nodes"]) == n:
            nodes = cache["nodes"]
        rows: list[dict[str, Any]]
        if nodes:
            rows = [
                dict(
                    id=int(nd.get("id", i)),
                    score=float(nd.get("score") or 0.0),
                    fire=float(nd.get("fire") or 0.0),
                    influence=float(nd.get("influence") or 0.0),
                    activity=float(nd.get("activity") or 0.0),
                    prune_risk=bool(nd.get("prune_risk")),
                    spiking=bool(nd.get("spiking")),
                )
                for i, nd in enumerate(nodes)
            ]
        else:
            # No O(n²) influence here — fire + outgoing plastic strength only.
            fire = self.fire_hz / (float(self.fire_hz.max()) + 1e-9)
            strength = np.linalg.norm(self.A, axis=1)
            strength = strength / (float(strength.max()) + 1e-9)
            score = 0.65 * fire + 0.35 * strength
            q_weak = float(np.quantile(score, 0.25)) if n else 0.12
            spike_set = set(self.prev_spikes)
            rows = [
                dict(
                    id=i,
                    score=float(score[i]),
                    fire=float(self.fire_hz[i]),
                    influence=0.0,
                    activity=float(self.x[i]),
                    prune_risk=bool(score[i] <= q_weak),
                    spiking=i in spike_set,
                )
                for i in range(n)
            ]
        ordered = sorted(rows, key=lambda r: r["score"], reverse=True)
        return dict(
            strongest=ordered[:k],
            weakest=list(reversed(ordered[-k:])),
            scored_from="graph_cache" if nodes else "fire_plastic_proxy",
        )

    def infer(self, known: dict[str, float]) -> list[dict[str, Any]]:
        values = {k: float(v) for k, v in known.items()}
        if not values or any(not math.isfinite(v) or not 0.0001 <= v <= 10000 for v in values.values()):
            raise ValueError("Use finite positive values between 0.0001 and 10000.")
        derived: list[dict[str, Any]] = []
        summary = self.core_summary()
        for _ in range(len(WORLD)):
            changed = False
            for i, (keys, out, _) in enumerate(WORLD):
                r = self.rels[i]
                if out not in values and r.count >= 8 and all(k in values for k in keys):
                    y = r.predict([values[k] for k in keys], core_summary=summary)
                    values[out] = y
                    derived.append(
                        dict(
                            quantity=out,
                            value=y,
                            from_values={k: values[k] for k in keys},
                            observations=r.count,
                            model_weights=r.mix.tolist(),
                            confidence=float(np.clip(1.0 - r.last_error, 0.0, 1.0)),
                            incomplete=bool(r.last_error > 0.2 or r.count < 16),
                        )
                    )
                    changed = True
            if not changed:
                break
        return derived

    def counterfactual(self, known: dict[str, float], vary: str, factor: float) -> dict[str, Any]:
        base = {k: float(v) for k, v in known.items()}
        if vary not in base:
            return dict(error=f"{vary} not among provided quantities")
        alt = dict(base)
        alt[vary] = base[vary] * factor
        a = self.infer(base)
        b = self.infer(alt)
        return dict(
            baseline=a,
            counterfactual=b,
            varied=vary,
            factor=factor,
            note="Derived from acquired relations; not an external oracle.",
        )

    def refresh_status_cache(self, heavy: bool = False) -> dict[str, Any]:
        """Build /state payload. Skip O(n²) influence dump unless heavy=True."""
        snap = self.status(include_vectors=heavy)
        self._status_cache = snap
        # Never rebuild graph inside /state — that O(n²) peak is a jetsam trigger.
        return snap

    def status(self, include_vectors: bool = False) -> dict[str, Any]:
        n = len(self.x)
        errors = [float(r.last_error) for r in self.rels if r.count > 0]
        plastic = float(np.linalg.norm(self.A))
        boot = float(self.plastic_at_boot or plastic)
        mean_e = float(np.mean(self.energy_window)) if self.energy_window else self.last_energy
        watt_proxy = mean_e * 400.0 * WATT_PER_REL_ENERGY_PER_SEC
        sparsity = 1.0 - (self.last_spikes / max(n, 1))
        save_vs_dense = 1.0 - (self.last_sparse_ops / max(self.last_dense_ops, 1))
        out = dict(
            step=self.steps,
            session_steps=self.session_steps,
            units=n,
            architecture="sparse_spike",
            size=dict(
                units=n,
                connections=int(n * n),
                parameters=int(2 * n * n + 12 * n),
                max_units=MAX_UNITS,
                min_units=MIN_UNITS,
            ),
            structure=dict(
                growth_events=int(getattr(self, "growth_events_total", 0) or len(self.growth)),
                prune_events=int(getattr(self, "prune_events_total", 0) or len(self.prune_events)),
                growth_events_recent=len(self.growth),
                prune_events_recent=len(self.prune_events),
                last_prune=self.prune_events[-1] if self.prune_events else None,
                mean_thresh=float(self.thresh.mean()),
                mean_fire_hz=float(self.fire_hz.mean()),
                thresh_range=[float(self.thresh.min()), float(self.thresh.max())],
                fire_hz_range=[float(self.fire_hz.min()), float(self.fire_hz.max())],
            ),
            language=self.language.dump(),
            plain=self.plain_status(),
            outbox=self.outbox[-20:],
            learnings=self.learnings[-20:],
            acquired_kinds={
                "kinds": dict((getattr(self, "acquired_kinds", None) or {}).get("kinds") or {}),
                "edges": list((getattr(self, "acquired_kinds", None) or {}).get("edges") or [])[-200:],
                "chains": list((getattr(self, "acquired_kinds", None) or {}).get("chains") or [])[-100:],
                "kind_count": len(((getattr(self, "acquired_kinds", None) or {}).get("kinds") or {})),
                "edge_count": len(((getattr(self, "acquired_kinds", None) or {}).get("edges") or [])),
                "chain_count": len(((getattr(self, "acquired_kinds", None) or {}).get("chains") or [])),
            },
            prune_events=self.prune_events[-40:],
            energy=dict(
                step_cost=self.last_energy,
                total=self.energy_total,
                watt_proxy=watt_proxy,
                watt_note="core-only toy watt proxy for sparse vs dense — not wall power, not brain 20W",
                spikes_last=self.last_spikes,
                synapses_last=self.last_synapses,
                active_last=self.last_active,
                sparsity=sparsity,
                dense_ops_last=self.last_dense_ops,
                sparse_ops_last=self.last_sparse_ops,
                ops_saved_vs_dense=save_vs_dense,
                spike_total=self.spike_total,
                synapse_total=self.synapse_total,
            ),
            spikes=self.prev_spikes,
            plastic_norm=plastic,
            plastic_change_since_boot=abs(plastic - boot),
            learning_rate_range=[float(self.rate.min()), float(self.rate.max())],
            firehose_on=bool(getattr(self, "_firehose_on", False)),
            learning=dict(
                observations=int(self.counts.sum()),
                mean_relation_error=float(np.mean(errors)) if errors else None,
                best_relation=min(
                    (
                        dict(quantity=WORLD[i][1], error=float(r.last_error), count=r.count)
                        for i, r in enumerate(self.rels)
                        if r.count >= 8
                    ),
                    key=lambda x: x["error"],
                    default=None,
                ),
                worst_relation=max(
                    (
                        dict(quantity=WORLD[i][1], error=float(r.last_error), count=r.count)
                        for i, r in enumerate(self.rels)
                        if r.count >= 8
                    ),
                    key=lambda x: x["error"],
                    default=None,
                ),
            ),
            leaders_seen=len(self.leaders),
            growth=self.growth[-80:],
            observations=int(self.counts.sum()),
            founder=dict(
                messages=self.founder_messages,
                last=self.last_founder_text[:160],
                recent=self.founder_imprints[-5:],
            ),
            relations=[
                dict(
                    inputs=list(k),
                    quantity=o,
                    family=fam,
                    count=r.count,
                    weights=r.mix.tolist(),
                    recent_log_error=r.last_error,
                    core_scale=r.core_scale,
                )
                for (k, o, fam), r in zip(WORLD, self.rels)
            ],
            events=self.events[-15:],
            curiosity=self.curiosity.dump(),
            mode_budget=self.mode_budget,
            operator_bank=self.bank.dump(),
            subjective_experience="unknown",  # never inferred from engineering gates
            network=self.network_health(),
            regime=getattr(self, "regime", "awake"),
            experiences=list(self.experiences or [])[-200:],
            experiences_total=int(getattr(self, "experiences_total", 0) or len(self.experiences or [])),
            session_limit=MAX_SESSION,
            error=self.error,
            version=STATE_VERSION,
        )
        mech = self.mechanism_lab()
        out["subjective_lab"] = mech
        out["mechanism_lab"] = mech
        out["step3"] = mech.get("step3") or self.step3_status()
        try:
            out["success_contract"] = self.success_contract()
        except Exception as e:
            out["success_contract"] = dict(
                success_established=False,
                success_established_plain="NO",
                plain=f"Success contract unavailable ({e})",
                claim="no_consciousness_claim",
                verified_subjective_experience=False,
            )
        if include_vectors:
            # Only for rare heavy dumps — O(n²) influence + huge JSON.
            out["activity"] = self.x.tolist()
            out["influence"] = self.influence().tolist()
        return out

    def save(self, path: pathlib.Path | None = None) -> None:
        target = pathlib.Path(path) if path else self.path
        target.parent.mkdir(parents=True, exist_ok=True)
        d = dict(
            version=STATE_VERSION,
            seed=self.seed,
            steps=self.steps,
            events=self.events,
            growth=self.growth,
            counts=self.counts.tolist(),
            pending=self.pending,
            leaders=sorted(self.leaders),
            window=[w.tolist() for w in self.window],
            rng=self.rng.bit_generator.state,
            rels=[r.dump() for r in self.rels],
            bank=self.bank.dump(),
            curiosity=self.curiosity.dump(),
            mode_budget=self.mode_budget,
            founder_messages=self.founder_messages,
            founder_imprints=self.founder_imprints[-80:],
            last_founder_text=self.last_founder_text,
            last_human_text=str(getattr(self, "last_human_text", "") or ""),
            chat_topic=str(getattr(self, "chat_topic", "") or ""),
            plastic_norm=float(np.linalg.norm(self.A)),
            energy_total=self.energy_total,
            spike_total=self.spike_total,
            synapse_total=self.synapse_total,
            prev_spikes=self.prev_spikes,
            prune_events=self.prune_events[-80:],
            prune_graveyard=self.prune_graveyard[-200:],
            last_prune_step=self.last_prune_step,
            language=self.language.serialize(),
            outbox=self.outbox[-80:],
            last_speak_step=self.last_speak_step,
            learnings=self.learnings[-60:],
            experiences=self.experiences[-200:],
            experiences_total=int(getattr(self, "experiences_total", 0) or len(self.experiences or [])),
            experience_links=list(getattr(self, "experience_links", None) or [])[-400:],
            acquired_kinds=(
                {
                    "kinds": dict((getattr(self, "acquired_kinds", None) or {}).get("kinds") or {}),
                    "edges": list((getattr(self, "acquired_kinds", None) or {}).get("edges") or [])[-5000:],
                    "chains": list((getattr(self, "acquired_kinds", None) or {}).get("chains") or [])[-2000:],
                }
                if isinstance(getattr(self, "acquired_kinds", None), dict)
                else {"kinds": {}, "edges": [], "chains": []}
            ),
            growth_events_total=int(getattr(self, "growth_events_total", 0) or len(self.growth or [])),
            prune_events_total=int(getattr(self, "prune_events_total", 0) or len(self.prune_events or [])),
            unit_history=self.unit_history[-800:],
            development_log=list(self.development_log),
        )
        tmp = target.with_suffix(".tmp")
        payload = {k: getattr(self, k) for k in self.keys}
        with tmp.open("wb") as f:
            np.savez_compressed(f, **payload, meta=json.dumps(d))
        os.replace(tmp, target)

    def checkpoint(self, label: str) -> pathlib.Path:
        out = ROOT / "checkpoints" / f"{label}.npz"
        self.save(out)
        return out
