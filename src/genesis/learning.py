"""Bounded learning primitives and operator-bank recombination.

Primitives are supplied. Recombination coefficients develop from experience.
No unrestricted executable self-modification.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def feature_bank(v: np.ndarray) -> list[np.ndarray]:
    """Inspectable feature transforms (primitives). Same three families as Genesis v2."""
    v = np.asarray(v, float)
    z = np.log(np.clip(v, 1e-12, None))
    cross = [v[i] * v[j] for i in range(len(v)) for j in range(i + 1, len(v))]
    return [
        np.r_[1.0, z],
        np.r_[1.0, v],
        np.r_[1.0, v, v * v, cross],
    ]


class Relation:
    """Online multi-operator relation with RLS updates gated by core attention."""

    def __init__(self, n_inputs: int, family: str):
        self.n_inputs = n_inputs
        self.family = family
        sizes = [len(f) for f in feature_bank(np.ones(n_inputs))]
        self.sizes = sizes
        self.w = [np.zeros(k) for k in sizes]
        self.cov = [np.eye(k) * 10.0 for k in sizes]
        self.err = np.ones(len(sizes))
        self.mix = np.ones(len(sizes)) / len(sizes)
        self.count = 0
        self.progress = 0.0
        self.last_error = 1.0
        self.progress_hist: list[float] = []
        # Core engagement trace: how strongly recurrent activity participated in acquisition.
        # Used for inspection and causal tests; prediction remains operator-mixture based so
        # held-out queries are not poisoned by unrelated current core state.
        self.core_w = np.zeros(8)
        self.core_cov = np.eye(8) * 5.0
        self.core_scale = 0.0
        self.core_log_bias = 0.0

    def predictions(self, v: np.ndarray) -> np.ndarray:
        feats = feature_bank(v)
        raw = np.array([float(np.dot(w, x)) for w, x in zip(self.w, feats)])
        # op0 is log-domain; others are positive affine/quadratic
        out = np.empty(len(raw))
        out[0] = math.exp(float(np.clip(raw[0], -12, 12)))
        out[1:] = np.maximum(raw[1:], 1e-6)
        return out

    def predict(self, v: np.ndarray, core_summary: np.ndarray | None = None) -> float:
        del core_summary  # retained for API compatibility; not used at query time
        return float(self.mix @ self.predictions(v))

    def observe(self, v: np.ndarray, y: float, gate: float = 1.0, core_summary: np.ndarray | None = None) -> None:
        gate = float(np.clip(gate, 0.05, 1.0))
        pred = self.predictions(v)
        error = np.minimum(np.abs(np.log(pred) - math.log(y)), 8.0)
        old = self.err.copy()
        self.err = 0.92 * self.err + 0.08 * (error ** 2)
        self.progress = 0.9 * self.progress + 0.1 * float(np.mean(old - self.err))
        self.progress_hist.append(self.progress)
        self.progress_hist = self.progress_hist[-64:]
        # Softmax mix from errors; attention gate scales how fast mixture commits.
        logits = -5.0 * np.log(self.err + 1e-4)
        logits -= logits.max()
        soft = np.exp(logits)
        soft /= soft.sum()
        blend = 0.20 + 0.35 * gate
        self.mix = (1 - blend) * self.mix + blend * soft
        self.mix /= self.mix.sum()
        self.last_error = float(self.mix @ error)
        targets = [math.log(y), y, y]
        # Attention gate mainly shapes mixture commitment and core engagement traces.
        # Primary RLS updates stay near full strength so acquisition remains effective.
        step = 0.9 + 0.1 * gate
        for k, (f, target) in enumerate(zip(feature_bank(v), targets)):
            C = self.cov[k]
            gain = C @ f / (1.0 + f @ C @ f)
            self.w[k] += step * gain * (target - self.w[k] @ f)
            self.cov[k] = C - np.outer(gain, f) @ C
        if core_summary is not None:
            base = float(self.mix @ pred)
            residual = math.log(y) - math.log(max(base, 1e-12))
            f = core_summary
            C = self.core_cov
            gain = C @ f / (1.0 + f @ C @ f)
            self.core_w += gate * gain * (residual - self.core_w @ f)
            self.core_cov = C - np.outer(gain, f) @ C
            self.core_scale = float(np.clip(0.94 * self.core_scale + 0.06 * gate, 0.0, 0.85))
            self.core_log_bias = 0.97 * self.core_log_bias + 0.03 * gate * residual
        self.count += 1

    def dump(self) -> dict[str, Any]:
        return dict(
            w=[w.tolist() for w in self.w],
            cov=[c.tolist() for c in self.cov],
            err=self.err.tolist(),
            mix=self.mix.tolist(),
            count=self.count,
            progress=self.progress,
            last_error=self.last_error,
            progress_hist=self.progress_hist,
            core_w=self.core_w.tolist(),
            core_cov=self.core_cov.tolist(),
            core_scale=self.core_scale,
            core_log_bias=self.core_log_bias,
            family=self.family,
            n_inputs=self.n_inputs,
        )

    def load(self, d: dict[str, Any]) -> None:
        self.w = [np.array(x) for x in d["w"]]
        self.cov = [np.array(x) for x in d["cov"]]
        self.err = np.array(d["err"])
        self.mix = np.array(d.get("mix", np.ones(len(self.w)) / len(self.w)))
        self.count = d["count"]
        self.progress = d["progress"]
        self.last_error = d["last_error"]
        self.progress_hist = list(d.get("progress_hist", []))
        self.core_w = np.array(d.get("core_w", np.zeros(8)))
        self.core_cov = np.array(d.get("core_cov", np.eye(8) * 5.0))
        self.core_scale = float(d.get("core_scale", 0.0))
        self.core_log_bias = float(d.get("core_log_bias", 0.0))


class OperatorBank:
    """Family-level priors over operator mixtures — the learning-to-learn substrate."""

    def __init__(self, n_ops: int = 3):
        self.n_ops = n_ops
        self.family_prior = {
            "A": np.ones(n_ops) / n_ops,
            "B": np.ones(n_ops) / n_ops,
            "C": np.ones(n_ops) / n_ops,
        }
        self.transfer_events: list[dict[str, Any]] = []

    def absorb(self, family: str, mix: np.ndarray, progress: float) -> None:
        if progress <= 0:
            return
        prior = self.family_prior[family]
        self.family_prior[family] = prior * 0.9 + mix * 0.1
        self.family_prior[family] /= self.family_prior[family].sum()

    def seed_relation(self, rel: Relation) -> None:
        prior = self.family_prior[rel.family]
        rel.mix = prior.copy()

    def transfer_prior(self, source: str, target: str) -> np.ndarray:
        """Copy developed prior from one family to another (bounded recombination reuse)."""
        transferred = self.family_prior[source].copy()
        self.family_prior[target] = 0.5 * self.family_prior[target] + 0.5 * transferred
        self.family_prior[target] /= self.family_prior[target].sum()
        self.transfer_events.append(
            dict(source=source, target=target, prior=self.family_prior[target].tolist())
        )
        return self.family_prior[target].copy()

    def dump(self) -> dict[str, Any]:
        return dict(
            family_prior={k: v.tolist() for k, v in self.family_prior.items()},
            transfer_events=self.transfer_events[-40:],
        )

    def load(self, d: dict[str, Any]) -> None:
        self.family_prior = {k: np.array(v) for k, v in d["family_prior"].items()}
        self.transfer_events = list(d.get("transfer_events", []))
