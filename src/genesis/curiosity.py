"""Functional curiosity: learning-progress modes (inspired by IAC; not subjective feeling)."""
from __future__ import annotations

from typing import Any

import numpy as np

from .learning import Relation


MODES = ("external", "revisit", "internal")


class CuriosityController:
    def __init__(self, n_ports: int):
        self.n_ports = n_ports
        self.mode_counts = {m: 0 for m in MODES}
        self.last_mode = "internal"
        self.last_port: int | None = None
        self.history: list[dict[str, Any]] = []

    def learning_progress(self, rel: Relation) -> float:
        if len(rel.progress_hist) < 4:
            return max(rel.progress, 0.0) + 0.35 / (1 + rel.count) ** 0.5
        recent = np.mean(rel.progress_hist[-8:])
        older = np.mean(rel.progress_hist[-24:-8]) if len(rel.progress_hist) >= 24 else 0.0
        # Prefer improving regions; avoid saturated zero-progress and pure novelty chasing.
        return float(max(recent - 0.35 * max(older, 0.0), 0.0) + 0.08 / (1 + rel.count) ** 0.5)

    def choose(
        self,
        rels: list[Relation],
        core_activity: np.ndarray,
        allow_external: bool = True,
    ) -> tuple[str, int | None]:
        scores = np.array([self.learning_progress(r) for r in rels])
        # Strong coverage drive until every port has a usable sample base.
        coverage = np.array([1.2 / (1 + r.count) ** 0.5 for r in rels])
        under = np.array([1.5 if r.count < 8 else 0.0 for r in rels])
        core_bias = np.array(
            [0.03 * np.tanh(core_activity[(i * 5) % len(core_activity)]) for i in range(len(rels))]
        )
        external_score = scores + coverage + under + core_bias
        revisit_score = np.array(
            [
                (
                    0.35 * max(r.progress, 0.0)
                    + 0.25 * max(r.last_error - 0.05, 0.0)
                )
                * (1.0 if r.count >= 12 else 0.15)
                for r in rels
            ]
        )
        # After basic coverage, reserve a fraction of choices for revisit/internal.
        min_count = min(r.count for r in rels)
        mean_ext = float(np.mean(external_score))
        n_choices = sum(self.mode_counts.values())
        if min_count < 8:
            mode = "external"
            port = int(np.argmax(external_score))
        else:
            phase = n_choices % 10
            if phase in (2, 5):
                mode = "revisit"
                port = int(np.argmax(revisit_score))
            elif phase == 8:
                mode = "internal"
                port = None
            else:
                mode = "external"
                port = int(np.argmax(external_score))
        if not allow_external:
            mode, port = "internal", None
        self.last_mode = mode
        self.last_port = port
        self.mode_counts[mode] += 1
        self.history.append(dict(mode=mode, port=port, mean_ext=mean_ext))
        self.history = self.history[-240:]
        return mode, port

    def dump(self) -> dict[str, Any]:
        return dict(
            mode_counts=self.mode_counts,
            last_mode=self.last_mode,
            last_port=self.last_port,
            history=self.history[-40:],
        )

    def load(self, d: dict[str, Any]) -> None:
        self.mode_counts = dict(d.get("mode_counts", {m: 0 for m in MODES}))
        self.last_mode = d.get("last_mode", "internal")
        self.last_port = d.get("last_port")
        self.history = list(d.get("history", []))
