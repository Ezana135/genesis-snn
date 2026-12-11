"""Neutral synthetic environments. Laws are hidden from the learner."""
from __future__ import annotations

import numpy as np

# Default developmental ports (families A/B). Family C is held out for transfer tests.
WORLD = [
    (("mass", "source_mass", "distance"), "force", "A"),
    (("force", "mass"), "acceleration", "A"),
    (("mass", "speed"), "energy", "A"),
    (("speed", "duration"), "travel", "A"),
    (("voltage", "resistance"), "current", "A"),
    (("voltage", "current"), "power", "A"),
    (("width", "height"), "area", "B"),
    (("area", "depth"), "volume", "B"),
    (("x", "y"), "sum", "B"),
    (("x", "y"), "mix", "B"),
]

LAWS = [
    lambda v: 0.5 * v[0] * v[1] / v[2] ** 2,
    lambda v: v[0] / v[1],
    lambda v: 0.5 * v[0] * v[1] ** 2,
    lambda v: v[0] * v[1],
    lambda v: v[0] / v[1],
    lambda v: v[0] * v[1],
    lambda v: v[0] * v[1],
    lambda v: v[0] * v[1],
    lambda v: v[0] + v[1],
    lambda v: 0.4 * v[0] + 0.6 * v[1] ** 2,
]

# Held-out transfer family: same operator primitives, novel quantity names/laws surface.
TRANSFER_WORLD = [
    (("flow", "time"), "volume_flow", "C"),
    (("pressure", "area_c"), "force_c", "C"),
]
TRANSFER_LAWS = [
    lambda v: v[0] * v[1],
    lambda v: v[0] * v[1],
]

FAMILY_INDEX = {
    "A": [i for i, p in enumerate(WORLD) if p[2] == "A"],
    "B": [i for i, p in enumerate(WORLD) if p[2] == "B"],
}


def sample_inputs(rng: np.random.Generator, n_inputs: int) -> np.ndarray:
    return np.exp(rng.uniform(-0.9, 0.9, n_inputs))


def all_quantity_names() -> list[str]:
    names = set()
    for keys, out, _ in WORLD + TRANSFER_WORLD:
        names.update(keys)
        names.add(out)
    return sorted(names)
