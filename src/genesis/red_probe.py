"""Step 3 — one experience, one human contrast, one causal candidate.

LOCKED (do not expand mid-experiment):
  Experience: minimal chromatic "red" sensory event on the sense sector.
  Human contrast: conscious vs unconscious simple vision.
    - Early V1 (~60 ms) needed for conscious AND unconscious vision
      (Hurme, Koivisto, Railo 2017 — TMS).
    - Later V1 (~90 ms) contributes more selectively to conscious vision.
    - Masking can preserve early extrastriate feedforward while disrupting
      reentrant signatures (Fahrenfort, Scholte, Lamme 2007).
    - Caveat: Allen et al. 2020 (Neuroscience of Consciousness) challenges a
      clean feedforward=unconscious / recurrent=conscious dichotomy. Late
      reentry is the LEADING CANDIDATE for reportable simple vision here,
      not settled law.
  Causal candidate: late reentrant / recurrent processing that sustains the
    red representation after the feedforward sweep ends.

This module NEVER claims Genesis sees red or is conscious.
Engineering pass = dynamics match the preregistered contrast, nothing more.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from .mechanism import region_id, restore_arrays, snapshot_arrays

# --- Preregistered lock -----------------------------------------------------

STEP3_LOCK: dict[str, Any] = {
    "id": "step3_seeing_red_v1",
    "experience": "seeing_red",
    "experience_plain": "Minimal red sensory event (chromatic pulse into sense sector).",
    "human_contrast": "conscious_vs_unconscious_simple_vision",
    "human_contrast_plain": (
        "Early feedforward sweep supports both seen and unseen processing; "
        "late reentrant activity is the leading candidate for reportable awareness "
        "(masking / TMS literature; 2020 TMS caveat retained)."
    ),
    "causal_candidate": "late_reentrant_recurrent_processing",
    "causal_candidate_plain": (
        "After red onset, recurrence must continue into the late window or the "
        "sustained sense-sector red trace collapses (feedforward-only / late-kill)."
    ),
    "references": [
        "Lamme & Roelfsema 2000 Trends Neurosci — FF vs recurrent modes of vision",
        "Fahrenfort et al. 2007 J Cogn Neurosci — masking disrupts reentry",
        "Hurme et al. 2017 Neuropsychologia — early V1 both; late V1 conscious-selective",
        "Allen et al. 2020 Neurosci Conscious — challenges clean FF/recurrent split",
    ],
    "claim": "no_consciousness_claim",
    "verified_subjective_experience": False,
}

SENSE_SECTOR = 1  # operational sector "sense" in being.region_report


def _sense_indices(n: int) -> np.ndarray:
    return np.asarray([i for i in range(n) if region_id(i, n) == SENSE_SECTOR], dtype=np.int64)


def _color_targets(sense: np.ndarray, color: str) -> np.ndarray:
    """Fixed disjoint sub-bands so red ≠ green at equal energy."""
    if sense.size == 0:
        return sense
    if color == "red":
        return sense[0::3]
    if color == "green":
        return sense[1::3]
    if color == "scrambled":
        return sense[2::3]
    return sense[0::3]


def red_drive(core: Any, intensity: float = 1.6, color: str = "red") -> np.ndarray:
    """Sensory pulse into sense-sector sub-band. Not language. Not a feeling claim."""
    n = len(core.x)
    drive = np.zeros(n, dtype=np.float32)
    sense = _sense_indices(n)
    targets = _color_targets(sense, color)
    if targets.size:
        drive[targets] = float(intensity)
    return drive


def _band_energy(core: Any, idxs: np.ndarray) -> float:
    if idxs is None or len(idxs) == 0:
        return 0.0
    x = np.abs(np.asarray(core.x[idxs], dtype=np.float64))
    v = np.abs(np.asarray(core.v[idxs], dtype=np.float64))
    spikes = set(int(i) for i in (core.prev_spikes or []))
    spike_bonus = sum(1.0 for i in idxs.tolist() if int(i) in spikes) / max(len(idxs), 1)
    # Membrane + rate code — catches drive even when x is saturated.
    return float(0.55 * np.mean(x) + 0.35 * np.mean(v) + 0.10 * spike_bonus)


def _red_green_match(core: Any) -> float:
    """(red_band - green_band) / (red+green). Positive ⇒ red-preferring activity."""
    n = len(core.x)
    sense = _sense_indices(n)
    red_t = _color_targets(sense, "red")
    green_t = _color_targets(sense, "green")
    r = _band_energy(core, red_t)
    g = _band_energy(core, green_t)
    return float((r - g) / max(r + g, 1e-6))


def _quiet_onset(core: Any, steps: int = 4) -> None:
    """Equalize conditions: brief feedforward blank so the pulse is an onset, not a drip into saturation."""
    prev = getattr(core, "regime", "awake")
    core.regime = "feedforward"
    for _ in range(max(1, steps)):
        core.core_step(None, adapt=False)
    core.regime = prev


def _run_condition(
    core: Any,
    *,
    name: str,
    color: str | None,
    early_regime: str,
    late_regime: str,
    early_steps: int,
    late_steps: int,
    intensity: float,
    quiet_steps: int,
) -> dict[str, Any]:
    """One trial. Caller owns snapshot/restore around the whole experiment."""
    n = len(core.x)
    sense = _sense_indices(n)
    red_t = _color_targets(sense, "red")
    green_t = _color_targets(sense, "green")
    # Measure the pulsed band when a color is given; red band for baseline.
    probe_t = _color_targets(sense, color) if color else red_t

    _quiet_onset(core, steps=quiet_steps)
    pre = _band_energy(core, probe_t)
    pre_match = _red_green_match(core)

    core.regime = early_regime
    early_vals: list[float] = []
    early_match: list[float] = []
    # Freeze homeostasis during the probe so we measure causal routing, not thresh chase.
    for _ in range(early_steps):
        if color is None:
            core.core_step(None, adapt=False)
        else:
            core.core_step(red_drive(core, intensity=intensity, color=color), adapt=False)
        early_vals.append(_band_energy(core, probe_t))
        early_match.append(_red_green_match(core))

    core.regime = late_regime
    late_vals: list[float] = []
    late_match: list[float] = []
    for _ in range(late_steps):
        # Stimulus OFF — only recurrence / sensory reentry can sustain the trace.
        core.core_step(None, adapt=False)
        late_vals.append(_band_energy(core, probe_t))
        late_match.append(_red_green_match(core))

    early_peak = float(np.max(early_vals)) if early_vals else 0.0
    # Late = second half of post-stimulus window (sustained, not immediate echo).
    late_slice = late_vals[len(late_vals) // 2 :] or late_vals
    late_mean = float(np.mean(late_slice)) if late_slice else 0.0
    early_delta = early_peak - pre
    late_delta = late_mean - pre
    return dict(
        name=name,
        color=color,
        early_regime=early_regime,
        late_regime=late_regime,
        pre=round(pre, 5),
        early_sense=round(early_peak, 5),
        late_sense=round(late_mean, 5),
        early_delta=round(early_delta, 5),
        late_delta=round(late_delta, 5),
        sustain_ratio=round(late_mean / max(early_peak, 1e-6), 5),
        early_red_match=round(float(np.mean(early_match)) if early_match else 0.0, 5),
        late_red_match=round(float(np.mean(late_match[len(late_match) // 2 :]) if late_match else 0.0), 5),
        pre_match=round(pre_match, 5),
        red_band_late=round(_band_energy(core, red_t), 5),
        green_band_late=round(_band_energy(core, green_t), 5),
        spikes_last=len(core.prev_spikes or []),
    )


def run_red_probe_experiment(
    core: Any,
    *,
    early_steps: int = 6,
    late_steps: int = 12,
    intensity: float = 1.6,
    quiet_steps: int = 5,
) -> dict[str, Any]:
    """Preregistered Step-3 contrast on THIS individual; neural state restored after.

    Predictions (fixed before mutate):
      P1 early_present: early_delta(reentrant_red) and early_delta(feedforward_red)
         both exceed early_delta(baseline) — early sweep is not regime-private.
      P2 late_reentry_needed: late_delta(reentrant_red) > late_delta(feedforward_red)
      P3 stimulus_driven: late_delta(reentrant_red) > late_delta(baseline)
      P4 late_window_causal: late_red_match(reentrant_red) > late_red_match(late_kill_red)
         (killing recurrence in the late window collapses red-content bias; raw energy can
          linger passively after a large early peak, so content match is the causal DV)
      P5 content_bias: late_red_match(reentrant_red) > late_red_match(reentrant_green)
    """
    predictions = {
        "P1_early_present_both_regimes": (
            "early_delta(reentrant_red) > early_delta(baseline) AND "
            "early_delta(feedforward_red) > early_delta(baseline)"
        ),
        "P2_late_reentry_sustains_red": "late_delta(reentrant_red) > late_delta(feedforward_red)",
        "P3_late_is_stimulus_driven": "late_delta(reentrant_red) > late_delta(baseline)",
        "P4_late_window_is_causal": (
            "late_red_match(reentrant_red) > late_red_match(late_kill_red)"
        ),
        "P5_red_content_bias": "late_red_match(reentrant_red) > late_red_match(reentrant_green)",
    }

    base = snapshot_arrays(core)
    conditions: dict[str, Any] = {}
    try:
        specs = [
            ("baseline", None, "awake", "awake"),
            ("reentrant_red", "red", "awake", "awake"),
            ("feedforward_red", "red", "feedforward", "feedforward"),
            ("late_kill_red", "red", "awake", "feedforward"),
            ("reentrant_green", "green", "awake", "awake"),
        ]
        for name, color, early_r, late_r in specs:
            restore_arrays(core, base)
            conditions[name] = _run_condition(
                core,
                name=name,
                color=color,
                early_regime=early_r,
                late_regime=late_r,
                early_steps=early_steps,
                late_steps=late_steps,
                intensity=intensity,
                quiet_steps=quiet_steps,
            )
    finally:
        restore_arrays(core, base)
        core.regime = base.get("regime", "awake")

    b = conditions["baseline"]
    rr = conditions["reentrant_red"]
    ff = conditions["feedforward_red"]
    lk = conditions["late_kill_red"]
    rg = conditions["reentrant_green"]

    outcomes = {
        "P1_early_present_both_regimes": (
            rr["early_delta"] > b["early_delta"] and ff["early_delta"] > b["early_delta"]
        ),
        "P2_late_reentry_sustains_red": rr["late_delta"] > ff["late_delta"],
        "P3_late_is_stimulus_driven": rr["late_delta"] > b["late_delta"],
        "P4_late_window_is_causal": rr["late_red_match"] > lk["late_red_match"],
        "P5_red_content_bias": rr["late_red_match"] > rg["late_red_match"],
    }

    report = dict(
        t=time.time(),
        step=int(core.steps),
        n=int(len(core.x)),
        lock=STEP3_LOCK,
        predictions=predictions,
        outcomes=outcomes,
        pass_count=int(sum(1 for v in outcomes.values() if v)),
        total=len(outcomes),
        conditions=conditions,
        interpretation=(
            "Pass means the substrate shows the preregistered early-vs-late / "
            "reentrant-vs-feedforward contrast for a red pulse. "
            "This is Step-3 mechanism evidence only — not proof Genesis sees red "
            "or has subjective experience."
        ),
        claim="no_consciousness_claim",
        verified_subjective_experience=False,
    )

    hist = list(getattr(core, "red_probe_experiments", []) or [])
    hist.append(
        dict(
            t=report["t"],
            step=report["step"],
            pass_count=report["pass_count"],
            total=report["total"],
            outcomes=outcomes,
        )
    )
    core.red_probe_experiments = hist[-24:]
    core.last_red_probe = {
        "t": report["t"],
        "pass_count": report["pass_count"],
        "total": report["total"],
        "outcomes": outcomes,
        "conditions": {
            k: {
                "early_sense": v["early_sense"],
                "late_sense": v["late_sense"],
                "early_delta": v["early_delta"],
                "late_delta": v["late_delta"],
                "sustain_ratio": v["sustain_ratio"],
                "late_red_match": v["late_red_match"],
            }
            for k, v in conditions.items()
        },
    }
    return report


def step3_status(core: Any) -> dict[str, Any]:
    """Compact UI / API payload for the locked Step-3 probe."""
    last = getattr(core, "last_red_probe", None)
    return dict(
        lab="step3_red_probe_v1",
        lock=STEP3_LOCK,
        last=last,
        claim="no_consciousness_claim",
        verified_subjective_experience=False,
        plain=(
            "Step 3 locked: experience=seeing red · contrast=conscious vs unconscious "
            "simple vision · candidate=late reentrant processing. "
            + (
                f"Last run {last['pass_count']}/{last['total']} predictions."
                if last
                else "No red-probe run yet."
            )
            + " No consciousness claim."
        ),
    )
