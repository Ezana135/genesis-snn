"""Matched interventions on Genesis's existing sense–relate loop."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from .mechanism import region_id


PROTOCOL = {
    "id": "visual_feedback_v1",
    "pulse_steps": 1,
    "early_steps": 3,
    "total_steps": 9,
    "pulse_amplitude": 1.25,
    "phase_offsets": (0, 1, 2),
    "minimum_separation": 0.001,
    "minimum_relative_loss": 0.20,
}


def fork_for_probe(core: Any) -> Any:
    """Isolate everything written by a frozen core step."""
    trial = copy.copy(core)
    for name in (
        "x", "v", "refract", "trace", "fire_hz", "workspace", "self_state",
        "f", "h", "slow", "thresh", "recent",
    ):
        setattr(trial, name, getattr(core, name).copy())
    for name in ("W", "A"):
        weights = getattr(core, name).view()
        weights.flags.writeable = False
        setattr(trial, name, weights)
    trial.energy_window = list(core.energy_window)
    trial.prev_spikes = list(core.prev_spikes)
    return trial


def _sector(n: int, index: int) -> slice:
    members = [i for i in range(n) if region_id(i, n) == index]
    return slice(members[0], members[-1] + 1)


def _stimuli(
    n: int, sense: slice, voltage_pulse: bool
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    indices = np.arange(sense.start, sense.stop)
    groups = indices[: (len(indices) // 4) * 4].reshape(-1, 4)
    inputs = groups[:, :2].ravel()
    readout = np.setdiff1d(indices, inputs, assume_unique=True)
    if not voltage_pulse:
        indices = np.arange(len(groups))
        clamp_size = (len(groups) // 2) * 2
        return {
            "red": groups[:clamp_size, 0],
            "green": groups[:clamp_size, 1],
            "gray": groups[indices[:clamp_size], indices[:clamp_size] % 2],
        }, inputs, readout
    red = np.zeros(n, dtype=np.float32)
    green = np.zeros_like(red)
    red[groups[:, 0]] = PROTOCOL["pulse_amplitude"]
    green[groups[:, 1]] = PROTOCOL["pulse_amplitude"]
    return {"red": red, "green": green, "gray": (red + green) / 2}, inputs, readout


def _trial(
    initial: Any,
    pulse: np.ndarray,
    projection: tuple[slice, slice] | None,
    inputs: np.ndarray,
    voltage_pulse: bool,
) -> tuple[np.ndarray, np.ndarray]:
    core = fork_for_probe(initial)
    voltages = []
    spikes = []
    for step in range(PROTOCOL["total_steps"]):
        cut = projection if step >= PROTOCOL["early_steps"] else None
        stimulus_on = step < PROTOCOL["pulse_steps"]
        drive = pulse if voltage_pulse and stimulus_on else None
        forced = (inputs, pulse) if not voltage_pulse and stimulus_on else None
        core.core_step(
            drive, adapt=False, blocked_projection=cut, record_history=False,
            forced_input_spikes=forced,
        )
        voltages.append(np.tanh(core.v / core.thresh))
        spiking = np.zeros(len(core.x), dtype=bool)
        spiking[core.prev_spikes] = True
        spikes.append(spiking)
    return np.asarray(voltages), np.asarray(spikes)


def _distance(a: np.ndarray, b: np.ndarray, units: slice | np.ndarray) -> np.ndarray:
    delta = a[:, units] - b[:, units]
    return np.sqrt(np.mean(np.square(delta, dtype=np.float64), axis=1))


def _measure_phase(
    initial: Any,
    stimuli: dict[str, np.ndarray],
    inputs: np.ndarray,
    readout: np.ndarray,
    projections: dict[str, tuple[slice, slice] | None],
    relay: slice,
    voltage_pulse: bool,
) -> dict[str, Any]:
    early = PROTOCOL["early_steps"]
    metrics = {}
    for condition, projection in projections.items():
        red, red_spikes = _trial(initial, stimuli["red"], projection, inputs, voltage_pulse)
        green, green_spikes = _trial(initial, stimuli["green"], projection, inputs, voltage_pulse)
        gray, _ = _trial(initial, stimuli["gray"], projection, inputs, voltage_pulse)
        sense_separation = _distance(red, green, readout)
        relay_separation = _distance(red, green, relay)
        metrics[condition] = {
            "early_input_separation": (
                float(_distance(red, green, inputs)[0]) if voltage_pulse
                else float(np.mean(red_spikes[0, inputs] != green_spikes[0, inputs]))
            ),
            "early_relay_separation": float(relay_separation[1:early].mean()),
            "late_sense_separation": float(sense_separation[early:].mean()),
            "late_red_gray_separation": float(_distance(red, gray, readout)[early:].mean()),
            "late_green_gray_separation": float(_distance(green, gray, readout)[early:].mean()),
            "late_spike_disagreement": float(
                np.mean(red_spikes[early:, readout] != green_spikes[early:, readout])
            ),
            "sense_separation_by_step": sense_separation.tolist(),
            "relay_separation_by_step": relay_separation.tolist(),
        }
    return metrics


def run_visual_feedback(core: Any, *, voltage_pulse: bool = False) -> dict[str, Any]:
    """Test one causal candidate with fixed weights, timing, and matched inputs."""
    n = len(core.x)
    if n < 64:
        raise ValueError("Visual feedback probe requires at least 64 units.")
    reference = fork_for_probe(core)
    reference.regime = "awake"
    sense, relay, act = (_sector(n, i) for i in (1, 2, 6))
    stimuli, inputs, readout = _stimuli(n, sense, voltage_pulse)
    if not len(stimuli["red"]):
        raise ValueError("Visual feedback probe requires at least two color input groups.")
    projections = {
        "intact": None,
        "feedback_cut": (sense, relay),
        "control_cut": (sense, act),
    }
    strengths = {
        name: float(np.linalg.norm(2.5 * core.W[target, source] + core.A[target, source]))
        for name, (target, source) in list(projections.items())[1:]
    }
    phases = []
    previous_offset = 0
    minimum = PROTOCOL["minimum_separation"]
    for offset in PROTOCOL["phase_offsets"]:
        for _ in range(offset - previous_offset):
            reference.core_step(adapt=False, record_history=False)
        previous_offset = offset
        conditions = _measure_phase(reference, stimuli, inputs, readout, projections, relay, voltage_pulse)
        intact = conditions["intact"]
        cut = conditions["feedback_cut"]
        control = conditions["control_cut"]
        late = intact["late_sense_separation"]
        loss = late - cut["late_sense_separation"]
        control_loss = late - control["late_sense_separation"]
        early_matches = all(
            trial["relay_separation_by_step"][:PROTOCOL["early_steps"]]
            == intact["relay_separation_by_step"][:PROTOCOL["early_steps"]]
            and trial["early_input_separation"] == intact["early_input_separation"]
            for trial in conditions.values()
        )
        checks = {
            "early_input_reaches_relay": (
                intact["early_input_separation"] >= minimum
                and intact["early_relay_separation"] >= minimum
            ),
            "early_trajectories_match": early_matches,
            "late_signal_present": (
                late >= minimum
                and intact["late_red_gray_separation"] >= minimum
                and intact["late_green_gray_separation"] >= minimum
            ),
            "feedback_cut_selectively_reduces_signal": (
                loss >= max(minimum, PROTOCOL["minimum_relative_loss"] * late)
                and loss - abs(control_loss) >= minimum
            ),
        }
        phases.append({
            "offset": offset,
            "checks": checks,
            "feedback_loss": loss,
            "control_loss": control_loss,
            "conditions": conditions,
        })
    baseline_valid = all(
        phase["checks"]["early_input_reaches_relay"] and phase["checks"]["early_trajectories_match"]
        for phase in phases
    )
    supported = all(all(phase["checks"].values()) for phase in phases)
    verdict = "supported" if supported else "not_supported" if baseline_valid else "inconclusive"
    return {
        "protocol": {
            **PROTOCOL,
            "id": "visual_feedback_v1" if voltage_pulse else "visual_feedback_input_spikes_v1",
            "input": "voltage_pulse" if voltage_pulse else "one_step_spike_clamp",
        },
        "t": time.time(),
        "step": int(core.steps),
        "units": n,
        "regime": "awake",
        "dense_path_enabled": os.environ.get("GENESIS_DENSE", "1") != "0",
        "projection_strengths": strengths,
        "input_units_per_hue": len(inputs) // 2,
        "held_out_sense_units": len(readout),
        "verdict": verdict,
        "phases": phases,
        "subjective_experience": "unknown",
    }


def run_saved_visual_feedback(
    state: Path, output: Path, *, voltage_pulse: bool = False
) -> dict[str, Any]:
    from .being import Genesis

    state = state.resolve()
    # Genesis publishes saves by atomic replacement. Pin the exact file used here.
    with tempfile.TemporaryDirectory(prefix=".visual-feedback-", dir=state.parent) as tmp:
        snapshot = Path(tmp) / "state.npz"
        os.link(state, snapshot)
        with snapshot.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        report = run_visual_feedback(Genesis(snapshot), voltage_pulse=voltage_pulse)
    report["checkpoint_sha256"] = digest
    report["checkpoint"] = str(state)
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as stream:
        temp_output = Path(stream.name)
        try:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            os.replace(temp_output, output)
        finally:
            temp_output.unlink(missing_ok=True)
    return report
