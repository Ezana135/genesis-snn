"""Mechanism Lab — candidate mechanisms tied to subjective-experience research.

This module does NOT certify consciousness. It:
  1. Catalogues mechanisms that change across awake / dream / dreamless / anesthesia
     in human neuroscience (PCI / complexity / recurrent causal interactions).
  2. Hooks those mechanisms into Genesis's actual dynamics (not side-score theater).
  3. Runs controlled regime experiments with negative controls.

Evidence anchors (non-exhaustive):
  - PCI high in wake/REM-like, low in deep NREM / propofol / xenon (Casali, Sarasso…).
  - OFF-periods / bistability break recurrent causal interactions under anesthesia/sleep.
  - 2025 Cogitate Nature adversarial test: IIT and GNWT both challenged — treat as competitors.
  - Butlin/Chalmers/Bengio-style indicators: theory-derived credence, not a pass/fail exam.
"""
from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np

# Scientific catalog — status is about Genesis implementation, not proven experience.
MECHANISM_CATALOG: list[dict[str, Any]] = [
    {
        "id": "recurrent_processing",
        "name": "Recurrent processing",
        "hypothesis": "Feedback loops sustaining activity beyond feedforward sweep (RPT-adjacent).",
        "human_evidence": "Wake/REM sustain recurrent cortical interactions; anesthesia/NREM often fragment them.",
        "competing": "May be necessary but not sufficient; feedforward nets can look busy without recurrence.",
        "in_genesis": "implemented",
        "role": "W/A recurrent delivery + sensory_trace late reentry (Step-3 red probe candidate).",
    },
    {
        "id": "causal_complexity",
        "name": "Perturbational / causal complexity",
        "hypothesis": "A brief perturbation spreads into differentiated, integrated activity (PCI family).",
        "human_evidence": "PCI high wake/dreaming-capable states; low deep sleep / many anesthetics.",
        "competing": "Complexity can track arousal without proving contentful experience.",
        "in_genesis": "measured",
        "role": "Live PCI-lite on spike rasters; anesthesia regime should drop it.",
    },
    {
        "id": "bistability_off",
        "name": "Bistability / OFF-periods",
        "hypothesis": "Activity-dependent silencing breaks causal chains (sleep/anesthesia mechanism).",
        "human_evidence": "OFF-periods after activation → local stereotyped responses, low PCI.",
        "competing": "Ketamine can keep complexity with disconnected experience — not one drug story.",
        "in_genesis": "implemented",
        "role": "Anesthesia regime deepens slow adaptation after spikes (OFF proxy) inside core_step.",
    },
    {
        "id": "global_availability",
        "name": "Global availability / workspace broadcast",
        "hypothesis": "Local winners become widely available (GNW-adjacent).",
        "human_evidence": "Ignition/broadcast predictions partially challenged in 2025 Cogitate; still a live competitor.",
        "competing": "Posterior sustained activity may matter more than PFC ignition.",
        "in_genesis": "implemented",
        "role": "Workspace summary of leaders feeds back as weak global drive each step.",
    },
    {
        "id": "endogenous_generation",
        "name": "Endogenous / internally generated activity",
        "hypothesis": "Experience can continue without external input (dreaming / stimulus-independent).",
        "human_evidence": "Dreaming with low external coupling; ketamine dreams while unresponsive.",
        "competing": "Internally generated noise ≠ structured experience.",
        "in_genesis": "implemented",
        "role": "Tick injects endogenous drive from slow/h/recent when no sensory port.",
    },
    {
        "id": "higher_order_self",
        "name": "Higher-order / self-state representation",
        "hypothesis": "System represents aspects of its own activity (HOT / metacognitive-adjacent).",
        "human_evidence": "Contested; included as competing computational indicator, not settled fact.",
        "competing": "May be report machinery, not experience itself.",
        "in_genesis": "implemented",
        "role": "Compressed self_state vector updated from activity and fed into regulate sector.",
    },
    {
        "id": "integration_differentiation",
        "name": "Integration + differentiation",
        "hypothesis": "Many distinct states that still causally interact (IIT-adjacent intuition, not Φ claim).",
        "human_evidence": "Loss of integration under anesthesia; 2025 test challenged key IIT connectivity predictions.",
        "competing": "Φ itself not computed here; we use cross-region interaction proxies only.",
        "in_genesis": "measured",
        "role": "Cross-region spike co-activity + repertoire size; fragmented regime should cut them.",
    },
    {
        "id": "biology_only",
        "name": "Biology-only (computational null)",
        "hypothesis": "Ordinary computation cannot host experience; needs un-reproducible biology.",
        "human_evidence": "Open; if true, all Genesis work fails as experience substrate.",
        "competing": "Computational functionalism.",
        "in_genesis": "untestable_here",
        "role": "Kept visible as unresolved scientific uncertainty — never marked implemented.",
    },
]


def _lz_complexity(bits: np.ndarray) -> float:
    """Normalized Lempel-Ziv complexity on a 1D binary string (PCI family cousin)."""
    s = "".join("1" if b else "0" for b in bits.astype(np.uint8).ravel())
    n = len(s)
    if n < 8:
        return 0.0
    i, k, l_ = 0, 1, 1
    c = 1
    while True:
        if s[i : i + k] == s[l_ : l_ + k]:
            k += 1
            if l_ + k > n:
                c += 1
                break
        else:
            i += 1
            if i == l_:
                c += 1
                l_ += k
                if l_ + 1 > n:
                    break
                i = 0
                k = 1
            else:
                k = 1
    # Rough normalization vs random binary of length n.
    return float(c) / max(1.0, n / np.log2(n))


def region_id(i: int, n: int) -> int:
    return int((i / max(n, 1)) * 8) % 8


def update_self_and_workspace(core: Any, spikes_idx: np.ndarray) -> None:
    """Causal bookkeeping that later steps read as drive — not decorative scores."""
    n = len(core.x)
    if n <= 0:
        return
    # Workspace: mean |activity| and spike mass per operational sector.
    ws = np.zeros(8, dtype=np.float32)
    spike_set = set(int(i) for i in spikes_idx.tolist()) if spikes_idx.size else set()
    for i in range(n):
        rid = region_id(i, n)
        ws[rid] += abs(float(core.x[i]))
        if i in spike_set:
            ws[rid] += 1.0
    ws /= max(n / 8.0, 1.0)
    core.workspace = 0.85 * getattr(core, "workspace", np.zeros(8, dtype=np.float32)) + 0.15 * ws

    # Higher-order self: 16 bins over the sheet (coarse self-model).
    bins = 16
    ss = np.zeros(bins, dtype=np.float32)
    for i in range(n):
        b = int((i / max(n, 1)) * bins) % bins
        ss[b] += abs(float(core.x[i])) + (0.5 if i in spike_set else 0.0)
    ss /= max(n / bins, 1.0)
    prev = getattr(core, "self_state", np.zeros(bins, dtype=np.float32))
    if prev.shape != ss.shape:
        prev = np.zeros_like(ss)
    core.self_state = 0.9 * prev + 0.1 * ss


def note_exogenous_sensory(core: Any, raw: np.ndarray) -> None:
    """Stamp sensory_trace from external drive — fuel for late reentrant echo (Step-3 candidate)."""
    n = len(core.x)
    st = getattr(core, "sensory_trace", None)
    if st is None or len(st) != n:
        st = np.zeros(n, dtype=np.float32)
    st = np.asarray(st, dtype=np.float32) * 0.94  # decay each step
    raw = np.asarray(raw, dtype=np.float32)
    if raw.shape[0] == n:
        mag = np.abs(raw)
        hit = mag > 0.4
        if np.any(hit):
            st[hit] = np.maximum(st[hit], mag[hit])
    core.sensory_trace = st


def mechanism_drive(core: Any, base_drive: np.ndarray) -> np.ndarray:
    """Fold workspace + self-state + endogenous + sensory reentry into the step drive."""
    n = len(core.x)
    drive = np.asarray(base_drive, dtype=np.float32).copy()
    if drive.shape[0] != n:
        drive = np.zeros(n, dtype=np.float32)
    regime = getattr(core, "regime", "awake") or "awake"

    # Always stamp / decay sensory trace from the exogenous component (before mixing).
    note_exogenous_sensory(core, drive)

    exo = float(np.mean(np.abs(drive))) if drive.size else 0.0
    core.exogenous_drive_ema = 0.95 * float(getattr(core, "exogenous_drive_ema", 0.0)) + 0.05 * exo

    # Endogenous: slow / recent / hysteresis — internal life without prompts.
    endo = (
        0.22 * np.asarray(core.slow, dtype=np.float32)
        + 0.18 * np.asarray(core.recent, dtype=np.float32)
        + 0.10 * np.asarray(core.h, dtype=np.float32)
    )
    if regime == "dream":
        endo_scale = 0.55
        drive *= 0.25  # disconnect from external a bit
    elif regime == "anesthesia":
        endo_scale = 0.02
        drive *= 0.15
    elif regime == "feedforward":
        endo_scale = 0.0
    else:
        endo_scale = 0.22 if exo < 0.02 else 0.08

    if endo_scale > 0:
        inj = endo_scale * endo
        drive = drive + inj
        core.endogenous_drive_ema = 0.9 * float(getattr(core, "endogenous_drive_ema", 0.0)) + 0.1 * float(
            np.mean(np.abs(inj))
        )
    else:
        # Decay endogenous mark when regime suppresses internal generation.
        core.endogenous_drive_ema = 0.85 * float(getattr(core, "endogenous_drive_ema", 0.0))

    # Late sensory reentry (Step-3 causal candidate): content-tagged trace echoes back
    # into the same units when recurrence is allowed — killed in feedforward / anesthesia.
    if regime not in ("feedforward", "anesthesia"):
        st = getattr(core, "sensory_trace", None)
        if st is not None and len(st) == n:
            recent = np.asarray(core.recent, dtype=np.float32)
            # Reentry strength rises when the band recently fired (local recurrence proxy).
            echo = 0.55 * st * (0.35 + 0.65 * np.clip(recent, 0, 1))
            # Light same-sector bleed (horizontal recurrence within sense).
            if float(np.max(st)) > 0.05:
                sense = [i for i in range(n) if region_id(i, n) == 1]
                if sense:
                    bleed = 0.08 * float(np.mean(st[np.asarray(sense, dtype=np.int64)]))
                    drive[np.asarray(sense, dtype=np.int64)] += bleed
            drive = drive + echo

    # Global availability: broadcast workspace to all units (weak).
    if regime not in ("feedforward", "fragmented", "anesthesia"):
        ws = getattr(core, "workspace", None)
        if ws is not None and len(ws) == 8:
            for i in range(n):
                drive[i] += 0.12 * float(ws[region_id(i, n)])

    # Higher-order: self_state feeds regulate sector (+ light global).
    if regime not in ("feedforward", "anesthesia"):
        ss = getattr(core, "self_state", None)
        if ss is not None and len(ss):
            reg = [i for i in range(n) if region_id(i, n) == 7]
            if reg:
                g = float(np.mean(ss))
                drive[np.asarray(reg, dtype=np.int64)] += 0.18 * g
                # faint global metacognitive bias
                drive += 0.03 * g

    return np.clip(drive, -1.8, 1.8).astype(np.float32)


def apply_regime_post_spike(core: Any, spikes_idx: np.ndarray) -> None:
    """Regime-specific causal interventions after spikes fire."""
    regime = getattr(core, "regime", "awake") or "awake"
    if regime == "anesthesia":
        # OFF-period proxy: after any spike, deep silence + raised thresh (breaks cascades).
        if spikes_idx.size:
            core.slow[spikes_idx] = np.minimum(1.5, core.slow[spikes_idx] + 0.55)
            core.thresh[spikes_idx] = np.minimum(1.6, core.thresh[spikes_idx] + 0.14)
            core.v[spikes_idx] = np.minimum(core.v[spikes_idx], -0.55)
            core.refract[spikes_idx] = np.maximum(core.refract[spikes_idx], 8)
        # Global damp: push everyone toward OFF-ish slow.
        core.slow *= 1.02
        core.slow = np.minimum(core.slow, 1.5)
    elif regime == "dream" and spikes_idx.size:
        # Keep activity roaming: slightly lower thresh on recent emitters.
        core.thresh[spikes_idx] = np.maximum(0.35, core.thresh[spikes_idx] - 0.02)
        core.slow[spikes_idx] *= 0.92


def filter_synaptic_posts(core: Any, pre: int, posts: np.ndarray) -> np.ndarray:
    """Fragmented regime: block cross-region causal delivery."""
    if getattr(core, "regime", "awake") != "fragmented":
        return posts
    n = len(core.x)
    rid = region_id(pre, n)
    keep = [int(p) for p in posts if region_id(int(p), n) == rid]
    return np.asarray(keep, dtype=np.int64)


def recurrent_scale(core: Any) -> float:
    """Feedforward regime kills recurrent weight contribution."""
    if getattr(core, "regime", "awake") == "feedforward":
        return 0.0
    if getattr(core, "regime", "awake") == "anesthesia":
        return 0.12
    return 1.0


def measure_dynamics_fast(core: Any) -> dict[str, Any]:
    """Cheap live fields — safe under /state lock."""
    n = len(core.x)
    spikes = list(getattr(core, "prev_spikes", []) or [])
    # Sector stats on a stride sample (O(n/8) not full PCI).
    sector = np.zeros(8, dtype=np.float64)
    stride = max(1, n // 768)
    for i in range(0, n, stride):
        sector[region_id(i, n)] += abs(float(core.x[i]))
    p = sector / max(sector.sum(), 1e-9)
    differentiation = float(-np.sum(p * np.log(p + 1e-12)) / np.log(8))
    g = float(np.mean(np.abs(core.x[::stride]))) if n else 0.0
    integration = float(np.clip(1.0 - np.std(p), 0, 1))
    endo = float(getattr(core, "endogenous_drive_ema", 0.0))
    exo = float(getattr(core, "exogenous_drive_ema", 0.0))
    endo_ratio = endo / max(endo + exo, 1e-6)
    ss = getattr(core, "self_state", None)
    self_energy = float(np.mean(np.abs(ss))) if ss is not None and len(ss) else 0.0
    ws = getattr(core, "workspace", None)
    workspace_energy = float(np.mean(np.abs(ws))) if ws is not None and len(ws) else 0.0
    return dict(
        regime=getattr(core, "regime", "awake"),
        n=n,
        spikes_last=len(spikes),
        mean_fire=float(np.mean(core.fire_hz)) if len(core.fire_hz) else 0.0,
        differentiation=round(differentiation, 4),
        integration_proxy=round(integration, 4),
        endogenous_ratio=round(endo_ratio, 4),
        endogenous_level=round(endo, 4),
        self_state_energy=round(self_energy, 4),
        workspace_energy=round(workspace_energy, 4),
        lz_complexity=None,
        pci_lite=dict(value=None, spread=None, steps=0, pending=True),
        note="Fast path. PCI-lite refreshes periodically. Not a consciousness score.",
    )


def measure_dynamics(core: Any, pci_steps: int = 8) -> dict[str, Any]:
    """Independent measurements — never used as a training target inside tick."""
    live = measure_dynamics_fast(core)
    fire = np.asarray(core.fire_hz, dtype=np.float64)
    bits = (fire > max(float(fire.mean()), 1e-4)).astype(np.uint8)
    if bits.size > 2048:
        bits = bits[:: max(1, bits.size // 2048)]
    live["lz_complexity"] = round(_lz_complexity(bits), 4)
    live["pci_lite"] = pci_lite(core, steps=pci_steps)
    live["note"] = "Measures track mechanism hypotheses. They do not establish subjective experience."
    return live


def pci_lite(core: Any, steps: int = 8, pulse: int = 48) -> dict[str, Any]:
    """Pulse-response raster and spread on a detached copy of activity state."""
    from .visual_feedback import fork_for_probe

    n = len(core.x)
    if n < 32:
        return dict(value=0.0, spread=0.0, steps=0)
    core = fork_for_probe(core)
    rng = copy.deepcopy(core.rng)
    targets = rng.choice(n, size=min(pulse, n), replace=False)
    drive = np.zeros(n, dtype=np.float32)
    drive[targets] = 1.35

    raster = []
    touched = set(int(i) for i in targets)
    # Freeze plasticity during probe.
    for _ in range(max(2, steps)):
        core.core_step(drive, adapt=False, record_history=False)
        drive *= 0.35
        sp = list(core.prev_spikes or [])
        raster.append(sp)
        touched.update(sp)

    flat = np.zeros((len(raster), min(n, 512)), dtype=np.uint8)
    stride = max(1, n // flat.shape[1])
    for t, sp in enumerate(raster):
        for i in sp:
            j = int(i) // stride
            if j < flat.shape[1]:
                flat[t, j] = 1
    value = _lz_complexity(flat.ravel())
    spread = float(len(touched)) / float(n)

    return dict(value=round(float(value), 4), spread=round(spread, 4), steps=len(raster), pulse=int(len(targets)))


def mechanism_lab_report(core: Any, *, deep: bool = False) -> dict[str, Any]:
    """UI / API payload — Mechanism Lab, not SE checklist.

    /state stays cheap (no PCI under the lock). Deep/PCI only when explicitly requested
    (controlled experiment). Last experiment PCI values are surfaced if present.
    """
    live = measure_dynamics_fast(core)
    cached = getattr(core, "_mech_live_cache", None) or {}
    if deep:
        live = measure_dynamics(core, pci_steps=6)
        core._mech_live_cache = live
        cached = live
    elif cached.get("pci_lite") and (cached.get("pci_lite") or {}).get("value") is not None:
        live["pci_lite"] = cached["pci_lite"]
        live["lz_complexity"] = cached.get("lz_complexity", live.get("lz_complexity"))
    # Stash cheap fields for next time.
    core._mech_live_cache = {**cached, **{k: live[k] for k in live if k != "pci_lite"}, "pci_lite": live.get("pci_lite") or cached.get("pci_lite")}
    catalog = []
    for m in MECHANISM_CATALOG:
        row = dict(m)
        # Live binding
        if m["id"] == "recurrent_processing":
            row["live"] = dict(recurrent_scale=recurrent_scale(core), regime=live["regime"])
        elif m["id"] == "causal_complexity":
            row["live"] = dict(pci_lite=live["pci_lite"], lz=live["lz_complexity"])
        elif m["id"] == "bistability_off":
            row["live"] = dict(mean_slow=float(np.mean(core.slow)), regime=live["regime"])
        elif m["id"] == "global_availability":
            row["live"] = dict(workspace_energy=live["workspace_energy"])
        elif m["id"] == "endogenous_generation":
            row["live"] = dict(endogenous_ratio=live["endogenous_ratio"])
        elif m["id"] == "higher_order_self":
            row["live"] = dict(self_state_energy=live["self_state_energy"])
        elif m["id"] == "integration_differentiation":
            row["live"] = dict(
                integration_proxy=live["integration_proxy"],
                differentiation=live["differentiation"],
            )
        else:
            row["live"] = dict(status="untestable_in_silico")
        catalog.append(row)

    exps = list(getattr(core, "mechanism_experiments", []) or [])[-12:]
    try:
        from .red_probe import step3_status

        step3 = step3_status(core)
    except Exception:
        step3 = dict(lab="step3_red_probe_v1", plain="Step 3 unavailable.", claim="no_consciousness_claim")
    return dict(
        lab="mechanism_lab_v1",
        objective=(
            "Identify, reproduce, and independently validate causal mechanisms associated with "
            "subjective experience. Engineering pass ≠ consciousness."
        ),
        claim="no_consciousness_claim",
        verified_subjective_experience=False,
        catalog=catalog,
        live=live,
        experiments=exps,
        step3=step3,
        uncertainties=[
            "No verified recipe for artificial subjective experience exists.",
            "2025 Cogitate Nature test challenged key IIT and GNWT predictions.",
            "PCI-like metrics track mechanism hypotheses, not proven qualia.",
            "Biology-only null remains open.",
            "Allen et al. 2020 challenges a clean feedforward=unconscious / recurrent=conscious split.",
        ],
        regimes_supported=["awake", "dream", "anesthesia", "fragmented", "feedforward"],
        plain=(
            f"Mechanism Lab · regime={live['regime']} · PCI-lite={live['pci_lite'].get('value')} · "
            f"endo_ratio={live['endogenous_ratio']} · "
            "No claim that Genesis is conscious."
        ),
    )


def snapshot_arrays(core: Any) -> dict[str, Any]:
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
        "born",
        "workspace",
        "self_state",
        "sensory_trace",
    )
    out = {}
    for k in keys:
        v = getattr(core, k, None)
        if v is None:
            continue
        out[k] = np.array(v, copy=True)
    out["prev_spikes"] = list(core.prev_spikes or [])
    out["steps"] = int(core.steps)
    out["session_steps"] = int(core.session_steps)
    out["regime"] = getattr(core, "regime", "awake")
    out["bookkeeping"] = {
        name: copy.copy(getattr(core, name))
        for name in (
            "energy_total", "spike_total", "synapse_total", "last_spikes",
            "last_active", "last_synapses", "last_energy", "last_dense_ops",
            "last_sparse_ops", "energy_window", "leaders", "window",
            "endogenous_drive_ema", "exogenous_drive_ema",
        )
    }
    return out


def restore_arrays(core: Any, snap: dict[str, Any]) -> None:
    for k, v in snap.items():
        if k in ("prev_spikes", "steps", "session_steps", "regime", "bookkeeping"):
            continue
        setattr(core, k, np.array(v, copy=True))
    core.prev_spikes = list(snap.get("prev_spikes") or [])
    core.steps = int(snap["steps"])
    core.session_steps = int(snap["session_steps"])
    core.regime = snap.get("regime", "awake")
    for name, value in snap["bookkeeping"].items():
        setattr(core, name, copy.copy(value))
    # Ensure sensory_trace exists after restore of older snapshots.
    n = len(core.x)
    st = getattr(core, "sensory_trace", None)
    if st is None or len(st) != n:
        core.sensory_trace = np.zeros(n, dtype=np.float32)


def run_controlled_experiment(core: Any, settle: int = 24, pci_steps: int = 8) -> dict[str, Any]:
    """Same network, comparable capacity, different regimes + controls.

    Predictions (preregistered before mutate):
      - awake PCI-lite > anesthesia PCI-lite
      - awake PCI-lite > feedforward PCI-lite
      - fragmented integration_proxy < awake
      - dream endogenous_ratio > awake
    Never optimizes these as rewards in tick.
    """
    predictions = {
        "awake_pci_gt_anesthesia": "PCI-lite(awake) > PCI-lite(anesthesia)",
        "awake_pci_gt_feedforward": "PCI-lite(awake) > PCI-lite(feedforward)",
        "fragmented_less_integrated": "integration_proxy(fragmented) < integration_proxy(awake)",
        "dream_more_endogenous": "endogenous_level(dream) > endogenous_level(awake)",
    }
    base = snapshot_arrays(core)
    regimes = ["awake", "dream", "anesthesia", "fragmented", "feedforward"]
    results: dict[str, Any] = {}
    try:
        for reg in regimes:
            restore_arrays(core, base)
            core.regime = reg
            for _ in range(settle):
                # No external drive — endogenous / recurrent regimes must stand alone.
                core.core_step(None, adapt=True)
            # Extra anesthesia settling so OFF-periods accumulate before PCI probe.
            if reg == "anesthesia":
                for _ in range(settle):
                    core.core_step(None, adapt=True)
            results[reg] = measure_dynamics(core, pci_steps=pci_steps)
    finally:
        restore_arrays(core, base)
        core.regime = base.get("regime", "awake")

    def pci_val(r: str) -> float:
        return float(((results.get(r) or {}).get("pci_lite") or {}).get("value") or 0.0)

    outcomes = {
        "awake_pci_gt_anesthesia": pci_val("awake") > pci_val("anesthesia"),
        "awake_pci_gt_feedforward": pci_val("awake") > pci_val("feedforward"),
        "fragmented_less_integrated": float(results["fragmented"]["integration_proxy"])
        < float(results["awake"]["integration_proxy"]),
        "dream_more_endogenous": float(results["dream"].get("endogenous_level") or 0)
        > float(results["awake"].get("endogenous_level") or 0),
    }
    report = dict(
        t=time.time(),
        step=int(core.steps),
        n=int(len(core.x)),
        predictions=predictions,
        outcomes=outcomes,
        pass_count=int(sum(1 for v in outcomes.values() if v)),
        total=len(outcomes),
        results=results,
        interpretation=(
            "Passed predictions support that regime interventions change causal dynamics "
            "in the expected direction. This is mechanism evidence, not proof of experience."
        ),
        claim="no_consciousness_claim",
    )
    hist = list(getattr(core, "mechanism_experiments", []) or [])
    hist.append(
        dict(
            t=report["t"],
            step=report["step"],
            pass_count=report["pass_count"],
            total=report["total"],
            outcomes=outcomes,
        )
    )
    core.mechanism_experiments = hist[-24:]
    return report
