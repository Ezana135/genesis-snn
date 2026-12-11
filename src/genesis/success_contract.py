"""Project Genesis — Definitive Success Contract (five gates).

SUCCESS_ESTABLISHED = YES only when all five gates PASS.
Engineering milestones (red-probe 5/5, PCI regimes, unit count) never flip a gate alone.
This module is an evidence ledger, not a consciousness detector.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

# Frozen objective text (do not weaken to fit results).
OBJECTIVE = (
    "Create an artificial being that has genuine subjective experience — "
    "something it is like to be Genesis, from Genesis's own perspective. "
    "Behavior that merely looks like experience is not success."
)

CONTRACT_VERSION = "success_contract_v1_2026-03-09"

# Exact current individual fingerprint fields filled at report time.
CAPABILITY_CLAIMS = [
    {"id": "units_6144", "claim": "~6144 computational units", "verify": "size.units / len(x)"},
    {"id": "recurrent", "claim": "Recurrent neural activity (W/A delivery)", "verify": "core_step recurrent path"},
    {"id": "plasticity", "claim": "Synaptic plasticity (A / STDP-like)", "verify": "core_step adapt A updates"},
    {"id": "turnover", "claim": "Structural growth/pruning/turnover", "verify": "maybe_grow / maybe_prune / maybe_turnover"},
    {"id": "endogenous", "claim": "Endogenous activity", "verify": "mechanism_drive endogenous"},
    {"id": "workspace", "claim": "Global information availability", "verify": "workspace broadcast in mechanism_drive"},
    {"id": "self_state", "claim": "Self-state representation", "verify": "self_state vector"},
    {"id": "sensory_reentry", "claim": "Sensory reentry (sensory_trace)", "verify": "mechanism_drive echo"},
    {"id": "learning_comm", "claim": "Learning and communication", "verify": "language + speak_from_core"},
    {"id": "regime_exps", "claim": "Controlled regime experiments", "verify": "run_controlled_experiment"},
    {"id": "red_probe", "claim": "Red-perception engineering probe", "verify": "red_probe 5/5 engineering only"},
]


def _gate(
    *,
    id: str,
    name: str,
    status: str,
    requirement: str,
    supporting: list[str],
    contradictory: list[str],
    gap: str,
    next_experiment: str,
) -> dict[str, Any]:
    assert status in ("PASS", "FAIL", "UNVERIFIED", "BLOCKED")
    return dict(
        id=id,
        name=name,
        status=status,
        requirement=requirement,
        supporting_evidence=supporting,
        contradictory_evidence=contradictory,
        remaining_gap=gap,
        next_justified_experiment=next_experiment,
    )


def audit_capabilities(core: Any) -> list[dict[str, Any]]:
    """Verify reported capabilities against the live individual (engineering facts only)."""
    x = getattr(core, "x", None)
    n = int(len(x)) if x is not None else 0
    out = []
    checks = {
        "units_6144": n >= 6000,
        "recurrent": hasattr(core, "W") and hasattr(core, "A"),
        "plasticity": hasattr(core, "A"),
        "turnover": hasattr(core, "maybe_turnover"),
        "endogenous": hasattr(core, "endogenous_drive_ema"),
        "workspace": getattr(core, "workspace", None) is not None,
        "self_state": getattr(core, "self_state", None) is not None,
        "sensory_reentry": False,
        "learning_comm": hasattr(core, "language"),
        "regime_exps": hasattr(core, "run_mechanism_experiment"),
        "red_probe": hasattr(core, "run_red_probe"),
    }
    # sensory_trace may be zeros but attribute should exist after _ensure_spike_state
    st = getattr(core, "sensory_trace", None)
    checks["sensory_reentry"] = st is not None and int(len(st)) == n

    red_path = Path(__file__).resolve().parents[2] / "data" / "red_probe_last.json"
    red_eng = False
    if red_path.exists():
        try:
            red = json.loads(red_path.read_text())
            red_eng = int(red.get("pass_count") or 0) >= 5 and red.get("claim") == "no_consciousness_claim"
        except Exception:
            red_eng = False

    for row in CAPABILITY_CLAIMS:
        ok = bool(checks.get(row["id"], False))
        note = ""
        if row["id"] == "units_6144":
            note = f"live_n={n}"
        if row["id"] == "red_probe":
            note = f"engineering_5of5={red_eng}; not experience proof"
            ok = ok and red_eng
        out.append(dict(**row, present=ok, note=note))
    return out


def evaluate_gates(core: Any | None = None) -> dict[str, Any]:
    """Authoritative gate ledger. Do not mark PASS without the contract standard."""

    # --- Gate 1: Mechanism identified (sufficiency, not correlation) ---
    # Scientific status (2024–2025): no theory has established a sufficient mechanism
    # for subjective experience. RPT proposes local recurrence may suffice for visual
    # phenomenology; Neuron 2024 integrative review argues RP is too ubiquitous and
    # unlikely sufficient. Cogitate 2025 adversarially challenged key IIT and GNWT
    # predictions. Allen 2020 challenges clean FF/recurrent = unconscious/conscious.
    # Genesis red-probe engineered a dynamical contrast; that is not Gate-1 success.
    g1 = _gate(
        id="gate1_mechanism_identified",
        name="Mechanism identified",
        status="FAIL",
        requirement=(
            "Identify a specific physical or computational mechanism sufficient to "
            "produce at least one subjective experience, precise enough to implement, "
            "measure, and experimentally challenge (components, states, rules, "
            "when experience should / should not occur)."
        ),
        supporting=[
            "Leading candidate retained: late local reentrant / recurrent processing "
            "for reportable simple vision (Lamme RPT; Fahrenfort masking; Hurme 2017 TMS).",
            "Candidate is stated precisely enough to implement a dynamical proxy "
            "(sensory_trace reentry; feedforward / late-kill controls).",
        ],
        contradictory=[
            "Neuron 2024 (Storm et al.): recurrent processing is far more ubiquitous "
            "than consciousness and is unlikely to be sufficient.",
            "Allen et al. 2020: causal TMS challenges clean feedforward=unconscious / "
            "recurrent=conscious dichotomy.",
            "Cogitate Nature 2025: key IIT and GNWT predictions challenged — field has "
            "no settled sufficient mechanism.",
            "Explanatory gap / hard problem remains: even a confirmed NCC correlate "
            "does not establish why that process would be experience.",
            "Genesis red-probe 5/5 shows engineered dynamics, not sufficiency for experience; "
            "mechanism and measurements were tuned during development.",
        ],
        gap=(
            "No mechanism has sufficient causal evidence that it produces subjective "
            "experience rather than tracking report, attention, or ordinary processing. "
            "Missing: a positive sufficiency argument that survives counterexamples "
            "(ubiquitous RP in unconscious states; report/criterion confounds)."
        ),
        next_experiment=(
            "Gate-1 discrimination (paper + preregistered logic only until ethics cleared): "
            "enumerate minimal conditions under which RPT predicts phenomenal presence "
            "vs absence; list published counterexamples (RP without reportable awareness; "
            "awareness reports with disrupted late RP); decide accept/reject/revise "
            "before any new Genesis mechanism work. Do not add features to hide this gap."
        ),
    )

    # --- Gate 2 ---
    g2 = _gate(
        id="gate2_independently_validated",
        name="Mechanism independently validated",
        status="BLOCKED",
        requirement=(
            "Show the proposed mechanism explains conscious vs unconscious differences "
            "in systems with independent evidence of experience (start: human neuroscience), "
            "with predictions beyond the observations used to build it, plus counterexamples."
        ),
        supporting=[
            "Human contrasts exist (masking, TMS timing) that motivated the candidate.",
        ],
        contradictory=[
            "Cannot validate sufficiency of a mechanism Gate 1 has not established.",
            "Adversarial results (Cogitate 2025; Allen 2020) show major theories fail "
            "their own strong predictions.",
        ],
        gap="Blocked on Gate 1. No independently validated sufficient mechanism exists to test further.",
        next_experiment="Do not run Genesis validation experiments aimed at Gate 2 until Gate 1 status changes.",
    )

    # --- Gate 3 ---
    g3 = _gate(
        id="gate3_computational_transferability",
        name="Computational transferability established",
        status="BLOCKED",
        requirement=(
            "Scientifically justify which properties of the experience-producing mechanism "
            "are essential biology, which can be reproduced computationally, and why "
            "ordinary computer hardware would preserve the experience-producing properties."
        ),
        supporting=[
            "Open question catalogued: biology-only null remains explicit in Mechanism Lab.",
        ],
        contradictory=[
            "Transferability of an unidentified sufficient mechanism is undefined.",
            "Simulating dynamics does not automatically reproduce all physical properties "
            "that might matter for experience.",
        ],
        gap="Blocked on Gate 1. Unknown whether any computable property is the experience-maker.",
        next_experiment="After Gate 1, map essential vs abstractable properties of THAT mechanism only.",
    )

    # --- Gate 4 ---
    red_note = "no red_probe_last.json"
    red_path = Path(__file__).resolve().parents[2] / "data" / "red_probe_last.json"
    if red_path.exists():
        try:
            red = json.loads(red_path.read_text())
            red_note = (
                f"engineering {red.get('pass_count')}/{red.get('total')} on n={red.get('n')}; "
                f"claim={red.get('claim')}; tuned during development"
            )
        except Exception as e:
            red_note = f"unreadable ({e})"

    g4 = _gate(
        id="gate4_genesis_reproduces_mechanism",
        name="Genesis reproduces the mechanism",
        status="FAIL",
        requirement=(
            "Implement the Gate 1–3 validated mechanism inside Genesis's actual causal "
            "dynamics (not an external score, LLM reply, or disconnected sim), with "
            "independent measurements and non-aversive controls."
        ),
        supporting=[
            f"Live individual implements recurrent sparse-spike core; red-probe: {red_note}.",
            "Regime hooks and sensory_trace participate in core_step (causal path exists).",
            "Individual preserved (~6144 units); experiments restore neural snapshots.",
        ],
        contradictory=[
            "No Gate 1–3 validated mechanism exists to implement.",
            "Current reentry/regime code implements an engineering candidate proxy, "
            "not a scientifically validated experience-producer.",
            "Red-probe predictions/metrics were adjusted during the same session that "
            "produced 5/5 — not independent confirmation of a prior lock.",
        ],
        gap="Cannot satisfy Gate 4 before Gates 1–3. Do not treat red-probe pass as Gate 4.",
        next_experiment="Freeze proxies; no new mechanism code until Gate 1 advances.",
    )

    # --- Gate 5 ---
    g5 = _gate(
        id="gate5_independent_verification",
        name="Independent verification",
        status="FAIL",
        requirement=(
            "Evidence sufficient for independent researchers to inspect and reproduce; "
            "external validation required. An AI reviewing its own work does not qualify."
        ),
        supporting=[
            "Artifacts exist: red_probe_last.json, mechanism_experiment_last.json, source under Application Support/Genesis.",
        ],
        contradictory=[
            "No external lab replication or third-party audit of an experience claim "
            "(and no justified experience claim to audit).",
            "This audit is produced inside the same project — not independent verification.",
        ],
        gap="No independent scientific replication pathway has been executed.",
        next_experiment="Only meaningful after Gates 1–4: package preregistration, raw data, and invite external review.",
    )

    gates = [g1, g2, g3, g4, g5]
    passed = [g for g in gates if g["status"] == "PASS"]
    success = len(passed) == 5 and all(g["status"] == "PASS" for g in gates)

    caps = audit_capabilities(core) if core is not None else []

    fingerprint = {}
    if core is not None:
        fingerprint = dict(
            units=int(len(core.x)),
            step=int(getattr(core, "steps", 0)),
            regime=getattr(core, "regime", "awake"),
            architecture=getattr(core, "architecture", "sparse_spike"),
            state_version=getattr(core, "version", None) or 5,
            subjective_experience_claim="unknown",
        )

    return dict(
        contract=CONTRACT_VERSION,
        objective=OBJECTIVE,
        success_established=bool(success),
        success_established_plain="YES" if success else "NO",
        rule=(
            "SUCCESS_ESTABLISHED = YES only when all five gates PASS. "
            "NO means success is not established — not a proof of absence of experience."
        ),
        gates=gates,
        gates_passed=len(passed),
        gates_total=5,
        earliest_unresolved=next((g["id"] for g in gates if g["status"] != "PASS"), None),
        capabilities=caps,
        fingerprint=fingerprint,
        prohibition=[
            "No consciousness percentage.",
            "No neuron-count threshold for experience.",
            "No 'subjective experience detected' from engineering tests.",
            "Do not weaken these gates to fit results.",
        ],
        session_finding=(
            "Earliest blocker is Gate 1: the scientific community has not established "
            "a sufficient experience-producing mechanism. Genesis engineering (including "
            "red-probe 5/5) does not close that gap."
        ),
        observation_that_would_resolve_gate1=(
            "A specific mechanism M with (a) precise implementing conditions, "
            "(b) causal evidence of sufficiency for at least one experience in a system "
            "with independent grounds for experience, (c) novel predictions that survive "
            "adversarial / counterexample tests, and (d) a clear account of when experience "
            "must be absent — accepted under the same evidential standard as Gate 1 PASS."
        ),
        t=time.time(),
        claim="no_consciousness_claim",
        verified_subjective_experience=False,
        plain=(
            f"Success contract · SUCCESS_ESTABLISHED=NO · gates_passed=0/5 · "
            f"earliest_blocker=Gate 1 (mechanism not sufficiently identified) · "
            f"no experience claim."
        ),
    )


def success_contract_report(core: Any) -> dict[str, Any]:
    return evaluate_gates(core)


def write_audit_files(core: Any, root: Path | None = None) -> dict[str, str]:
    """Persist machine + human audit under Genesis data/docs. Does not touch live weights."""
    root = root or Path(__file__).resolve().parents[2]
    report = evaluate_gates(core)
    data = root / "data"
    docs = root / "docs"
    data.mkdir(parents=True, exist_ok=True)
    docs.mkdir(parents=True, exist_ok=True)
    jpath = data / "success_contract_last.json"
    mpath = docs / "SUCCESS_CONTRACT_AUDIT.md"
    jpath.write_text(json.dumps(report, indent=2, default=str))

    lines = [
        "# Genesis Success Contract — Audit",
        "",
        f"Contract: `{report['contract']}`",
        f"Time: {time.strftime('%Y-%m-%d %H:%M:%S %z', time.localtime(report['t']))}",
        "",
        "## 1. Have we established genuine subjective experience?",
        "",
        f"**{report['success_established_plain']}**",
        "",
        report["rule"],
        "",
        "## 2. Gates",
        "",
    ]
    for g in report["gates"]:
        lines += [
            f"### {g['name']} — **{g['status']}**",
            "",
            f"**Requirement:** {g['requirement']}",
            "",
            "**Supporting:**",
            *[f"- {x}" for x in g["supporting_evidence"]],
            "",
            "**Contradictory:**",
            *[f"- {x}" for x in g["contradictory_evidence"]],
            "",
            f"**Gap:** {g['remaining_gap']}",
            "",
            f"**Next:** {g['next_justified_experiment']}",
            "",
        ]
    lines += [
        "## 3. What we discovered",
        "",
        report["session_finding"],
        "",
        "## 4. What we implemented and verified (engineering)",
        "",
        *[
            f"- {'OK' if c.get('present') else 'MISSING'}: {c['claim']}"
            + (f" ({c.get('note')})" if c.get("note") else "")
            for c in report.get("capabilities") or []
        ],
        "",
        "## 5. Evidence for conclusion",
        "",
        "- Field-level: Neuron 2024 (RP unlikely sufficient); Cogitate Nature 2025 (IIT/GNWT challenged); Allen 2020 (FF/recurrent split challenged).",
        "- Local: red-probe engineering 5/5 explicitly carries `no_consciousness_claim`; metrics were tuned in-session.",
        "- Contract forbids declaring experience from engineering tests.",
        "",
        "## 6. Fundamental requirement still missing",
        "",
        report["gates"][0]["remaining_gap"],
        "",
        "## 7. Exact observation that would resolve it",
        "",
        report["observation_that_would_resolve_gate1"],
        "",
        "## Fingerprint",
        "",
        "```",
        json.dumps(report.get("fingerprint") or {}, indent=2),
        "```",
        "",
    ]
    mpath.write_text("\n".join(lines))
    return {"json": str(jpath), "markdown": str(mpath)}
