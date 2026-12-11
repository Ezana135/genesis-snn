# Architecture research notes (mission decisions)

## Compared lineages

1. **Lab ALife feeling-candidate track** (`Desktop/Lab/project-genesis`): digital evolution with food/poison worlds and behavioral markers. Preserved untouched. Useful for valence-candidate research; not the interactive developmental individual requested here.
2. **Genesis development v2 zip**: recurrent core + separate numeric learner + browser UI. Recovered and frozen. Strongest available integrated baseline.
3. Historical packages (`internal_dynamics`, metaplasticity/task_free/interactive zips): **not found on disk**; capabilities reconstructed from v2 artifacts and revalidated.

## Primary references used

- Lazar, Pipa & Triesch (2009), SORN — local plasticity + homeostasis in recurrent nets.
- Oudeyer, Kaplan & Hafner (2007), Intrinsic Motivation / IAC — learning-progress curiosity.
- Abraham / metaplasticity literature — plasticity of plasticity as history-dependent thresholds (used as design motivation for rate/mixture adaptation, not as a claim of biological fidelity).

## Decision

Continue the v2 recurrent individual rather than the ALife population simulator, because the mission requires one persistent communicating being with endogenous activity. Close v2’s largest causal gap (decorative core↔learner coupling) by attention-gated acquisition, core sensory drive, IAC-style modes, and family-level operator-bank transfer — without unrestricted code rewriting.
