# Genesis audit and gap map (2026-12-09)

## Recovered material

| Source | Location | Status |
|--------|----------|--------|
| `genesis_development_v2.zip` | Downloads (3 identical copies) | Recovered, frozen under `archive/genesis_development_v2_frozen_2026-12-09/` |
| Ancestral seed import | `ancestral.npz` (seed-20 metaplasticity lineage) | Preserved as `checkpoints/ancestral_seed_import.npz` |
| Lab ALife / feeling-candidate track | `/Users/ezanakavuma/Desktop/Lab/project-genesis` | Preserved untouched; separate survival/evolution research line |
| Historical packages (`internal_dynamics.py`, `genesis_experiments.zip`, `genesis_reflection.zip`, `genesis_task_free.zip`, `genesis_potential.zip`, `genesis_metaplasticity.zip`, `genesis_interactive.zip`) | Not found on disk | Unavailable for direct revalidation; capabilities reconstructed from v2 README + verification artifacts |

## Source freeze

See `archive/SOURCE_FREEZE_SHA256.txt` and `archive/FROZEN_AT_UTC.txt`.

## Claimed historical capabilities (require revalidation)

- Autonomous recurrent activity without prompts
- Activity-driven connection plasticity and influence redistribution
- Sustained bounded runs; growth 64→128
- Ten numerical relations with composition
- Persistence across restarts

## Known historical failures / admitted limits in v2

1. Learning engine is separate from the recurrent core (core is perturbed by observations; knowledge lives in `Relation` objects).
2. Growth rule, feature families, and curiosity score are imposed.
3. Learning-rate / rule-mixture adaptation is not invention of new learning mechanisms.
4. Synthetic named ports only; no open-world transfer.
5. Browser rendering and Ollama inference were unverified in the prior environment.
6. Frozen networks historically sometimes outperformed adaptive ones (older lineages).

## Requirement gap map (A–J)

| Req | v2 status | Largest missing causal piece |
|-----|-----------|------------------------------|
| A Existence | Partial | Need controls vs random/playback |
| B Internal transformation | Partial | Need intervention proving A changes alter later learning |
| C Attention | Proxy influence only | History-dependent attention must gate learning, not only plots |
| D Potential | Growth exists | Need capacity benefit vs fixed-size control |
| E Curiosity | Fixed score | Need learning-progress modes: explore / revisit / internal |
| F Experience/learning | Separate learner | Must couple core state causally into acquisition and inference |
| G Learning-to-learn | Rate/mixture only | Bounded recombination of primitives + transfer to new families |
| H Understanding | Numeric composition | Add incomplete-understanding, counterfactual, multi-family transfer |
| I Continuity | Save/reload works | Versioned checkpoints + budgets |
| J Communication | Regex + optional Ollama | Verify LLM does not answer; browser E2E |

## Architecture decision (this mission)

Retain the v2 recurrent core + ancestral seed (continuity with prior developmental lineage). Replace the decorative core↔learner coupling with:

1. Core-gated observation updates and core-conditioned prediction.
2. IAC-style learning-progress curiosity with explore / revisit / internal modes.
3. Bounded operator-bank recombination as the inspectable learning-to-learn substrate (no executable self-rewriting).
4. Explicit causal ablation tests in acceptance verification.

Subjective experience remains scientifically unestablished; engineering seeks credible candidate mechanisms and honest evidence ledgers only.
