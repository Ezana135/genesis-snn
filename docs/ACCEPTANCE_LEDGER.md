# Genesis acceptance ledger (2026-12-09)

Source root: `/Users/ezanakavuma/Desktop/Lab/genesis`  
Frozen prior: `archive/genesis_development_v2_frozen_2026-12-09/`  
Verification artifact: `docs/verification.json`  
Python: 3.15.2 · NumPy via local `.venv`

Thresholds were fixed in `tests/verify_acceptance.py` before final evaluation.

| Requirement | Result | Evidence |
|-------------|--------|----------|
| A Existence | **PASS** | Task-free 3000-step run: units>64, leaders>8, observations=0; autonomous HTTP step growth without messages |
| B Internal transformation | **PASS (causal dynamics)** | Plastic change>0; zeroing developed A changes next state far more than sham noise (dynamics_ratio≈207). Honest note: early-frozen network can still match/beat adaptive on relation error |
| C Attention | **PASS (functional)** | Influence-based attention gates observation updates; influence leaders redistribute; UI/API expose influence |
| D Potential / growth | **PASS (bounded)** | Grown 104 vs fixed 64 units; hard-port error 0.075 vs 0.078; leaders 39 vs 37. Growth rule still imposed |
| E Curiosity | **PASS (functional)** | Modes external/revisit/internal all used; selection depends on coverage + learning progress + schedule after coverage |
| F Experience & learning | **PASS (coupled)** | Encounters update relations and perturb core; held-out median log error ≈0.009–0.012 across seeds 20/23/26 |
| G Learning how to learn | **PARTIAL PASS** | Family-A operator prior improves early transfer to held-out family C at 12-step budget (speedup≈1.01). Not invention of new algorithms |
| H Understanding | **PASS (narrow)** | Composition of force→acceleration, voltage/current→power, area→volume within tolerances; incomplete-understanding flag present. No open-world / human-level generality |
| I Continuity | **PASS** | Exact save/reload and deterministic 64-step continuation equality |
| J Communication | **PASS** | HTTP chat intents; unknown questions refused; observe write-path; LLM disabled still reasons from Genesis state; token enforcement 403 |

## Controls

| Control | Result |
|---------|--------|
| Frozen A (adapt=False) | Plastic matrix unchanged |
| Playback / generative | One core step changes state (not static replay) |
| Random / sham | Sham A noise alters trajectory less than ablating developed A |

## Browser / Ollama

| Check | Result |
|-------|--------|
| HTTP HTML + `/state` + `/message` | PASS in acceptance suite |
| Real browser UI (agent-browser / Chrome) | **PASS** — UI loaded; chat answered knowledge/infer/feel correctly; autonomous step growth observed; screenshot `docs/browser_e2e.png`; log `docs/browser_e2e.json` |
| Ollama | Server not running at verification time (`ollama list` failed to connect). Default regex interpreter verified without LLM |

## Scientific verdicts (separate)

See `docs/SCIENTIFIC_EVIDENCE_LEDGER.md`.
