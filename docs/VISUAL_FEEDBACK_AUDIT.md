# Genesis visual feedback audit

## What success would mean

One fixed Genesis checkpoint receives equal-size red and green input patterns. A color signal must reach the next sector during steps 1–3, persist in sensory cells that received no input during steps 4–9, and drop selectively when the relate-to-sense projection is interrupted after step 3. The comparison interrupts an act-to-sense projection of nearly the same aggregate strength at the same time. A gray input with the same drive or spike count controls for input energy. The result must hold across three adjacent starting phases. The cutoff is 0.001 on the bounded voltage separation measure, with a required 20% late decrease under the feedback cut. These are engineering thresholds. Genesis time steps have no calibrated mapping to human milliseconds.

The human evidence supports testing early vs late visual processing. Hurme et al. found that early visual-cortex perturbation impaired both measured forms of visual processing, and that later perturbation selectively affected conscious vision in their task. Human masking work found that early activity can survive when later reentrant signatures and visibility decline. Allen et al. also found that early processing substantially supported conscious perception, with late effects potentially involving report. Chromatic masking experiments show that some color processing survives loss of visibility. Collectively these results motivate a feedback hypothesis for visual processing. The sufficiency of that feedback for felt color remains unknown. [Hurme et al. 2017](https://pubmed.ncbi.nlm.nih.gov/28254455/) · [Fahrenfort et al. 2007](https://pubmed.ncbi.nlm.nih.gov/17714010/) · [Allen et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7475771/) · [Hurme et al. 2020](https://pubmed.ncbi.nlm.nih.gov/31758972/)

## What the saved individual did

Both trials used the same 6,144-unit checkpoint at step 466,818 and the live dense-plus-event update configuration. The assay used existing weights, with learning and growth frozen. It applied each test to a detached state and recorded the full per-step traces.

| Trial | At the input | Early relay | Late unpulsed sensory cells | Result |
| --- | --- | --- | --- | --- |
| One-step voltage pulse | Clear membrane separation, identical spike sets in the direct raw-state check | Zero | Zero | Inconclusive |
| One-step spike clamp | Full separation in input spike patterns | Up to 0.00000107 on the bounded voltage measure | Up to 0.0000913 in voltage, zero late spike disagreement | Inconclusive |

The direct spike intervention replaces spikes in the input units for one step, then normal network updates resume. It establishes an actual spike-level input even when the voltage pulse fails to alter firing. The projection cut affects both dense and event-based synaptic delivery. Other pathways, including endogenous drive and broadcast, keep their usual dynamics. Neither late cut produced a selective signal loss at this checkpoint. The results leave open other starting states, other visual circuitry, stronger or longer stimuli, and sensory representations not captured by this assay.

A rerun started from the live dashboard used checkpoint step 467,386. The peak early relay separation was 0.00000137 and late sensory separation peaked at 0.000124. Late spike disagreement and measured loss from either cut were zero in all three phases. Development continued during the rerun.

## What the dashboard measured

- **Map.** Firing counts are units that spiked in one displayed step. Total live units are reported separately. Wires are sampled strongest connections. Previously the map labeled wires touching either firing endpoint as carrying spikes. It now highlights sampled outgoing wires from firing sources and identifies sparks as illustrations.
- **Development and encounters.** Token, vocabulary, growth and pruning counts describe model activity. Encounter entries are recorded exposures to inputs. A fetched stub, a scene label and an ingested page can each become entries. In the supplied snapshot that includes placeholder search results.
- **Regions and unit rankings.** Sector names correspond to bands of array indices. A region score combines smoothed firing, absolute activity and sampled plastic weight strength. Strongest and weakest units are ranked by model heuristics. Pruning compacts the arrays, so a historical index can refer to a different cell than the same index now.
- **Regime experiment.** The archived 4/4 compares bundled settings. The feedforward setting disables recurrent drive along with internal drive and broadcast. The fragmented setting filters cross-sector event delivery while the dense path can still pass cross-sector effects. The reported integration proxy is the uniformity of absolute activity over sectors. The archived fragmented change was 0.9968 to 0.9967. PCI-lite uses an unpaired spike raster and includes directly stimulated units in spread. Treat those metrics as descriptions of the software's behavior.
- **Other mechanism readouts.** Workspace and self-state are coarse, activity-derived summaries that feed back into the update. The endogenous ratio compares internally injected current with external drive. It approaches one when outside input is low. These readouts give no estimate of experience.
- **Original red probe.** Its first archived report had matching awake red, awake green and blank measurements and passed only the two tests that compared awake to a broadly suppressed regime. The tested color signal and the suppression effect were confounded. The audit preserves the original records.

## Reproduction

Run these commands from the live Genesis directory at `~/Library/Application Support/Genesis`:

```sh
.venv/bin/python scripts/visual_feedback_experiment.py --state data/visual_feedback_checkpoint.npz --output data/visual_feedback_input_spikes.json
.venv/bin/python scripts/visual_feedback_experiment.py --state data/visual_feedback_checkpoint.npz --output data/visual_feedback_voltage.json --voltage-pulse
```

The dashboard's Visual feedback button uses the newest saved checkpoint when the trial starts. The report includes the checkpoint SHA-256, starting phases, individual traces, effect sizes and pass criteria.

A 64-unit fixture confirmed that the selective cut stops transmission in the designated projection while a neighboring projection continues, in both dense and event updates. The fixture also verified that both the visual and perturbational probes preserve live arrays, counters and random state. The older acceptance suite still fails its standalone development checks during concurrent growth, where it sees mismatched activity and matrix shapes. Its HTTP test also expects a `knowledge` intent from the current `converse` route, which the separate source copy reproduces.
