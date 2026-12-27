# How much signal can a geophysical agent lose before its answer changes?

Proposed experiment for Repère P3.3 and P3.5 · 27 December 2026 · Design only

The perturbation levels below are Repère proposals. The parent projects supply the data and reference methods. Only the input inventory and rendering checks have been completed for this study.

**Primary question.** For an unchanged earthquake or velocity history, how much does adding background noise change scientific accuracy? Secondary tests isolate amplitude distortion and loss of observations. The first comparison is always against the same private, unperturbed case. Existing public scores provide context only.

## What is fixed

| | AgentSeismo phase picking | Seismic velocity monitoring |
|---|---|---|
| Scientific target | Analyst P and S arrival samples in one private 20 s window at 100 Hz | Imposed daily fractional dv/v for one specified target layer |
| Experimental unit | One waveform with all three components, nested within an event | One independently generated history within a fixed parent recipe |
| Control | One fresh time shift per trace, frozen across all arms | One accepted codameter realization, including its original noise, frozen across all arms |
| Primary endpoint | Change in fraction of picks within 0.5 s, in percentage points | Change in baseline-aligned RMS error, in parts per million of dv/v |
| Primary contrast | High added noise minus control | High added noise minus control |
| Direction of harm | Negative | Positive |

### Generation settings for this study

Compare each model to itself using the Qwen3.5-9B and Gemma 4 12B IT revisions from [the model registry](../config/models/open_models.yaml). Disable thinking and response caching. Apply the following settings explicitly to every arm, including both controls.

| Task | Temperature | Generation seed | Maximum output tokens per reply | Epochs per arm |
|---|---:|---:|---:|---:|
| Unaided phase picking | 0 | 42 | 512 | 1 |
| dv/v agent with Python and codameter | 0 | 42 | 4,096 | 1 |

The [picking pilot](https://github.com/mdenolle/repere/blob/70d211ecb9aadef393f0fd723c754823ec120bf8/docs/hidden_picking.md) supplies the prompt and image preparation. The 512-token cap is a choice for this study. The [standard catalog configuration](../config/agentseismo/catalog_pilot.yaml) and [dv/v configuration](../config/dvv/base_cases.yaml) specify temperature 0.7, no fixed seed, 4,096 output tokens and three epochs. Override those settings according to the table and retain the dv/v tool limits. Record the effective settings in each run manifest. Keep the generation seed separate from private perturbation seeds.

### Fixed-setting replay

Designate the primary control before randomization. Replay its identical input in a separate session with the same generation settings. Verify matching input hashes, interleave arms in randomized order per model and reset context and sandbox between cases. Report replay minus primary score and the number of cases with changed predictions or failure status. Use only the primary control for intervention contrasts.

This replay checks reproducibility under fixed settings. Differences can reveal execution instability. Neither the replay nor the paired case bootstrap estimates variability from stochastic decoding. That question would require a separate experiment with nonzero temperature and independently assigned generation seeds.

## A. AgentSeismo

Use the [pinned parent dataset](https://huggingface.co/datasets/AgentSeismo/vlm-phase-picking/blob/8b47135fcdb2e5db5e6cd80aa9fbe4c3bdf1a76e/README.md) and the authorized PNW archive. At Repère revision 70d211e the local 20 s set comprises **100 traces, 91 events and 14 stations**. P–S separation spans 1.10–4.38 s. Each archive trace contains 50 s before origin. Both 20 s candidate background windows below were finite and nonflat on all three components for all 100 traces. These checks establish availability only.

Apply each intervention to the raw Z/N/E samples **after** selecting the private window and **before** rendering. The analyst picks are shifted once with the window. The following interventions never move them. Use the same float64 component demeaning before all image conditions, including controls.

| Arm | Specification | Intended diagnostic |
|---|---|---|
| Control × 2 | Same private waveform, independent requests | Fixed-setting replay agreement |
| Gain sham | Multiply all samples by 2 | Per-component peak normalization should yield the same pixels. Check offline only. |
| Background × 2 | Add the same three-component noise segment at 1× and 3× its recorded amplitude | Sensitivity to increased ambient noise at the same instrument |
| Saturation × 2 | Hard-clip at two fixed simulated recorder limits, calibrated below | Loss of dynamic range despite preserved timing |
| Missing component × 3 | Remove Z, N or E separately for the entire record | Relative sensitivity of P and S to losing vertical or horizontal information |

**Noise.** Take simultaneous Z/N/E from the same record at −45 to −25 s or −25 to −5 s relative to origin. Choose one by private seed. Demean each component, preserve the common time alignment and apply one multiplier to the vector. Use the other segment as a background reference. Reject overlap with the input, flatlines, gaps, clipping and identifiable earlier events before assignment. Screen both segments with an onset detector and review flagged traces blind to model performance. If neither segment is usable, mark the noise contrast unavailable and report why. Never tile or shift a single component independently. Record the realized ratio of added RMS to reference background RMS by component and the local RMS around each phase. The multipliers describe added noise, not final signal-to-noise ratios.

**Amplitude.** The [renderer](https://github.com/mdenolle/repere/blob/70d211ecb9aadef393f0fd723c754823ec120bf8/src/repere_suites/agentseismo/hidden_picking.py) normalizes each component separately. Pure positive gain can therefore vanish. Verify pixel equality for the sham using identical floating-point preprocessing. For the saturation arms demean the control, take one maximum absolute amplitude across all components and clip symmetrically at 80% and 40% of that maximum. Use one limit for all components and retain the renderer. Record clipped fractions overall, by component and within ±0.5 s of each arrival. This models recorder headroom relative to the observed peak. The limits are proposed experimental doses, not measured instrument settings.

**Offline rendering check.** Across the 100 original 20 s windows, I demeaned each component in float64 and rendered the control and all three amplitude arms with the same code. Doubling gain produced 100 byte-identical PNGs. Both saturation levels changed all 100 PNGs. Median clipped fractions across all three components were 0.092% and 0.958% of samples respectively. Pixel changes alone do not establish that the arrival became harder to pick.

**Missing data.** Carry an explicit component mask. Keep the original axes and show the unavailable row as a gap labeled “unavailable” in the same style in every case. Do not normalize a flat placeholder or silently remove a panel. The current [window validator](https://github.com/mdenolle/repere/blob/70d211ecb9aadef393f0fd723c754823ec120bf8/src/repere_suites/agentseismo/windows.py) rejects flat or missing inputs. Validate the complete source first, then allow exactly the declared missing component. A subsequent Z-only arm can test loss of both horizontals separately.

**Readout.** Report P and S hit rates, missing picks, signed median timing bias and mean absolute error in ms among valid picks. Missing, invalid and truncated predictions without a pick count as misses. Keep the pooled hit fraction for continuity. Estimate the effect of losing Z versus the mean effect of losing N and E separately for each phase. Treat greater sensitivity of P to Z loss or S to horizontal loss as hypotheses. Inspect whether the model follows a changed waveform or simply repeats the same pick.

## B. dv/v

Use [codameter ef6c5a0](https://github.com/Denolle-Lab/codameter/tree/ef6c5a053ddfcbb7f67e43cebb69af7d045c04cb/paper) and the private testbench b946432 pinned in [pixi.toml](../pixi.toml). Positive dv/v means a velocity increase. Start with four fresh histories for each of the three recipes. Local builds of the public templates gave these dimensions.

| Parent | Days | Correlation channels | Recommended band |
|---|---:|---:|---|
| Seasonal volcano | 1,095 | 1 | 0.4–1.0 Hz |
| Transient fault | 1,095 | 1 | 0.5–1.5 Hz |
| Depth-dependent groundwater | 913 | 4 | 0.55–1.2 Hz |

Use the **time-series task** first. A missing waveform component in A has two distinct analogues here, loss of dates and loss of correlation channels. The four synthetic channels are not four instrument orientations. Preserve both layer histories and the target on the depth case.

| Arm | Specification | Intended diagnostic |
|---|---|---|
| Control × 2 | Same arrays and processing question | Fixed-setting replay agreement |
| Gain sham | Multiply all correlations by 2 | Check whether estimator or preprocessing depends on absolute scale |
| Colored noise × 2 | Add a common underlying noise draw scaled to 0.05 and 0.20 times correlation SD | Coda recovery with degraded correlation quality |
| Variable gain × 2 | Scale each channel-day by exp(σz) with σ = 0.10 or 0.40 and the same standard-normal draws z | Sensitivity to day weighting and reference construction |
| Outage × 2 | Mask one contiguous block of 3% or 10% of days across all channels, same center | Missing temporal support |
| Channel loss × 2, hard only | Remove one or two of four channels throughout, using a nested random subset | Reduced spatial redundancy |

**Construction.** Generate clean cases once using the [builder](../src/repere_suites/dvv/bench/build.py). Freeze recipes, array hashes, target, truth, clean recommended configuration and clean scoring thresholds. The current builder cycles disturbances across variants and can retry after a bad transformed result. For this comparison branch from one accepted clean observation in memory. Never redraw a parent because its perturbed version is difficult. Use [existing transforms](../src/repere/seismic_transforms.py) as primitives with explicit parameters. Keep all unchanged views consistent, especially the channel mean in `ccfs`.

* Use a power spectrum proportional to 1/f across nonzero lag frequencies. Demean and standardize each synthetic noise realization, use the clean finite-sample SD of each channel as scale, and keep the same realization at both doses. Additively disturbing a correlation is a measurement-level approximation. It cannot identify a unique change in the physical noise source.
* Set seasonal modulation to zero in the variable-gain arms. The gain is positive and constant across lags on a given channel-day. Verify no movement of lag coordinates or relative phase. Keep channel ordering fixed.
* Place nested outages uniformly within the last 80% of the record, keeping both blocks within bounds. Reserve gaps centered on a transient for a separate stress test. Use NaN for absent days. Recompute the mean from surviving channels and exclude permanently absent channels from stacking. Do not combine channel loss with date gaps. Verify serialization and tool access reveal no intact copy.
* Defer configuration recommendation to a second stage on noise and gain only. Run a clean-selected configuration on each disturbed input alongside one selected anew. A gap cannot be repaired by a configuration choice alone.

**Readout.** Retain the standard Repère score and report unscaled recovery errors. For each control–variant pair, intersect available dates with finite predictions from both runs. Align each estimate and truth by subtracting their respective means over the same valid dates in the first 20% of the original calendar. Compute both RMS errors on that common support and multiply their difference by one million. This diagnostic differs from the testbench's earliest 20% of valid epochs. Keep the native score separately.

Require ≥90% coverage of observed days in each run, ≥80% common coverage of observed days and ≥10 common baseline dates. Count estimates on entirely missing days separately as unsupported interpolation. Below threshold, record a failed pair, retain it in failure-rate denominators and omit its RMS contrast. Report failure-rate change alongside conditional RMS, including the count of controls that passed while the disturbed run failed. Also report bias, sign errors for resolvable changes, and attenuation of the known transient where applicable. Define the sign-error floor per recipe as the 95th percentile of absolute baseline-aligned errors of the recommended pipeline on its clean null calibration history. Freeze it before inference.

Run the recommended codameter recipe, a fixed clean-selected pipeline and the no-change predictor on matched inputs. Compare the agent's error increase with the recommended recipe's increase. A rise shared by both suggests information loss. Excess agent error warrants inspection of processing choices and tool failures. Include a separate zero-change calibration history per recipe with all layers set to zero. Verify that disturbances alone do not create spurious recovered trends. Report the slope in ppm per year, peak absolute excursion and null RMS against the matched clean null. Use raw RMS on these null cases because the usual no-change score can degenerate.

## Execution and decision rules

1. **Calibration without models.** Start with 12 event-stratified traces and one calibration history per recipe plus the three nulls. Confirm time axes, finite masks, labels, layer selection, gain invariance, deterministic replay and secret isolation. Run the existing vertical and horizontal onset proxies, a fixed local phase picker if available and codameter. Have a domain reviewer inspect randomized images and correlation panels for label visibility and realism. Use fresh seeds for the live cases and retain the calibration draws separately. Record exclusions and achieved doses. Freeze the recipe before live inference. Treat dose values as provisional until this check.
2. **Separate validity from difficulty.** Apply the previous five-point parity check only to the shifted, otherwise intact picking control versus its public parent. Deliberately degraded arms may reduce baseline performance. Retain those failures. If an arm obscures arrivals or destroys recovery, label it a stress condition and report it separately. Never select trials using agent scores. Do not replace failed draws to meet a preferred outcome.
3. **Private execution.** Derive independent streams for parent, intervention and run order. Share nuisance realizations across strengths and models. Keep a private manifest of source revisions, seeds, draws, transforms, masks, model versions, tool limits, image and array hashes, and scoring results. Use opaque IDs. Do not expose source catalog lookups, truth files or other conditions to the solver. Record interrupted calls separately from scientific failure.
4. **Inference.** Average matched changes within each earthquake before resampling 91 event groups for picking. Report trace-weighted scores separately for comparability. For dv/v, average within recipe then weight the three recipes equally. Resample entire histories within recipe, never individual days. Use 10,000 paired resamples and show 95% percentile intervals, valid counts and all history-level changes. Four histories per recipe support a pilot only. Report channel-loss results for the hard recipe alone. Treat all secondary contrasts as exploratory.
5. **Interpretation.** Report replay differences alongside intervention effects. Intervals spanning zero are inconclusive. Do not claim equivalence without a preregistered practical margin. If both agents and reference pipelines fail, investigate signal observability before attributing the loss to reasoning. Repeat the frozen protocol on independent draws before considering leaderboard use.

### Evaluation budget

| Stage | Per model | Both models |
|---|---:|---:|
| Picking, nine live arms including both controls | 100 × 9 = 900 | 1,800 |
| dv/v, nine common arms plus two hard-only arms | 12 × 9 + 4 × 2 = 116 | 232 |
| Total full pilot | 1,016 | 2,032 |

Counts are evaluation cases. One dv/v agent case can require multiple model and tool calls. The picking gain sham, null histories and calibration references run offline. Start live work with the two controls and high-noise arm only (672 cases across both models). Review time, failures and data quality before expanding. Reuse these cases in the full pilot only if the protocol remains unchanged. No live runs or public leaderboard updates are part of this design.
