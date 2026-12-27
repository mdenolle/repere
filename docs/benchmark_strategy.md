# Evaluating geophysical research agents

Repère asks whether an agent can apply a geophysical method to a fresh case within the conditions studied by an existing benchmark. Each method can include multiple papers, datasets and agent implementations. A new benchmark can extend an existing method or introduce a new one.

## Starting coverage

| Geophysical method or area | Starting tasks and sources | Current evidence |
|---|---|---|
| Subsurface structure monitoring | Estimate dv/v or choose processing parameters using [codameter](https://github.com/Denolle-Lab/codameter/tree/ef6c5a0/paper) | Public agent benchmark. A [separate generator](../src/repere_suites/dvv/hidden.py) builds hidden codameter cases. |
| Earthquake catalog building | STA/LTA detection on Ridgecrest derivatives and picking, verification and association settings from [AgentSeismo](https://doi.org/10.31223/X5H248) | [STA/LTA variants](../src/repere_suites/synthetic_stalta/hidden.py) can be built privately. [AgentSeismo imports](../src/repere_suites/agentseismo/data.py) are public practice tasks. |
| Geophysical observing networks | Questions about the Regional Cabled Array using [Atlas](https://github.com/coszo-hub/Atlas) | Planned dashboard coverage pending validated questions. |

The [dashboard registry](../config/dashboard/categories.yaml) defines the scored categories and tasks. The table above includes research and development work outside the dashboard. Record reading, coding, tool use and orchestration as aspects of how the agent works. Identify whether each result covers a component, a full research workflow or a model-only baseline.

## Target evaluation process

1. **Import the study.** Identify the paper or report, parent repository, licensed dataset, immutable revision, split, original metrics, baseline and reference implementation. Fetch permitted data from the source, verify its identity and reuse a verified cache. Cite the source even if only its protocol can be reused.
2. **Reproduce the public task.** Check the parent scorer or reference answer on public cases. Describe changes in prompts, tools, units, exclusions or metrics. Keep reported paper numbers distinct from results reproduced by Repère.
3. **Generate a private test at run time.** Before comparing agents, draw fresh variants from a private seed using versioned, method-specific rules. Preserve the scientific question, valid parameter ranges, sampling conditions, difficulty strata and negative cases. Recompute reference answers from the transformed data or a validated physical relationship. Keep labels, seeds and source lookups that reveal answers outside agent access.
4. **Validate before scoring.** Check physical plausibility, label validity, duplicates and leakage. Compare reference performance by difficulty against the parent benchmark using a declared tolerance. Reject invalid draws and report exclusions. If a defensible new answer cannot be established, retain the task for practice or obtain independent expert labels.
5. **Compare on identical cases.** Share a single private draw across agents and repeats in a comparison. Preserve its private manifest for replay. Refresh it for a new independent evaluation. Report original metrics, failure rates, uncertainty grouped by parent case, tool access and resource use. Separate public, hidden within-domain and out-of-domain results.

A fresh variant can share a source event with its parent. A result on a shifted Ridgecrest waveform supports a claim about that family of signals. Generalization to independent earthquakes requires separate events.

## Comparing agent configurations

For every admitted benchmark, keep a public reference track and a paired private track. Separate development examples from both scored tracks before producing guidance, fitting edits or choosing tools. Group related records together. A public test that informed development remains a practice comparison. A second rendering of that test cannot restore source independence.

Register the original checkpoint, the task of any weight change, the origin of the instructions, the accessible data and the tool versions. Compare each configuration on the same frozen draws. A comparison between an image reader and a waveform-processing agent measures the whole system. To attribute a difference to the tool, hold the observations and instructions fixed. See the [study design and audit](scientific_audit.md) for the comparison matrix and [roadmap](../ROADMAP.md) for implementation order.

## First extension to an imported benchmark

[PR #68](https://github.com/mdenolle/repere/pull/68) implements the image-based pilot. The following describes the design for inclusion in the main evaluation workflow.

For AgentSeismo phase picking, start from authorized waveforms with analyst P and S labels. Move the window origin by an integer number of samples within the available record. Keep both arrivals visible, preserve the sampling rate and component order, and render the new axes from the waveform. Moving the start forward by 100 samples moves each reference pick back by 100 samples. Remove lookup identifiers from the presented figure. Check that the result differs from all public windows.

Report P and S mean absolute error by window length and missing picks as specified by the [parent card](https://huggingface.co/datasets/AgentSeismo/vlm-phase-picking). Report Repère's 0.5-second hit rate separately. For association settings, changing a study region would invalidate its published answer. Keep that task public until new reference settings can be validated.

This extension is proposed. Today's [hidden split workflow](dataset_submission.md#5e-building-the-hidden-split-generators-rules-parity) builds private files before evaluation. Automatic import and generation in one run remains a development goal.
