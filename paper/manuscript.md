## Abstract

Repère asks when a small model can perform a geophysical research task
reliably as observations change. We propose pairing public reference
cases with private, physically constrained variants generated at evaluation
time. Across these pairs we would vary task-specific weight edits,
instructions and tools independently. Each edit would start from the
same generic checkpoint. The first experiments address one part of this
design. On public and validation cases, all four local models gained more
from domain guidance on seismic velocity monitoring parameter selection
than on detector code generation. Two matched the cloud model's guided
parameter score. Each configuration ran once, and cost measurements cover
API charges only. These results motivate a prospective test of whether
weight edits improve scientific accuracy on fresh cases beyond what
instructions and tools achieve, without impairing other tasks.

## Main

An agent can choose a plausible seismic velocity monitoring configuration
yet fail to recover an imposed change. A phase picker can locate an arrival
on a published image yet lose it when the recording window moves. A
laboratory needs to know which parts of the system help in each situation,
and how much evidence supports deploying it.

ScienceAgentBench draws tasks from papers, validates them with subject
experts and tests the effect of expert knowledge[@chen2024scienceagentbench].
AstaBench provides controlled tools and cost comparisons across scientific
workflows[@asta2025astabench]. Repère uses Inspect[@inspectai] and groups
tasks by geophysical method, initially earthquake catalog building and
subsurface monitoring. Our proposed contribution is to combine three
comparisons on the same scientific cases.

First, we would pair observations from a public benchmark with new
within-domain variants. A change of time origin requires a corresponding
change in reference indices. Added noise can leave arrival times fixed
while making them harder to measure. These interventions ask different
questions about coordinate consistency and sensitivity to lost information.
Independent earthquakes or new velocity histories provide a further test
of transfer beyond a particular source. Prior picker comparisons distinguish
performance on a source dataset from transfer to other recording
conditions[@munchmeyer2021picker]. In monitoring, changes in noise spectra
alone can produce apparent velocity changes[@zhan2013spurious]. This
motivates zero-change controls.

Second, we would test whether a dedicated weight edit makes a small
checkpoint useful for one task. For event verification, Zhang et al.
trained Qwen3-VL students on expert labels and reasoning traces, including
a 4B student taught by Gemini 3.1 Pro[@zhang2026seismic]. That result
concerns a fine-tuned verifier. Direct weight editing has been studied for
factual associations[@meng2022locating], with documented risks to other
abilities[@gu2024editing]. Whether it improves geophysical measurement or
decision making is an open question.

Third, we would vary instructions and tool access for both original and
edited weights. We would distinguish expert guidance, instructions
summarised from teacher demonstrations and a student trained on those
demonstrations. Comparing these alternatives at a fixed inference budget
can reveal whether an edit adds value once the agent has access to
domain software.

Here we report a first experiment with two software tasks. We vary human
guidance for five models and measure scientific scores and API charges.
The proposed private comparisons and task-specific edits are future work.

## Results

### What the initial experiment measures

The unit of comparison is a model with a specified task interface and
guidance condition. We report the change in mean score when a human-authored
skill is supplied. Local inference incurred no API charge. Hardware, energy
and operator time were outside this accounting. We use an illustrative
quality threshold to show how a deployment decision depends on the task.
These experiments measure components of a research workflow.

### Parameter selection with domain guidance

In evaluation E2, an agent must choose the six coupled parameters of an
ambient-noise relative-velocity-change (dv/v) pipeline for a stated monitoring
target — estimator, frequency band, coda lapse-time window, stack length,
reference strategy and coherence gate. The proposed configuration is executed on
a hidden synthetic record and scored on its recovery of the known velocity change
(Methods).

In the 13 July 2026 run (Table 1), all five models improved (+0.51 to
+0.81). Qwen and Llama matched Haiku at 1.00. The
[codameter v0.2.1 scorer](https://github.com/Denolle-Lab/codameter/blob/v0.2.1/src/codameter/frugalmind.py#L261-L295)
awards full credit within an RMS error threshold. Equal scores can therefore
mask differences in error. Haiku had the largest gain (+0.81), followed by
OLMo (+0.79).

### Code generation with domain guidance

In evaluation E1, an agent must *write* a short-term-average / long-term-average
(STA/LTA) seismic-event detector[@allen1978automatic]; its code is executed in a
sandbox and the trigger onsets it reports are scored against reference onsets
(Methods).

With guidance, the four local models each averaged 0.10 (Table 2).
DeepSeek improved from 0.00 and the other three means were unchanged.
Haiku improved from 0.56 to 0.76. A suite mean cannot establish which
programs executed or identify a common cause of failure.

### Applying an illustrative threshold

At 0.75, all four local models cleared the threshold with guidance on E2.
Only Haiku cleared it on E1, with guidance. These counts describe the
tested configurations. A deployment decision would require an independently
justified tolerance, repeated trials and local operating costs.

### Simulated and live outcomes on an earlier prompt

The [development report](https://github.com/mdenolle/repere/blob/874bfdf/docs/laptop_scale_mvp.md#L94-L106)
records simulated scores of 0.36 and 0.82 on an earlier detection task.
The first live run scored zero on every case. That prompt presented roughly
a thousand raw samples for direct analysis. The revised E1 task instead
executes generated code. The pilot motivated this change and contributes
no observations to Table 2.

## Discussion

Each task uses a different skill, dataset and scorer. These comparisons
cannot isolate the effect of task type or model size. A follow-up could
vary guidance within each task and compare single attempts with revisions
after interpreter feedback.

A further question is how well an agent performs as observations deteriorate.
For example, a clipped seismogram may obscure an arrival that remains clear
on the original recording. Comparing the agent and a fixed signal-processing
method on the same pair of observations would help distinguish a loss of
usable information from a failure in the agent's processing choices.
The experiments in Tables 1 and 2 do not test this question.

The initial study covers 11 detector cases derived from a single event
and 20 monitoring cases. Each configuration ran once. The parameter scorer
saturates, and a detector score combines code validity and scientific
output. Both features can conceal changes in scientific performance.
The prospective study therefore retains errors in physical units and
counts invalid answers separately. A model that produces more parseable
answers may help a workflow even if its scientific judgement is unchanged.

A claim that an edited small model is usable would require a task-specific
tolerance, adequate completion and repeatability, acceptable effects on
unrelated tasks and a resource comparison with a larger model. Even a
successful verifier would leave the quality of the resulting earthquake
catalog unresolved. That claim requires running the whole workflow and
measuring missed and spurious events against an independent catalog.

<!-- TODO(marine): before submission add repeated evaluations with intervals
and a workflow test if making claims about complete agents. -->

## Methods

### Quality floors and frugality

Following prior work on agent cost[@kapoor2024agentsthatmatter], we
report API charges alongside scores. In a deployment study, domain users
would specify the largest tolerable scientific error and failure rate
before seeing model results. The threshold used here is illustrative.

### The scorability spectrum

We order scorer types by verifiability: **T0**, deterministic matching of an
exact or structured value with tolerance; **T1**, numerical agreement with a
reference array or scalar; **T2**, perceptual comparison against a reference
artefact; **T3**, agreement of a realised process or call graph with a reference
trajectory; **T4**, a rubric applied by a model judge. The construction rule is
to express every task at the strongest tier it admits, and to use T4 only where
no lower tier can encode the check — in which case the judge's disagreement with
the deterministic score is itself reported. Both evaluations in this paper are
scored at T1.

### Negative-case discipline

Three of the eleven detection cases in E1 contain noise alone. Reporting
a trigger incurs a penalty. The appropriate negative control depends on
the task. For velocity monitoring, a valid estimate of zero change differs
from returning no estimate.

### Skill-conditioned evaluation and skill lift

A **skill** is versioned, human-authored domain guidance attached to a task: not
a prompt heuristic, but what a senior colleague would tell a new student before
they touched the data. Each skill carries a name, a semantic version and a change
history, and every score records the exact skill version that produced it. For the July experiment, each
evaluation used two injection modes, `none` (no skill) and `full`
(skill supplied), and we define the skill lift as
$\mathrm{lift} = \mathrm{score}(\text{model},\text{skill}) - \mathrm{score}(\text{model},\text{none})$.
Two skills are used here: `stalta-detection` (v0.3), which teaches, among other
things, that STA/LTA re-triggers on the coda and that onsets must therefore be
declustered; and `dvv-processing` (v0.1), which teaches that the measurement band
follows the depth of the target and the coda window follows the band.

### Public benchmarks and private observations

The July experiments use public or validation cases. Public availability
creates an exposure risk. A private seed alone cannot exclude prior
knowledge of a source waveform or a lookup through a tool.

For each prospective task we would pin the parent report, licensed data,
split, scorer and reference method, verify a cached or newly retrieved
copy and reproduce public reference outputs. We would record deviations
in units, input representations, exclusions and scoring. We would group
duplicates and related observations before allocating data for fitting,
selection, physical calibration and final evaluation. Every derivative
inherits its source group. The public test serves as a reproducible
comparison. Sources used in development would be excluded from claims of
independent generalisation.

After freezing all configurations, the evaluator would privately draw
variants at run time, recompute or verify the labels, remove lookup
identifiers and isolate agents from answers, generation records and
label-bearing services. A private manifest would allow exact replay.
All configurations would receive the same draw in randomised order with
fresh contexts. We would report public cases, private variants of known
sources and previously unused sources separately. Repeated observations
of one earthquake remain one earthquake.

### Evaluation suite

**E1, STA/LTA detection (code generation).** Cases are synthesised from a real
recording of the 2019 *M*7.1 Ridgecrest earthquake (FDSN SCEDC, station CI.MWC,
vertical component) by seeded transforms: amplitude scaling, additive noise, time
shifts and the injection of a second event. The agent is given the sampling rate
and detector parameters and must write Python that computes trigger onsets and
reports them; the code is executed in the sandbox with the waveform injected as a
variable, and the reported onsets are scored by F1 against the reference onsets
with a 1.5-second matching tolerance. The public split comprises 11 cases: 8
positive and 3 noise-only negatives. Scoring is staged: 0.1 for producing
extractable code, 0.1 for code that executes and reports a result, and 0.8
proportional to the F1 of the reported onsets.

**E2, dv/v processing (parameter selection).** The agent is given a monitoring
setting (volcanic edifice, fault zone, landslide body, aquifer, cryosphere or
geothermal reservoir) and must return the six pipeline parameters as structured
output. Scoring is performed by `codameter` (v0.2.1), which executes the proposed
configuration on a hidden synthetic record with a known imposed velocity change
and grades its recovery. The validation split comprises 20 cases. This historical version uses
positive dilation for slowing. The [codameter change log](https://github.com/Denolle-Lab/codameter/blob/ef6c5a0/CHANGELOG.md)
documents the later switch to positive velocity increase. We report recovery
within the original convention.

### Models and live protocol

Four open-weight models were executed locally through Ollama on a laptop
(`qwen2.5:7b`, `llama3.1:8b`, `deepseek-r1:7b`, `olmo2:7b`), and one cloud model
(`claude-haiku-4.5`) through its API. All inference was live: real prompts, real
skill injection, model-generated code executed in a pinned sandbox, deterministic
scoring, and costs from realised token usage. Tables 1 and 2 use the
[archived aggregates](https://github.com/mdenolle/repere/blob/4fc8e1d/site/data/skill_lift.json).
They do not establish total inference calls or harness error counts.

### Prospective study of task-specific edits

We would first validate the public scorers and private transformations,
then compare one prespecified edit with its original model and finally
expand the comparison across instructions and tools. For a given task
and input representation we propose up to 18 configurations.

| Factor | Levels |
|---|---|
| Weights | Generic checkpoint or a dedicated edit of that checkpoint for this task |
| Instructions | Task and output contract alone, contract with expert guidance or contract with a fixed guide distilled from training demonstrations |
| Tools | No tools, general computation, or the same computation with expert-selected domain tools added |

Each task would start independently from Qwen3.5-4B. Event verification,
phase picking, velocity parameter choice and daily velocity recovery would
have separate edit files. We would record the base revision, examples,
edit algorithm, targeted behaviour, protected examples, changed tensors
and resulting checkpoint. An edit developed for another task would serve
as a control for unintended transfer. A replay with an unchanged checkpoint
would test the serving and scoring pipeline.

The proposed first edit would target the event verdict on AgentSeismo
training examples. We would reconcile repeated events across training and
validation, freeze the label version and withhold test events from all
model and guide selection. We would score balanced accuracy with missing
verdicts counted as errors, alongside the parent precision and recall
and the invalid-answer rate. A hidden verification test would require
newly rendered observations and independent expert checks of the evidence
for both true and false candidates. If only published figures are available, this arm would remain a public
comparison. Shifting labelled phase picks alone cannot validate an event
verdict.

For velocity processing parameter selection we would include a simple
processing rule. For each valid base response we would set the reference
to fixed and the estimator to stretching, preserving all other choices.
Invalid responses would retain zero credit. A separate prompt would
recommend those choices without enforcing them. This comparison was
motivated by exploratory development runs. We would freeze the rule and
use fresh histories, including settings where a fixed reference or
stretching performs poorly, to test whether editing helps the model
adapt its choices to the observations.

For the first tool-assisted 4B edit we propose daily velocity recovery.
Before fitting, the original model must be able to read the arrays, run
the pipeline and submit a series within budget on development histories.
We would target a recurring processing error identified on those histories,
then use the same Python and codameter interface for both checkpoints.
The primary outcome would be the fraction of all histories meeting
prespecified error and coverage limits. A lower error on the subset of
completed histories alone would be insufficient.

Optimising prompt text can use training data while leaving the model
fixed[@pryzant2023prompt]. Our proposed guide would summarise teacher
examples into reusable instructions. AgentSeismo's reasoning distillation instead
uses supervised fine-tuning with low-rank adapters[@zhang2026seismic].
To compare adaptation methods directly we would fit a separate distilled
student from the same base with the same eligible training examples and
record differences in teacher information and computation. The published
Qwen3-VL result supplies context for the Qwen3.5 experiment.

Within each contrast we would match input evidence, agent loop, decoding,
token, time and tool-call limits. We would log actual calls and distinguish
tool availability from compulsory execution. A model reading an image and
a picker receiving a raw waveform constitute different systems. We would
analyse them separately and omit infeasible combinations, such as direct
computation on inaccessible arrays. We would compare each system with a
fixed scientific method and a larger model and report adaptation costs
separately from per-case time, tokens, compute and charges.

For a higher-is-better score $S$, define the paired effect for condition
$c$ at fixed instructions and tools as
$\Delta_c = \mathrm{mean}_i[S_{i,c,\mathrm{edited}} - S_{i,c,\mathrm{base}}]$.
For balanced accuracy we would average the two class-specific effects with
equal weights. We would reverse the difference for error measures.
The primary effect is the gain on the sealed observations. On matched
sources, $\Delta_{\mathrm{perturbed}} - \Delta_{\mathrm{intact}}$ asks
whether the edit changes sensitivity to degradation. The same subtraction
across tool or instruction settings tests whether they change the benefit
of editing. Public and independent-source means alone cannot identify
the effect of a perturbation.

Before opening the sealed cases we would choose one primary comparison
per task, specify a minimum useful gain and limits on failures and
off-task losses, and size the test using development variability. We would
retain all attempts in success rates, report paired errors on valid
outputs with their coverage, and repeat runs to quantify decoding
variability. We would resample source groups with all arms and repeats
together for paired 95% intervals. Secondary comparisons would be
exploratory. Gains on exposed cases alone would leave transfer unresolved.

### Proposed studies of robustness and cost

**Robustness to changes in observations.** We propose a
[paired perturbation study](https://github.com/mdenolle/repere/blob/7d142b0408dcbd3d3c7415b420b6f60d4bc9a131/docs/physical_perturbations.md)
on two additional tasks. This initial study uses unedited Qwen3.5-9B
and Gemma 4 12B IT to assess the perturbations separately from any weight
change. We would generate each private case once, hold
its physical target fixed and change one observation property at a time.
The primary contrast would compare high added noise with the intact
control designated before randomization. We would randomize presentation
order, reset agent context between cases and share the same realizations
across models.

For this study we would disable thinking and response caching, set
temperature to zero and the generation seed to 42, and run one epoch
per arm. We would cap each reply at 512 output tokens for phase picking
and 4,096 for velocity monitoring. A separate session would replay the
identical control under these settings to check reproducibility. We would
report score differences and changes in predictions or failure status.
This replay cannot estimate variability from stochastic decoding.

For [AgentSeismo phase picking](https://doi.org/10.31223/X5H248), we
would shift the origin of a 20-second window and update both analyst
arrival indices by the corresponding sample offset. All conditions
would use that same window. We would add simultaneous three-component
background recordings from before the event at one or three times their
recorded amplitude. Separate arms would clip the signal at 80% or 40%
of the largest absolute amplitude across components, or mask one
component at a time. Because the renderer scales components independently,
doubling gain should leave the image unchanged. We would use this as a
rendering check. A tool receiving a full record would need the
corresponding waveform transformation and verified reference coordinates.
Moving only the figure window leaves its input unchanged. The primary outcome would be the change in the fraction
of picks within 0.5 seconds of the reference. We would count missing
picks as misses and report timing errors on valid P and S picks separately.

For daily velocity-change recovery, we would freeze the imposed history,
target layer and clean scoring thresholds for each
[codameter realization](https://github.com/Denolle-Lab/codameter/tree/ef6c5a053ddfcbb7f67e43cebb69af7d045c04cb/paper).
We would add colored noise at 5% or 20% of each channel's standard
deviation, vary daily gain, remove contiguous blocks of days or withhold
correlation channels in the multichannel case. This tests errors in
correlations without assuming a unique physical source. We would compare
baseline-aligned RMS errors on dates common to both estimates, report
coverage failures separately and check for spurious trends in histories
with zero imposed change.

We would compare paired changes with those of fixed reference methods,
retaining difficult cases even when the reference fails. For uncertainty
intervals we would resample whole earthquakes for phase picking and whole
histories within each recipe for velocity monitoring. The proposed doses
require calibration before live evaluation. These tests address sensitivity
to observation quality within the source domain.

**Robustness to service and interface changes.** We would re-run each task against a degraded environment and report
the retained accuracy $\min(\mathrm{Acc}_{\text{perturbed}} /
\mathrm{Acc}_{\text{baseline}}, 1)$ under three perturbations: injected
service faults at rate $p=0.2$ (FDSN 503 and timeout responses, partial returns
from the OOI machine-to-machine interface, truncated miniSEED, well-formed but
empty streams); meaning-preserving changes to the interface (epoch rather than
ISO-8601 timestamps, the three spellings of an empty SEED location code, a
dotted station identifier rather than its four named components); and $J=5$
paraphrases of the request. Perturbations that a domain expert would answer
differently after are excluded by construction, which rules out channel-code
substitution: `BHZ` and `HHZ` denote different passbands and sample rates.

**The cost frontier.** We would report the lowest cost observed at
each quality threshold within a task. Following @kapoor2026hal, we would
also report a convex frontier where random assignment between two
systems is operationally feasible and the metric averages over cases.
We would keep resource counts alongside prices and disclose how
adaptation cost is spread over the expected number of uses.

### Reproducibility and statistics

Tables 1 and 2 summarize one run per configuration. We cannot estimate
run-to-run uncertainty from these aggregates. In future repeated evaluations,
intervals across runs would measure sampling variability. Resampling independent
records would address sensitivity to the test set. Transforms from a single
earthquake cannot establish variability across earthquakes.

The July aggregates include skill versions and model identifiers.
The following figure uses those single-run scores. The repeated-run
protocol above requires separate records.

## Figures

![](figures/fig1_cost_vs_performance.png){width=100%}

**Fig. 1 | Scores and API charges on 13 July 2026.** Hollow and filled
markers show outcomes without and with guidance. Horizontal offsets in
the local lane separate models with zero API charges. The dashed line
marks the illustrative threshold of 0.75. Latency was unavailable.

## Tables

**Table 1 | Parameter selection (E2, dv/v processing).** Deterministic score
without and with the domain skill, the resulting skill lift, and the API
charge for the skilled configuration. *n* = 20 items.

| Model | Weights | Score (no skill) | Score (skill) | Lift | Cost (US$) |
|---|---|---|---|---|---|
| claude-haiku-4.5 | closed, API | 0.19 | **1.00** | +0.81 | 0.0350 |
| qwen2.5:7b | open | 0.38 | **1.00** | +0.62 | **0.0000** |
| llama3.1:8b | open | 0.49 | **1.00** | +0.51 | **0.0000** |
| deepseek-r1:7b | open | 0.23 | 0.85 | +0.62 | **0.0000** |
| olmo2:7b | open | 0.00 | 0.79 | +0.79 | **0.0000** |

**Table 2 | Code generation (E1, STA/LTA detection).** As Table 1. *n* = 11 items
(8 positive, 3 noise-only negatives). Scores are means over cases.

| Model | Weights | Score (no skill) | Score (skill) | Lift | Cost (US$) |
|---|---|---|---|---|---|
| claude-haiku-4.5 | closed, API | 0.56 | **0.76** | +0.20 | 0.0728 |
| qwen2.5:7b | open | 0.10 | 0.10 | 0.00 | **0.0000** |
| llama3.1:8b | open | 0.10 | 0.10 | 0.00 | **0.0000** |
| olmo2:7b | open | 0.10 | 0.10 | 0.00 | **0.0000** |
| deepseek-r1:7b | open | 0.00 | 0.10 | +0.10 | **0.0000** |
