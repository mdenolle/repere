## Abstract

Repère evaluates geophysical research agents by asking whether they can
apply a method to new cases within the domain of an existing benchmark.
We organize tasks by geophysical method and distinguish public benchmark
results from private tests on scientifically constrained variations.
The framework supports separate hidden-case generators for velocity
monitoring and seismic detection. Our longer-term goal is to retrieve
published benchmarks and generate validated cases at evaluation time.
Here we examine a narrower question using two seismological tasks.
How does domain guidance affect the scores and API charges of the
tested systems? These experiments use public and validation cases.
Running the framework live on geoscience tasks across four locally executed
open-weight models and one cloud model, we observed larger gains from the tested guidance on parameter selection
than on code generation for each local model. Two local models matched the
cloud model's parameter score. We measured API charges only. We further
show that a simulated evaluation harness reported a confident score on a task
on which the first live run scored zero, and argue that benchmarks must be
validated against live systems before they are trusted.

## Main

A research agent that recovers published parameters may still struggle
when a waveform changes. Repère aims to measure both performance on an
existing benchmark and transfer to fresh cases within the same domain.
Our initial geophysical areas include monitoring changes in subsurface
structure and building earthquake catalogs. Within these areas, agents
may need to read papers, write code or coordinate scientific tools.
A study of individual tasks provides evidence about those components.
Evaluating a complete research workflow requires additional tests.

In this initial experiment we ask how domain guidance changes performance
on two components and what API charges accompany those changes.

Agentic scientific benchmarking has begun to close this gap, and we build on it
directly. AstaBench[@asta2025astabench] benchmarks agents on scientific research
tasks while explicitly controlling for model cost and tool access, and is the
closest prior art to this work; our substrate is aligned with
Inspect[@inspectai] for the same reason. **We therefore do not claim that cost
has been ignored.** Our claim is narrower and, we think, more consequential:
cost-aware benchmarks still treat *scaffolding* as a confound to be controlled,
whereas for a laboratory the scaffolding is the very thing it can choose. Three
observations follow, and they are what Repère is built from.

First, resource use affects whether a laboratory can deploy a system. A group that cannot
spend a frontier-model call on every step of a workflow needs to know where a
cheap model suffices. A leaderboard on which every entry clears the bar cannot
tell it, because the cost axis is decoration when nothing fails. This has an
uncomfortable corollary that we adopt deliberately: a useful benchmark must
contain systems that are *not good enough*.

Second, **the unit of deployment is not a model, and scaffolding is a choice
rather than a confound**. Laboratories do not deploy models; they deploy models
together with scaffolding — a system prompt, a domain skill, a tool harness, an
agent loop. Existing agentic benchmarks rightly *control* for tool access so that
agents can be compared fairly[@asta2025astabench]. But a laboratory is not trying
to compare agents under matched conditions; it is trying to decide *which
conditions to buy*. The actionable quantity is therefore how far a given piece of
scaffolding **moves** a given model — a quantity that is invisible when
scaffolding is held fixed, however carefully. Making that movement the object of
measurement, rather than a nuisance parameter, is this paper's central
methodological commitment.

Third, **much scientific data cannot leave the building**. Embargoed catalogues,
pre-publication observations and collaborator data under agreement mean that, for
a large class of real work, closed application-programming-interface (API) models
are the ones a group is *not permitted* to use. A benchmark that measures only
API models is silent about the tools a laboratory may actually run.

We present Repère, an evaluation framework constructed from these three
observations, and instantiate it on geoscience tasks. The framework's commitments
are stated in Methods; its consequences are the subject of this paper. Running it
live — with real prompts, real domain skills, model-generated code executed in a
sandbox, deterministic scoring and costs taken from realised token usage — yields
different outcomes across our two tasks. Two local models matched the cloud
model on parameter selection with guidance. All four local models scored
below the cloud model on code generation in both conditions. We also report a methodological result of
independent interest: our own *simulated* harness reported a confident, internally
consistent score on a task on which the initial live run scored zero.

## Results

### A framework organised around the adoption decision

Repère evaluates *(model, scaffolding)* configurations against a **quality
floor** — the score below which an output is not scientifically usable — and
reports, jointly, the score and the realised cost. The recommended system is the
cheapest configuration clearing the floor, not the highest scorer. Locally
executed models incur no API charge in this comparison. Hardware, energy
and operator time are outside this accounting.

Three further commitments make the resulting numbers trustworthy, and are
detailed in Methods. The **scorability spectrum** orders scorer types by
verifiability — from deterministic reference matching, through numerical
tolerance and perceptual comparison, to trajectory agreement and finally a
model-based judge — and imposes a construction rule: push every task as far
toward deterministic verification as it will go, admitting a judge only where no
stronger check can be expressed. **Negative-case discipline** requires that every
evaluation contain instances in which the correct answer is explicitly *nothing*,
so that confident fabrication is a scored failure rather than an invisible one.
And **skill-conditioned evaluation** makes the unit of measurement the deployed
pair rather than the model: each task is run with the domain skill withheld and
supplied, and we define the **skill lift** as the difference in score
attributable to the guidance alone.

We organise scientific evaluations into three families — document-based (reading
and reasoning over the literature), software-agent (driving real scientific
software), and research-workflow (orchestrating sub-agents, scored on the
trajectory of calls rather than the answer). The evaluations reported here are
drawn from the software-agent family; the other two are specified and supported
by the substrate but are not yet populated with mature evaluations, a limitation
we return to in the Discussion.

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

Our findings also bear on how benchmarks should be built. The scorability
spectrum is a discipline rather than a taxonomy, and applying it changes how
tasks are *written*: a literature task that appears irreducibly judgemental
frequently decomposes into a deterministic retrieval component, a deterministic
grounding component, and a small genuinely subjective residue. Shrinking the
judged surface shrinks the noise, and with it the temptation to accept a
plausible number in place of a verified one — a temptation to which, as we
document above, we ourselves initially succumbed.

Several limitations bound these conclusions, and we state them plainly. The
evaluation suite is deliberately small: two evaluations, both drawn from one of
the three proposed families and both from seismology, with 11 and 20 items
respectively, five models, and a single deterministic run per configuration. Individual scores carry uncertainty that we do not quantify.
Skill lift is a property of the model–skill pair, and differently authored
guidance would produce different lifts; we claim that lift is the right quantity
to measure, not that our particular skills are optimal. Finally,
our cost accounting is marginal token cost, and excludes electricity, hardware
amortisation and the substantial wall-clock cost of local inference, which a
laboratory does feel.

<!-- TODO(marine): before submission, this Discussion must also address:
     (i) results from at least one document-based or research-workflow eval, so
         the three-family taxonomy is demonstrated rather than merely proposed;
     (ii) repeated runs with confidence intervals;
     (iii) an explicit comparison against AstaBench / SWE-bench / GAIA rather
         than the assertion currently made in the Main text.
     A Nature Article will not survive review without (i) and (ii). -->

## Methods

### Quality floors and frugality

The argument that an accuracy-only agent leaderboard misleads without a cost
axis is due to @kapoor2024agentsthatmatter; what a scientific setting adds is
that the threshold is not a matter of taste. Each task carries a quality floor:
the score below which an output is not scientifically usable. The floor is a property of the task and the discipline,
set by what a reviewer would accept, and not of the model. For each *(model,
scaffolding)* configuration we report the deterministic score and the realised
cost in United States dollars, computed from token usage returned by the serving
backend. Models executed locally through Ollama are assigned zero API charges.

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

Every evaluation must contain instances for which the correct answer is
explicitly nothing. Three of the eleven detection cases in E1 are noise-only; a
model reporting an event in them is penalised exactly as one that misses a real
event. This makes confident fabrication — the failure mode a scientist most needs
a benchmark to catch — a scored outcome rather than an invisible one.

### Skill-conditioned evaluation and skill lift

A **skill** is versioned, human-authored domain guidance attached to a task: not
a prompt heuristic, but what a senior colleague would tell a new student before
they touched the data. Each skill carries a name, a semantic version and a change
history, and every score records the exact skill version that produced it. Each
evaluation is executed under two injection modes, `none` (no skill) and `full`
(skill supplied), and we define the skill lift as
$\mathrm{lift} = \mathrm{score}(\text{model},\text{skill}) - \mathrm{score}(\text{model},\text{none})$.
Two skills are used here: `stalta-detection` (v0.3), which teaches, among other
things, that STA/LTA re-triggers on the coda and that onsets must therefore be
declustered; and `dvv-processing` (v0.1), which teaches that the measurement band
follows the depth of the target and the coda window follows the band.

### Contamination control

A benchmark whose answers are public measures memorisation. For *generated*
benchmarks the obvious remedy is fragile: if the generator and its parameters are
published, withholding the generated file protects nothing, because anyone can
reproduce it. We therefore locate the secret in the **generator seed** rather
than in the data. The generator is public and auditable; the public `validation`
split ships with the software so that the demonstration is reproducible on a
laptop. The `test` split, from which any ranked score is computed, is synthesised
from a secret master seed that determines every instance parameter — event delay,
amplitude, noise level, inter-event separation — and is stored with the gated
dataset and never committed to version control. Without the seed the hidden
answers cannot be reconstructed, even by an adversary holding the generator and
the underlying public recording. The benchmark is therefore simultaneously fully
auditable and genuinely hidden.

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

### Proposed extensions for reliability, robustness and the cost frontier

A single score conflates two questions a laboratory must keep apart: whether a
system is capable, and whether it is dependable. We propose evaluating each
configuration over $K$ repeats to derive three further quantities from them.

**Self-agreement.** For each record we compute $(2\hat{p}-1)^2$, where
$\hat{p}$ is the fraction of repeats that clear the task's quality floor. The
statistic is one when every repeat agrees, whether by passing or by failing, and
zero at an even split. We adopt the form given by @rabanser2026reliability in
their public reporting rather than the variance ratio stated in the text of the
same work, which is degenerate for Bernoulli outcomes: the sample variance of
$K$ binary draws estimates $\hat{p}(1-\hat{p})$, so the ratio reduces to the
constant $K/(K-1)$ and the expression is negative for every record that is not
unanimous.

**Robustness to changes in observations.** We propose a
[paired perturbation study](https://github.com/mdenolle/repere/blob/7d142b0408dcbd3d3c7415b420b6f60d4bc9a131/docs/physical_perturbations.md)
on two additional tasks. We would generate each private case once, hold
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
rendering check. The primary outcome would be the change in the fraction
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

**The cost frontier.** Following @kapoor2026hal we draw the frontier as the
convex hull of the achievable set rather than as a staircase of undominated
points, and we include the origin. The hull is the correct envelope because a
randomised mixture of two systems is itself deployable, so a configuration lying
inside it is dominated by a strategy that can be run; the origin belongs to the
set because declining to deploy is always available. The frontier is computed
within each evaluation, never across them: a perfect score on parameter
selection and a perfect score on retrieval are not commensurable. We would report the
frontier on tokens as well as on dollars, since the dollar axis is a function of
a price list that will change after publication.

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
