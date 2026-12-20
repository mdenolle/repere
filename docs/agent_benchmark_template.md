# Testing a computational agent on research code: a template

*Worked example: measuring seismic velocity change (dv/v) with codameter.*

This document explains how Repère tests a language model that works like a
research assistant at a terminal: it reads a processing problem, writes and runs
Python, looks at the results, and hands in an answer. The dv/v benchmark is the
worked example. The design is meant to be copied for other scientific codes, so
each choice is explained along with what it guards against. The commands are in
[`dvv_agent_benchmark.md`](dvv_agent_benchmark.md).

Readers are assumed to know seismology and data processing, not machine
learning. AI terms are defined where they first appear and collected in the
[glossary](#glossary) at the end.

---

## 1. What is being measured

Think of a methods exam for a first-year graduate student. They get a
dataset, a workstation with the lab's software, a limited amount of time, and a
question: *"Estimate the daily dv/v from these noise correlations."* They are
graded on how close their curve is to the truth, not on how convincing their
write-up sounds.

The benchmark gives a language model the same exam.

* A **language model** (the "model") is a program that, given text, writes the
  text that most plausibly follows. Large ones can write correct code and reason
  about physics, but they also produce fluent nonsense.
* An **agent** is a language model placed in a loop:

  1. it reads the question;
  2. it writes a piece of code;
  3. the harness runs the code and shows the model the printed output;
  4. the model decides what to do next.

  The loop repeats until the model hands in an answer or runs out of its budget.
  Nothing else distinguishes an "agent" from a plain model.
* The **harness** is the program that runs the exam (here: Repère on top of the
  *Inspect AI* evaluation library). It sets up the workspace, passes messages
  back and forth, enforces the limits, and grades the answer.

Two questions are asked of every model:

| Task | What the model hands in | What it tests |
|---|---|---|
| `param_recommendation` | a processing configuration (frequency band, coda window, estimator, reference) as JSON | judgment: does it pick parameters that suit this setting and these data? |
| `dv/v series` | the daily dv/v curve itself, saved as a file | the whole workflow: inspecting data, noticing problems, processing, checking |

Each task runs under one of two **conditions**. The condition plays the role of
the control in an experiment:

| Condition | What the model can do |
|---|---|
| `no_tools` | read the question and a numerical summary of the data file, then answer once (parameter task only) |
| `agent` | work in the sandbox with Python and a shell, codameter installed, within a budget of tool calls |

The difference between the two conditions measures what working with the data
adds over answering from general knowledge.

## 2. The parts, and where each lives in the code

| Part | What it is | File |
|---|---|---|
| Case recipes | the public synthetic scenarios (volcano, fault zone, groundwater, …) and their known true dv/v(t) | `codameter.golden` |
| Variants | new cases made from the recipes with a seed: new true dv/v, plus one real-world nuisance | `src/repere_suites/dvv/bench/build.py`, `src/repere/seismic_transforms.py` |
| Question text | the briefing, written as one seismologist briefs another | `src/repere_suites/dvv/bench/prompts.py` |
| Workspace | an isolated folder `/work` holding only the data file | `src/repere/bwrap_sandbox.py` |
| Tools | `python` and `bash` inside the workspace, with a call budget; a reference card of codameter functions | `src/repere_suites/dvv/bench/task.py`, `prompts.py` |
| Grader | runs codameter's scoring against the true dv/v (which the model never sees) | `task.py` → `codameter.frugalmind` |
| Models | open-weight models served one at a time on a local GPU, each pinned to an exact version | `config/models/open_models.yaml`, `serve.py` |
| Runner | loops over models, conditions and tasks; writes the results table, summaries and figures | `src/repere_suites/dvv/bench/run.py`, `plots.py` |

## 3. The workspace (sandbox)

A **sandbox** is a walled-off part of the computer where the model's code runs.
It gives four guarantees:

1. **No peeking.** The answer (the true dv/v, the case recipe, the seed) is on
   the same machine but not visible inside the sandbox. The model's code sees
   the system libraries, its own Python installation, and `/work`, nothing else.
   Your home folder and the private evaluation data do not exist from inside.
2. **No internet.** The model cannot download a solution, call another model, or
   send data out.
3. **No damage.** The code runs as you, but it can only write in `/work` and a
   scratch `/tmp`, both erased after each case. Memory and file size are capped
   (16 GB and 2 GB by default); a runaway computation fails instead of taking
   down the machine.
4. **Same tools for everyone.** The Python inside is its own environment (the
   `agent` environment in `pixi.toml`): numpy, scipy, pandas, xarray, matplotlib,
   ObsPy and codameter at a pinned commit. Every model gets exactly this toolbox,
   and the environment's lock file is recorded with the results.

The sandbox is built with **bubblewrap**, the program Flatpak uses to isolate
desktop applications. Docker would also work, but it needs administrator rights
to start on this server, and bubblewrap does not. Check the walls at any time:

```
pixi run -e rca dvv-sandbox-check
```

This runs a probe inside the sandbox and reports four checks:
- network blocked;
- private data invisible;
- nothing of the home folder visible;
- files written in `/work` come back out.

## 4. Tools, budget, and handing in

The agent has two **tools**, meaning functions the model may ask the harness to
run:

* `python(code)` runs a Python script in `/work` and returns what it prints;
* `bash(cmd)` runs a shell command.

There is also `answer_file_check()`, which reports whether the answer file exists
and is readable (`/work/dvv.npy` for the series task, `/work/config.json` for the
parameter task).

**Budget.** Each case allows a fixed number of tool calls (20 by default). Once
the budget is spent, every further call returns *"Tool budget used up: hand in
your answer now."* There are also two backstops: a cap on the number of messages
and a wall-clock limit per case (30 min). The budget makes models comparable (a
model that explores forever is not rewarded for it) and keeps the experiment's
cost predictable.

**Handing in.** Both tasks are handed in as a file:
- the series answer is `/work/dvv.npy`, one value per day, NaN for days without
  an estimate;
- the parameter answer is `/work/config.json`.

The model is told to save a first version early and overwrite it as it improves.
A model that runs out of calls is then graded on its last saved file, just as a
student who runs out of time hands in their last draft. The final message is
graded only if there is no readable file, and every result records which of the
two was graded.

This rule came from trial runs. In the first, a model used its whole series
budget exploring and never saved anything. Later, in the public-case sweep, the
4 B model kept calling tools after its budget ran out and never wrote its
parameter answer. Without the file rule, those runs measured how well the model
followed the stopping instruction, not its processing judgment.

**Output cap.** Each tool result the model sees is cut after 4 KB, and the
model is told so. Every printed result stays in the conversation, and the
conversation must fit in the model's context window (32,768 tokens here). In the
public-case sweep, the 4 B model printed whole arrays until its conversation
overflowed and the request failed. A context overflow is recorded as its own
failure reason, `context_overflow`.

**Reference card.** The question ends with a short card listing codameter's main
functions and their exact signatures (`run_pipeline(ccfs, t, fs, cfg, eps_max)`,
the configuration keys, what to do about missing days). Without the card, the
first trial model spent its calls guessing import paths. The card is the same
for every model and every case, so it changes how hard the exam is but not the
comparison between models. If you change the card, record it as a new benchmark
version.

## 5. Hidden data without a hidden recipe

**The problem.** The public cases are on the internet, so a model may have seen
them, or discussions of them, while it was being trained. A score on public
cases can then measure memory rather than skill. This is called
**contamination**.

**The fix.** Keep the recipes public and generate new instances from a secret
seed, like an exam with the same questions but new numbers. Every variant:

1. draws a new true dv/v(t) from the recipe: amplitude ±35 % (log-uniform),
   shifted onset, new noise seed and SNR (`DVVGenerator.make_variant`); and
2. adds exactly one real-world problem, cycling through:

| Nuisance | What it imitates | What a careful processor should do |
|---|---|---|
| `none` | clean data (the reference variant) | the textbook processing works |
| `white_noise` | poorer convergence of the correlations | longer stacks, a narrower band |
| `colored_noise` | 1/f noise, or noise inside the measurement band (a local source) | look at the spectrum; move the band |
| `time_shift` | a station clock jump and a clock drift | notice that both branches move the same way (a velocity change stretches them in opposite directions); measure on both branches or correct the timing |
| `channel_gaps` | outage days; one station pair dead for part of the record | find the NaN days, process around them, return NaN where there is no data |
| `amplitude_variation` | daily gain changes and seasonal amplitude modulation | normalise amplitudes; stretching is insensitive, raw-amplitude methods are not |

None of these changes the medium, so the true dv/v stays the reference. Their
parameters are drawn from documented ranges (`repere/seismic_transforms.py`) and
recorded with each case, so every case can be audited and rebuilt.

**Solvability check.** A variant is kept only if the textbook processing still
recovers better than "no change" on it. The exceptions are gaps and clock
shifts: there the textbook processing is expected to fail, and the agent has to
notice the problem. This check rejects cases that nobody could solve.

**Three partitions.** Each partition has its own master seed:

| Partition | Seed | Use |
|---|---|---|
| `dev` | public (`20261219`), written in the code | develop and debug agents; share freely |
| `frozen` | secret, at least 2^63, never written anywhere | the test set reported in papers |
| `fresh` | new secret for a one-off run | checks whether frozen scores have leaked |

The dataset records only a salted fingerprint of a secret seed (a SHA-256
commitment), never the seed. If you keep the seed in a safe place, the set can
later be rebuilt and checked against the fingerprint. Pass the seed through the
environment variable `REPERE_DVV_SECRET_SEED`, not on the command line: command
lines show up in the process list and in shell history.

**Variants are not independent observations.** Six variants of the volcano
recipe are six readings of *one* scientific scenario, not six scenarios. All
averages and confidence intervals are therefore computed over *observations*
(recipes): variants are first averaged within their recipe. Counting variants
separately would overstate how much the data tell us (pseudo-replication).

## 6. Scoring

Because the data are synthetic, the true dv/v(t) is known exactly, and the
grade is a physical error rather than a judgment.

1. Compute the RMS error between the answer and the truth over the days the
   answer covers. A constant offset is ignored: both are referenced to the mean
   of their first 20 % of valid days.
2. Convert the error to a score between 0 and 1:
   * **1** if the error is at most the *target*: what the textbook processing
     achieves on the clean version of this case, plus the recipe's tolerance
     (at least 5 × 10⁻⁵ in dv/v);
   * **0** if the error is no better than a useless answer: "dv/v = 0 every day"
     for the series task, or six times the target for the parameter task
     (whichever is larger, and never below 3 × 10⁻³);
   * linear in between.
3. For the series task, an answer covering less than 90 % of the days that have
   data scores 0, so a model cannot win by answering only the easy days.

A configuration that crashes codameter, or an answer that cannot be read,
scores 0 with an explicit reason (for example `crash: window outside data`).
That distinguishes "wrong" from "broken" in the results.

**The textbook baseline.** Every case also records the score of the textbook
processing on the transformed data (`textbook_score`). It answers the question
"is the agent better than following the manual?" When the textbook score is
high, the nuisance was harmless; when it is low, the case rewards noticing the
problem.

**Success.** A response *succeeds* when its score is 1: it matched textbook
quality on clean data despite the nuisance. The mean score and the success rate
are both reported, with bootstrap 95 % confidence intervals over observations.

## 7. Comparing models fairly

**Pinning.** Every result row records:
- the exact model weights (a 40-character Hugging Face commit);
- the dataset content fingerprint (SHA-256 of every file);
- the harness code commit and whether the tree had uncommitted changes;
- the codameter commit;
- the sandbox environment's lock file;
- the generation settings.

Change any of these and you have a different experiment.

**Same conditions for every model.**
- All models run with temperature 0. Temperature is the randomness of word
  choice; 0 means always take the most likely word.
- All use the same seed, the same budget, the same prompt and the same
  reference card.
- "Thinking" modes are switched off for every model. Some models can write a
  long hidden draft before answering; mixing models that do with models that
  don't would confound model size with a different procedure. A thinking-on
  sweep is a separate experiment.

**Size sweep.** Each family is tested from about 4 B to about 30 B parameters
(see `config/dvv/agent_pilot.yaml`):

| Family | Sizes |
|---|---|
| Qwen | 4, 9, 27 B |
| Gemma | 4, 12, 31 B |
| Olmo | 7, 32 B |

Within a family the training recipe is similar, so the slope of score against
size is interpretable. Across families it is not. Olmo is included because its
training data and code are published, which matters for contamination
arguments.

**One model at a time.** The runner starts one model on the evaluation GPU,
runs every case, stops it, and moves to the next. Nothing runs in parallel on
the GPU, and the jobs of other users on other GPUs are never touched.

**Repeats.** With temperature 0 a model is nearly, but not exactly,
deterministic (GPU arithmetic is not perfectly reproducible). Set `epochs: 3` to
run every case three times. The summaries then report the spread between repeats
of the same case.

## 8. Adapting the template to another code

To test agents on another research code (say, a receiver-function inversion,
a phase picker, or a GNSS time-series tool), replace these pieces and keep the
rest:

1. **Cases with known answers.** You need a generator of realistic data with a
   known truth (synthetics), or real data with a trusted reference. Write a
   function `recipe → (observed data, truth)`.
2. **What the agent receives.** Save *only* what a practitioner would get (here
   `observed.npz`: correlations, lag times, days, sampling rate). Check that
   nothing in it, or in the installed code, can reconstruct the truth. With
   codameter, for example, the recipe file plus `golden.generate` would recreate
   the truth, so the recipe is never placed in the sandbox.
3. **Nuisances.** List the problems real data have for this method and write each
   as a seeded transform with recorded parameters (`seismic_transforms.py` is
   the pattern: `draw` picks parameters, `apply` is deterministic). Add a
   solvability check.
4. **Grading.** Express the error in physical units. Anchor the scale with a
   *target* (the best a standard method reaches on clean data) and a *useless*
   answer (a trivial guess). Make crashes and unreadable answers score 0 with a
   reason.
5. **The toolbox.** Add the code and its dependencies to the `agent` environment
   in `pixi.toml`, pinned to a commit. Write a one-page reference card with the
   main functions' exact signatures.
6. **The question.** Brief the agent as you would a colleague: the setting, the
   data layout, the answer format, the budget, "save early". Store the question
   in the dataset so it is versioned with it.
7. **Build, validate, run.** `build.py`, `task.py` and `run.py` are short. Copy
   them and change the dataset-specific lines (case generation, scoring call,
   answer file).

Before trusting a new benchmark, run three checks:

- **A perfect answer scores 1 and a useless one scores 0.** The test
  `test_scorer_functions_reward_truth_and_reject_garbage` does this.
- **Nothing in the agent's inputs contains the answer.** The test
  `test_inputs_carry_no_truth` checks this.
- **Read a few complete transcripts.** You will find instructions that were
  misunderstood, functions that crash, and ways to score well without doing the
  work. All three happened while building this benchmark (section 9).

## 9. What went wrong while building this, and the fixes

| Symptom | Cause | Fix |
|---|---|---|
| A sensible configuration scored 0 | codameter's MWCS window extended past the lag range and crashed; the crash was graded as a wrong answer | codameter now clips the window to the data and reports the reason (branch `fix/eval-robustness`) |
| The agent spent many calls on import errors | `import codameter` does not expose `codameter.deviations` | reference card with exact import lines |
| The agent ran out of calls and handed in nothing | the answer was only written at the end | "save a first estimate early"; the grader reads the last saved file |
| Gaps made the textbook processing return all-NaN | `run_pipeline` does not skip missing days | the card says so; the gap cases test whether the agent notices |
| A clock jump barely changed the textbook result | stretching on both branches cancels a uniform time shift to first order | kept as a finding: `time_shift` tests whether the agent recognises the problem, not whether it can rescue a fragile method |
| The agent could have regenerated the truth | the case recipe file plus `golden.generate` reproduces the truth | the agent receives only `observed.npz` |

## 10. What the results can and cannot say

**They can say:**
- how often each model, at each size, with or without tools, recovers dv/v as
  well as the textbook method does on clean data;
- which nuisances defeat which models;
- whether the tools help.

**They cannot say:**
- how a model would do on real field data. These are synthetic correlations
  with one nuisance at a time; real data have several at once, and unknown
  ones;
- that a model "understands" coda-wave interferometry. The grade is on the
  answer, not the reasoning. Read transcripts before claiming anything about
  reasoning;
- anything about images. These models receive arrays and text only, so no claim
  about reading figures is supported.

Development-set (`dev`) results are for debugging the harness. Report `frozen`
results, built with a secret seed after the agents and prompts are final.

## Glossary

| Term | Meaning here |
|---|---|
| language model, model | a program that writes the most plausible continuation of a text; here an open-weight model running on our GPU |
| open-weight | the model's parameters (weights) can be downloaded and run locally |
| parameters (4 B, 27 B …) | the number of adjustable numbers in the model, in billions; a rough measure of capacity |
| prompt | the text given to the model: the question plus instructions |
| agent | a model in a loop of writing code, running it and reading the output |
| tool, tool call | a function the model may ask the harness to run (`python`, `bash`), and one such request |
| sandbox | an isolated workspace where the model's code runs, with no network and no access to the answers |
| harness | the program that runs the test: sets up, passes messages, enforces limits, grades |
| condition | an experimental setting (with tools, without tools), like a treatment group |
| epoch | one complete pass over all cases; several epochs repeat each case |
| temperature | randomness in the model's word choice; 0 means always choose the most likely |
| thinking mode | an option where the model drafts privately before answering; off here |
| contamination | the test material (or its answers) appeared in the model's training data |
| seed | the number that fixes a random-number generator, so a "random" draw is reproducible |
| commitment (SHA-256) | a fingerprint that proves later which secret was used, without revealing it |
| served model, vLLM | vLLM is the program that loads model weights on the GPU and answers requests from the harness on a local port |
| Inspect AI | the open-source evaluation library Repère builds on; it runs the loop and writes a log of every message |
| transcript, log | the full record of a case: every message, code cell, output and the grade |
