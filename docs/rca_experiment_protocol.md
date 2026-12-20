# Repère-RCA experiment protocol: retrieval and tool conditions E0-E5

Audience: the lab members who will run, extend or read RCA benchmark
experiments. This document describes the controlled-experiment layer in
`src/repere_suites/rca/bench/` and the configs in `config/rca/`. It describes
the code as it is on branch `feature/rca-evaluation`; where something is
planned rather than implemented, the text says so.

Status, 2026-12-20:

| Item | State |
|---|---|
| Conditions E0-E5, runner, scorer, report | implemented (`bench/experiment.py`, `runner.py`, `scoring.py`, `report.py`) |
| Synthetic five-case development fixture | implemented (`bench/fixture.py`); every case is labelled `synthetic: true` |
| Local model endpoint (Qwen/Qwen3.6-27B on vLLM, bf16) | probed: basic, JSON-schema output, tool round trip, image input, context limit, usage reporting all passed |
| E5 tool loop | verified live once (the model called `fit_clock_drift` and `find_waveform_gaps` correctly); not part of the pilot |
| Retrieval against the real Atlas Graph-RAG API | client implemented (`AtlasHTTPRetriever`), **not tested**: the API is not reachable from the evaluation host. All retrieval so far uses the synthetic mock |
| Expert-authored evaluation cases (private Hugging Face dataset) | loader implemented (`dataset.download_hf`), **not accessed**: no token on the host |
| Pilot (45 responses, synthetic) | defined in `config/rca/pilot.yaml`; its results are harness checks, not research findings (§7) |

Nothing in this document is a benchmark result.

## 1. Research questions

The conditions are designed so that each question below is answered by a
contrast between two conditions that differ in one thing only.

| # | Question | Contrast |
|---|---|---|
| RQ1 | Does retrieved evidence improve answers to instrument and data questions over the model's own knowledge? | E1, E2, E3 vs E0 |
| RQ2 | Which retrieval structure finds the right evidence: lexical, dense, or graph? And does better evidence turn into better answers? | E1 vs E2 vs E3, on retrieval metrics *and* on answer metrics separately |
| RQ3 | How much of the remaining error is retrieval, and how much is the model's reading of good evidence? | E4 (expert-selected evidence) vs E1-E3 |
| RQ4 | Do scientific tools improve numerical answers that require processing attached data (fits, gap search, metadata parsing)? | E5 vs E3 (same graph retrieval; tools added) |
| RQ5 | Does the model abstain when the evidence is insufficient, and does it cite what it was shown rather than invent sources? | abstention and citation metrics in every condition |
| RQ6 | How stable are outcomes across repeated runs, and what does each condition cost in tokens, time and GPU memory? | consistency and cost columns of every condition |

A real answer to any of these needs expert-authored cases (the frozen or
fresh partition, §5) and the real Atlas knowledge base. The synthetic pilot
cannot answer them (§7).

## 2. Conditions and what is held fixed

From `bench/experiment.py` (`CONDITIONS`):

| id | condition | retrieval mode | tools |
|---|---|---|---|
| E0 | base language model | none | no |
| E1 | + keyword retrieval | keyword | no |
| E2 | + vector retrieval | vector | no |
| E3 | + graph retrieval | graph | no |
| E4 | + expert-selected evidence | expert | no |
| E5 | + graph retrieval + scientific tools | graph | yes (`bench/tools.py`) |

What each retrieval mode means, per backend (`bench/retrieval.py`):

| mode | `atlas` backend (real API, untested) | `mock` backend (synthetic) |
|---|---|---|
| keyword | `POST /v1/search`, `lexical_weight=1, vector_weight=0` (Postgres full text) | BM25 over `mock_corpus` |
| vector | `POST /v1/search`, `lexical_weight=0, vector_weight=1` (pgvector cosine, `BAAI/bge-small-en-v1.5`) | hashed bag-of-words cosine; **not** a learned embedding |
| graph | `POST /v1/context` with `graph_hops` and explicit `lexical_weight=0.45, vector_weight=0.55` (hybrid hits as seeds, then neighbours; neighbours carry no text; weights recorded in the record's `params`) | breadth-first walk from entities named in the query |
| expert | `POST /v1/chunks` for the ids the case author selected | the same ids from the mock corpus |

The search query is the question text. In E4 the harness, not the model,
reads `expert_evidence_ids` from `scorer/answers.jsonl` and fetches those
items; the model sees them exactly as it sees retrieved items.

### 2.1 Held fixed, and how

One experiment config has one `model`, one `generation` block, one
`retrieval.k` and `graph_hops`, and one `tool_budget`. `load_config` refuses
any top-level key outside a fixed list and refuses a condition given as a
mapping instead of an id, so per-condition settings cannot be written. The
runner builds one Inspect model object and passes it, with the same
`GenerateConfig` and `epochs`, to every condition (`runner.run_experiment`).

| Held fixed | Where | Enforcement |
|---|---|---|
| model id and HF revision | `model.endpoint` → `config/rca/endpoints.yaml` | one model per run; the runner checks the server lists that model id before starting |
| question set | dataset + optional `ids` | the same filtered list for every condition (image cases are filtered by the model's vision flag, which is the same for all conditions) |
| system prompt | `experiment.SYSTEM_PROMPT` | constant; see the E5 exception below |
| temperature, top_p, max_tokens, seed, thinking mode, timeout | `generation` | single block, applied to all conditions |
| number of evidence items `k`, graph hops | `retrieval` | single block |
| tool-call budget | `tool_budget.max_tool_calls` (the only key `load_config` accepts in `tool_budget`) | used by E5 only, recorded for all |
| answer format and instructions | per question (`answer_instructions`, `answer_format`) | identical across conditions |

What varies: the retrieval mode and tool access. Two further differences are
consequences of tool access and are recorded, not hidden:

- E5's system prompt carries `TOOLS_ADDENDUM` ("You can call scientific tools
  ...") and the user turn carries "Tools accept the file paths listed above."
- E5's tool budget is counted exactly in the solver (`runner._tool_loop`):
  the model generates, at most the remaining number of its tool calls are
  executed (calls past the budget, also within one parallel batch, are
  dropped and counted in `tool_calls_dropped`), and when `max_tool_calls`
  calls have run the model is told so and answers once more with the tools
  removed. Such a row carries `budget_exhausted: true` and the failure reason
  `budget_exhausted:tool_calls`. An Inspect `message_limit` of
  `8 + 2 * max_tool_calls` (`runner.effective_message_limit`, 24 for the
  default budget of 8) is only a backstop; it is recorded in `run.json` as
  `generation.message_limit_backstop`. Any other `tool_budget` key (for
  example `message_limit`) is refused by `load_config`. Caveat: a provider
  that rejects tool history when no tools are offered (possibly Anthropic)
  may fail on the final tool-free turn; vLLM accepts it.

Command-line overrides (`--epochs`, `--conditions`, `--ids`, `--output-dir`,
`--model`) apply to the whole run, never to one condition. `--model`
replaces `model.endpoint` in the config and so changes `config_sha256`.

**Config hash.** `config_sha256` (`ExperimentConfig.hash_basis`) is the
sha256 of a JSON object with three parts: the sha256 of the YAML text as
written (before environment expansion); the effective `epochs`,
`conditions`, `ids` and model endpoint (the `--model` override, else the
file's unexpanded `model.endpoint`); and any other override that is not
`None`. `output_dir` and expanded paths are not part of it, so the same
config run on two hosts has the same hash, and an override equal to the
file's value does not change it. `run.json` → `config` is the expanded
configuration (`cfg.expanded`).

### 2.2 The prompt

Every condition builds the user turn with the same function
(`runner.build_user_content`): question; attached data; evidence block (empty
in E0); answer fields with types and units; answer instructions. Attached
files are rendered as a scientist would see them on first inspection, with
nothing computed (`dataset.render_asset`): MiniSEED as a segment listing,
StationXML as a channel-epoch listing, CSV/JSONL/text verbatim, PDF as
extracted text, each truncated at 6000 characters with a marker. A PNG is
attached as an image only if the model has vision (§6.2). Evidence items are
shown as `[id] title` plus up to 1200 characters, then up to 30 graph
relationships.

### 2.3 E5 tools

`bench/tools.py`: `list_case_files`, `read_stationxml_epochs`,
`fit_clock_drift` (least-squares linear fit of station minus reference time,
chronfix sign convention: Δt > 0 means the station clock is late; a time
without a zone is read as UTC, never in the host's zone),
`find_waveform_gaps` (ObsPy `get_gaps`). Each tool accepts only the asset
paths of the current case and refuses any other path, so a tool cannot read
`scorer/` or another case: the path is resolved (`resolve(strict=True)`),
must be a regular file and must stay inside `inputs/assets/`, so a symlink
out of the dataset is refused. Tool exceptions become Inspect `ToolError`s (the
model sees the error; the sample does not crash) and count against
`tool_execution`.

## 3. Metrics, kept separate

From `bench/scoring.py`. A condition can move one of these without the
others (retrieval can find the right document while the model misreads it; a
model can answer correctly while citing nothing), so they are reported as
separate columns and never folded into one number. `None` means undefined
for that row and is excluded from the mean, not counted as zero.

| Quantity | Metric(s) | Definition | Undefined when |
|---|---|---|---|
| Retrieval accuracy | `retrieval_recall`, `retrieval_precision`, `retrieval_mrr` | gold ∩ retrieved over gold; over retrieved; 1 / rank of first gold item | E0; case has no gold ids; (precision) nothing retrieved |
| Answer accuracy | `answer_accuracy` | mean over answer fields of within-tolerance | abstention cases |
| Numerical accuracy | `numerical_accuracy` | the same, restricted to number, integer and datetime fields | no numeric field |
| Citation correctness | `citation_validity`, `citation_support`, `fabricated_citations` | cited ids that were shown / cited; cited ids that are gold / cited; count of cited ids never shown | nothing cited (counts are always defined) |
| Abstention | `abstention_correct`, `false_abstention`, `missed_abstention` | abstained iff the case requires it | never |
| Tool selection | `tool_selection` | expected tools ∩ called / expected | tools not offered (E0-E4), or no expected tools |
| Tool execution | `tool_execution` | calls without error / calls | no calls |
| Format | `well_formed` | a parseable final JSON answer with every field (or an abstention), and no sample error | never |
| End-to-end completion | `task_success` | `well_formed` and `scientific_score == 1` | never |
| Headline score | `scientific_score` | abstention cases: `abstention_correct`; otherwise `answer_accuracy`, 0 if the model abstained or the answer did not parse | never (except unsupported rows, §6) |

Details that matter when reading the numbers:

- **Field comparison** (`compare_field`). Numbers: the first number in the
  value, accepted if the absolute error is within `max(abs, rel × |ref|)` from
  the case's `tolerance`. The Unicode minus (U+2212) is read as `-`,
  thousands separators (`,`, thin spaces, `_`) followed by exactly three
  digits are removed, and scientific notation (`4.2e-2`) is read; `1,5` is
  still 1. Datetimes: ISO 8601, accepted within `abs_seconds`; a time
  without a zone, or with a trailing `UTC`/`Z`, is UTC (never the host's
  zone). Strings: the reference must appear as a whole token,
  case-insensitive, with a symmetric boundary check (`SYNTH-OBS-120` does
  not match `SYNTH-OBS-120-B`; trailing sentence punctuation is allowed).
  A field fails when the answer also names one of its `distractors` (from
  `tolerance.<field>.distractors` or a top-level `distractors: {field:
  [...]}` in the answer row), so listing every candidate does not pass.
  Tolerances live in `scorer/answers.jsonl`, written by the case author.
- **Parsing** (`parse_answer`). The last JSON object in the response with an
  `answer` or `abstain` key, decoded with a real JSON decoder (braces
  inside strings are handled; an object nested inside the answer object
  never replaces it). Code fences are stripped. Visible reasoning before
  it is allowed.
- **Citations.** Ids listed in the JSON `citations` array, plus bracketed ids
  in the prose that contain `:` or `/` and are not ISO times (so `[1]`,
  `[05:06]` and `[2021-03-04T05:06:07Z]` are not citations). Ids are
  compared as `collection/chunk`: two ids match when they are equal, or
  when one has no collection and the chunk ids are equal, so
  `collA/chunk-1` and `collB/chunk-1` are different documents. Retrieval
  recall, precision and MRR use the same matching. In E0 nothing is shown,
  so every citation is fabricated by definition.
- **E4 retrieval metrics** describe the expert's own selection, not a
  retriever. They are reported but are not compared with E1-E3. In the
  synthetic fixture `expert_evidence_ids` equals `gold_evidence_ids`, so E4
  retrieval recall is 1 by construction.
- **Tool metrics** are defined only in E5.
- **Inspect's own `mean` metric** in the Inspect log is a mean over rows. It
  is not the protocol's number; use `summary.csv` (§4).

### 3.1 Failure reasons

Each row carries at most one `failure_reason`, assigned in this order
(`scoring.failure_reason`, then `runner.rows_from_log`):

| Reason | Meaning |
|---|---|
| `error: ...` | the Inspect sample raised (server error, timeout, ...) |
| `retrieval_error` / `kb_leak` | void rows (§6.1): the retrieval call failed, or the retrieved evidence leaked evaluation material; the model was not called |
| `budget_exhausted:<type>` | the E5 tool budget was spent (`tool_calls`) or an Inspect limit ended the sample (`message`, `time`, `token`, ...). It takes precedence over the format reasons below, which it explains; the scorer's own reason is kept in `scorer_failure_reason` |
| `truncated_max_tokens` | no parseable answer and the model stopped at `max_tokens`: an output-budget failure, recorded apart from a format failure |
| `unparseable_answer` | no parseable answer, other stop reason |
| `missed_abstention` / `false_abstention` | abstained when it should not, or the reverse |
| `missing_fields` | parsed, but an answer field is empty |
| `wrong_value: <fields>` | parsed and complete, named fields outside tolerance |
| `unsupported_modality: ...` | the case needs an input the model cannot receive (§6.2) |

The `truncated_max_tokens` reason exists because a live smoke test with
`max_tokens: 2048` truncated three answers during visible arithmetic; the
pilot uses 8192.

## 4. Repeats and the aggregation unit

`epochs` (config or `--epochs`) runs every case that many times per
condition, through Inspect's epochs mechanism.

With `temperature: 0` and a fixed `seed`, repeats do not sample the model's
output distribution; they measure the run-to-run floor of the serving stack
(batching, kernel nondeterminism). A run with nonzero temperature measures
something different and must say so.

**The aggregation unit is the observation, not the row.** Rows that share an
`observation_id` are not independent: the epochs of one case, and the
transformed variants of one parent case (§5.2) all share it. `report.aggregate`
therefore:

1. keeps the attempted rows (`status` `scored` or `error`); an `error` row
   counts as a failed attempt (`scientific_score` 0, `task_success` and
   `well_formed` false), so a condition cannot look better by failing on its
   hardest cases. `void` and `unsupported_modality` rows are excluded;
2. for each metric, averages the defined values within each `observation_id`
   (across epochs and variants);
3. reports the mean of those observation means (`<metric>_mean`);
4. reports a 95 % percentile bootstrap interval over observation means
   (`repere.reliability.bootstrap_ci`, 2000 resamples, seed 0; observation
   means sorted by `observation_id` first, so the interval does not depend
   on row order), or no interval with fewer than two observations.

Two means are reported for the headline numbers: `scientific_score_mean` and
`task_success_mean` over attempted rows (the primary numbers, errors as 0),
and `scientific_score_mean_completed` and `task_success_mean_completed` over
`scored` rows only, each with its own interval. Latency, tokens and cost
include error rows.

With five observations an interval is wide; that is the correct answer for a
pilot, not a defect. Counts are reported beside every aggregate: `n_rows`,
`n_attempted`, `n_scored`, `n_error`, `n_void`, `n_unsupported`,
`n_observations` (observations with an attempted row),
`n_observations_completed`, `n_epochs`.

Reliability columns: `consistency_outcome` is HAL-style outcome consistency
`(2p − 1)²` per case at a 0.9 pass threshold, averaged over cases with at
least two repeats (`repere.reliability.outcome_consistency`);
`score_sd_across_epochs_mean` is the mean per-case population standard
deviation of `scientific_score` across epochs. Both are computed per
`case_id`, so a variant is a separate case here; this is a statement about
repeatability of one item, not an inference over observations.

## 5. Dataset partitions, seeds and transformations

### 5.1 Layout and partitions

A dataset is a directory with `inputs/` (what the model may see),
`scorer/` (reference answers, tolerances, gold evidence ids, expected tools,
and a sha256 manifest of every other file) and `atlas/` (the knowledge-base
snapshot the cases were authored against), plus a stand-alone stdlib
`validate.py` (`bench/dataset.py`, `bench/templates/validate.py`). The solver
side reads `inputs/`; only the scorer reads `scorer/`. `validate_dataset`
rejects reference keys (`answer`, `reference`, `gold_evidence_ids`,
`should_abstain`, ...) on the input side. Hosted datasets are loaded only at
a 40-hex commit (`download_hf` refuses a branch or tag unless told
otherwise), and the commit, or the manifest content digest for a local
dataset, is recorded as `dataset_revision` on every row.

| Partition | Purpose | Master seed | What is recorded | May be shared |
|---|---|---|---|---|
| `dev` | development, debugging, examples | `DEV_SEED = 20261219`, public in `transforms.py` on purpose | the seed itself | yes |
| `frozen` | private evaluation instances, built once and pinned by content hash | `$REPERE_RCA_SECRET_SEED`, else `$REPERE_SECRET_SEED` (`repere.hidden.resolve_secret_seed`); never a default, never a file in the repository; at least 2**63 | salted `seed_sha256` commitment and `seed_salt` | no |
| `fresh` | new instances per evaluation campaign, against memorisation of the frozen set | OS-random 127-bit (`secrets.randbits(127)` with the top bit set) unless one is supplied (then at least 2**63) | salted `seed_sha256` commitment and `seed_salt`; the seed itself only in `<out>.FRESH_SEED` (mode 600) **beside** the dataset directory, never inside it | no |

The commitment is `sha256("rca.bench|<seed_salt>|<seed>")` with a random
16-byte `seed_salt` recorded next to it (`transforms.seed_commitment`,
`check_seed_commitment`), so whoever holds a seed can show that a rebuilt
partition came from it, without publishing the seed. A frozen or fresh seed
below 2**63 is refused (`WeakSecretSeed`): variant ids are derived from the
seed, and a small seed could be brute-forced from them. A fresh build will
not overwrite an existing `<out>.FRESH_SEED` without `--overwrite`.
`fixture.build_dataset` refuses to write a `frozen` or `fresh` partition (or
its seed file) to any path inside the repository that git would track
(`repere.hidden.ensure_untracked_output`), and writes it owner-only
(directories 700, files 600, under umask 077). For `frozen` and `fresh` the
base cases are not included by default, so `--n-variants` must be positive.

The fixture can build all three partitions, but the cases it builds are
synthetic in every partition. Research-grade frozen and fresh sets will be
expert-authored cases, hosted privately, with the transformations applied to
the authors' physical parameters.

### 5.2 Transformations as physical rules

A transformation acts on the physical parameters of a case (a drift rate, a
gap position, a query date), never on rendered files or on answers
(`bench/transforms.py`). The case builder turns parameters into files and
recomputes the reference answer from them with the same code that produced
the parent's answer; no answer is edited by hand. Each draw is a pure
function of `(parent parameters, master seed)` through
`derive_seed(seed, "rca.bench", name, version, parent_id, index)` (SHA-256,
identical across machines). A variant keeps its parent's `parent_id` and
`observation_id`. Its id is `<parent>-<first word of transform>-v<transform
version>-<8 hex>` (for example `rca-syn-clockdrift-001-linear-v1-1a2b3c4d`),
and the 8 hex characters are derived from the transform version too, so
bumping a transform's version changes every id it produces.
The drawn parameters determine the answer, so they are written to
`scorer/answers.jsonl` only; the question carries the transform name and
version.

| Transform | Case family | What it changes | Draw | Physical check | Why it is meaningful |
|---|---|---|---|---|---|
| `linear_clock_drift` | clock_drift | Δt(t) = offset + drift · (t − t0) of the station clock; the query time | drift uniform ±[0.01, 0.20] s/day, random sign; offset uniform [−1, 1] s; query day uniform integer in [n_days + 5, n_days + 40] | \|drift\| in [0.005, 0.5] s/day | typical free-running ocean-bottom clock drift; the query is an extrapolation, so the answer is not a value in the table |
| `missing_samples` | missing_samples | a contiguous run of missing samples (a telemetry gap) | start uniform over [10 %, 80 %] of the record; length log-uniform [5, 20 % of the record] | gap fits inside the record | from a single dropped packet to a minutes-long outage |
| `deployment_epoch` | deployment | which deployment epoch is asked about, and a date in it | epoch uniform over the station's epochs except the parent's; date uniform, at least 2 days from either boundary | date strictly inside the chosen epoch | the same metadata question against a different sensor installation |

Sign convention for clock error (from chronfix): Δt > 0 means the station
clock is late, so a sample stamped `t_apparent` was recorded at
`t_apparent − Δt`. The fixture's calibration-figure and abstention cases have
no transformation.

## 6. Row status: scored, error, void, unsupported

### 6.1 Status and the void-versus-fail rule

DESIGN.md §3.1 defines *void* (the harness cannot score for a reason that is
not the agent's fault; excluded from aggregates and counted) versus *fail*
(a real zero). The bench runner has four row statuses:

| `status` | When | In metric means | Counted as | DESIGN.md analogue |
|---|---|---|---|---|
| `scored` | the sample ran and was scored, including every wrong, truncated, unparseable, budget-exhausted or mis-abstained answer | yes | `n_scored` | scored (a zero here is a real failure) |
| `error` | the Inspect sample raised a model-side error (context overflow, server error, timeout) | yes in the primary means, as a failed attempt (`scientific_score` 0, `task_success` false); no in the `_completed` means | `n_error` | fail |
| `void` | harness side: the retrieval call failed (`retrieval_error`) or the retrieved evidence leaked evaluation material (`kb_leak`); the model was not called | no; metric fields are `None` | `n_void` | void |
| `unsupported_modality` | the case needs an image and the model has no vision | no (`scientific_score` is `None`) | `n_unsupported` | neither: the model was never asked |

So `truncated_max_tokens`, `budget_exhausted` and `error` rows are failures
of the condition. An `error` row is not always the model's fault (a server
crash can be infrastructure); inspect `failures.csv` and compare the primary
and `_completed` means before trusting a condition with many errors. The
progress line the runner prints per condition calls `report.aggregate` and
prints both means ("over attempted observations (errors as 0)" and
"completed only") with the error and void counts.

**Leakage check per record.** Every retrieval call, for every backend (mock
and Atlas) and every retrieval condition, is checked by
`retrieval.check_record_leakage` against all questions and that case's
answer row (`LeakageIndex`: an 8-token shingle shared with a question; an
evaluation case or observation id; an `rca.bench`/`rca.result` marker; a
reference field name next to its value, or two distinct reference values
of the case; a reference string of 24 characters or more). Flagged items,
graph nodes and edges are dropped and listed in `leak_flags`, and the row
is void `kb_leak`. One reference value alone (for example the installed
sensor's name) is not a leak.

### 6.2 The multimodal claim rule

A result may be described as multimodal only for rows in which the model
actually received the image.

- The runner decides `vision` once per run: from `model.vision` in the
  config if set, else from the model's `config.json` in the local Hugging
  Face cache (a `vision_config` key; `probe.hf_snapshot_info`). It is recorded
  in `run.json` under `model.vision`.
- With `vision: true`, each PNG asset is sent as an Inspect `ContentImage`
  and the logged prompt carries `<image sha256=...>` in its place.
- With `vision: false`, every case whose `modalities` include `image` gets
  `unsupported_modality` rows (one per condition and epoch) and is not sent
  to the model. These rows appear in `failures.csv` and in `n_unsupported`,
  and are excluded from every mean.
- Figures returned by retrieval reach the model as their text (title and
  caption) in the evidence block, never as images. A correct answer that
  used a retrieved figure item is therefore not evidence of image reading.

Caveat: the cache lookup uses `$HF_HOME` (default `~/.cache/huggingface`).
If the runner's environment does not point `HF_HOME` at the cache the server
was started from, a vision model is detected as text-only and its image cases
become `unsupported_modality`. Set `HF_HOME` (it is listed in
`.env.example`) or set `model.vision` explicitly, and check
`run.json` → `model.vision` after a run.

## 7. The pilot

`config/rca/pilot.yaml`, experiment id `rca-pilot-synthetic-v0.1`:

| Setting | Value |
|---|---|
| Dataset | synthetic development fixture, partition `dev`, built from the public seed if absent, under `$REPERE_EVAL_DATA_DIR/datasets/rca_dev_fixture` |
| Cases | 5: deployment (StationXML), clock drift (CSV), missing samples (MiniSEED), calibration figure (PNG), abstention (no asset; station `SYN02` deliberately absent from the knowledge base) |
| Model | endpoint `local`: Qwen/Qwen3.6-27B, HF revision `1cda14dd71a3f47115850eb790f416f165da1cb5`, bf16, vision-language, vLLM 0.35.0, `max_model_len` 32768 |
| Generation | temperature 0, top_p 1, max_tokens 8192, seed 1234, thinking disabled, timeout 600 s |
| Retrieval | `mock` backend (synthetic), k = 4, graph_hops 2 |
| Conditions | E0, E1, E4 |
| Epochs | 3 |
| Responses | 5 cases × 3 conditions × 3 epochs = **45**; `model.vision: true` is set in the config (the endpoint probe confirmed image input for Qwen3.6-27B), so the calibration-figure case is sent with its image |

**The pilot's results are not research findings.** The cases are invented
and generated by code; the knowledge base is a synthetic mock written
alongside them; the reference answers are produced by the same generator
the tools mirror; there are five observations and one model. The pilot checks
that the harness runs end to end, that every metric is computed and
separated as specified, that provenance is complete, and what the
computational cost per condition looks like on this host. The runner writes
the warnings "SYNTHETIC dataset: results are harness checks, not research
findings" and "SYNTHETIC knowledge base (mock Atlas): retrieval numbers do
not describe Atlas" into `run.json`, and every plot carries a synthetic tag.
Any report that quotes pilot numbers must carry the same qualification.

E2, E3 and E5 are left out of the pilot: E2 and E3 on the mock backend test
a hashed bag-of-words and a toy graph, not Atlas, and E5's tool loop was
verified separately.

## 8. Outputs and provenance

Run directory: `$REPERE_EVAL_DATA_DIR/runs/<experiment_id>/<run_id>/`
(default `data/private/runs/...`, gitignored), or `--output-dir`. `run_id` is
a UTC timestamp plus six hex characters. The runner refuses an output path
that git would track (`ensure_untracked_output`) before any work, chmods to
700 only the directories it creates, and sets the run directory to 700 and
its files to 600 at the end.

| File | Content |
|---|---|
| `run.json` | experiment id, expanded config and its sha256 (§2.1), config path; git commit, branch and dirty flag (both `null`, with a warning, when git is unavailable); host id, GPU summary, platform (`repere.provenance.capture_host`); model (endpoint name, model id, HF revision, served `max_model_len`, `served_status` from the vLLM status file, `snapshot_present`, dtype, quantization, sha256 of the safetensors index, vision flag and `vision_source`, pinned flag); generation settings, epochs, `k`, tool budget, `tool_budget_enforcement`, `message_limit_backstop`, `max_connections`; dataset provenance (id, version, synthetic flag, content sha256, HF repo and commit if hosted); knowledge-base identity as the preflighted retriever reports it (backend, synthetic flag, corpus / graph version, `dataset_atlas_build_id`, `version_check`); conditions; per-condition wall clock, GPU peak memory and mean utilisation, Inspect status; warnings |
| `results.jsonl` | one row per (condition, case, epoch), schema `rca.bench.result.v0.1` |
| `results.parquet` | the same rows; nested fields as JSON strings |
| `summary.csv` | per-condition aggregates (§4), no free text |
| `summary_by_case.csv` | per (condition, case) aggregates |
| `failures.csv` | every row that is not `scored` or not `task_success`, with its reason |
| `plots/` | `accuracy_by_condition.png`, `latency_by_condition.png`, `reliability_by_case.png`, `cost_by_condition.png`, `score_by_case.png` |
| `inspect/` | the Inspect JSON logs (full traces) |

Each row of `results.jsonl` carries: experiment and run ids, `timestamp`
(when the sample completed, else when the row was exported),
`sample_started_at`, `sample_completed_at`, `exported_at`, git
commit and dirty flag, model id, revision and endpoint name, inference
config, dataset id and revision, knowledge-base revision and synthetic flag,
condition (id, retrieval mode, tools), `case_id`, `parent_id`,
`observation_id`, task type, modalities, synthetic flag, epoch, status; the
full prompt as text; the retrieval record (query, ranked ids with scores and
text, graph nodes and edges, latency, corpus / embedding / graph versions);
the response; the model name the server reported; tool calls with arguments,
outputs and errors; the per-field reference comparison; every metric of §3;
the stop reason, failure reason and `scorer_failure_reason`;
`budget_exhausted`, `sample_limit` and `tool_calls_dropped`;
`retrieval_error` and `leak_flags`; input, output, total and reasoning tokens;
wall-clock and working time; per-condition GPU peak memory and utilisation;
cost (from `repere_suites.rca.cost` and `pricing/prices.yaml`; local models
are priced as unverified, mockllm runs are not priced); error; and a pointer
to the Inspect log and sample.

Latency and GPU numbers are properties of the host. They are comparable
across conditions within one run, not across hosts. GPU memory is sampled
with `nvidia-smi` once a second on the endpoint's GPUs; vLLM reserves its
memory fraction at start-up, so peak memory mostly reflects that reservation.

A row is reproducible from: the git commit (if `git_dirty` is false), the
config sha256, the dataset revision, the model revision, the knowledge-base
revision, and the generation settings. A dirty tree is recorded with a
warning.

**Checks before a run** (`runner.run_experiment`):

- Every retriever is preflighted (`preflight()`; for Atlas `GET /health` and
  one authenticated search), so a wrong key or an unreachable KB stops the
  run before any model call.
- A non-synthetic KB must report a corpus version (`ATLAS_BUILD_ID`, else
  `/health`); otherwise the run stops unless `retrieval.allow_unversioned_kb:
  true` (warning "UNVERSIONED"). If the dataset records an Atlas build
  (`provenance.atlas_snapshot.build_id`) and the KB's version differs, the run
  stops unless `retrieval.allow_kb_mismatch: true` (warning "KB MISMATCH").
- For a loopback vLLM endpoint, `scripts/rca_serve_vllm.sh` writes
  `$REPERE_EVAL_DATA_DIR/logs/vllm_<port>.json` (schema
  `rca.vllm_status.v0.1`: model id, revision, `max_model_len`, parsers, GPUs,
  pid, start time; removed by `stop`). The runner reads it only if its pid is
  alive. A served revision different from the configured one stops the run;
  a missing file adds the warning "served revision not verified".
- For `local`, a model snapshot missing from `HF_HOME` adds a warning; when
  vision cannot be determined and image cases exist, a warning names them.

## 9. Sensitive data

| What | Rule | Mechanism |
|---|---|---|
| Reference answers, private cases | never in `src/` or git (`docs/holdout_policy.md`) | written under `$REPERE_EVAL_DATA_DIR`; `ensure_untracked_output` for frozen/fresh; `tests/test_no_holdout_in_repo.py` |
| Run outputs | contain prompts and private reference values | mode 700/600; default location gitignored; do not copy run directories into the repository |
| Frozen and fresh seeds | never in a file in the repository; at least 2**63 | environment variable (frozen) or `<out>.FRESH_SEED` (mode 600) beside the dataset directory (fresh); only a salted sha256 commitment is recorded |
| Atlas content | proprietary licence: never commit Atlas rows or responses | retrieval records in `results.jsonl` include retrieved text, so an Atlas-backed run directory is Atlas content and must stay private |
| Credentials | never in configs, logs or results | `config/rca/endpoints.yaml` names environment variables only; `.env` is gitignored, `.env.example` holds names only; `Endpoint.public()` drops secrets before anything is serialised; the probe records the variable name of a key, not the key |
| Paid providers | not called by accident | the runner refuses an endpoint marked `paid` unless the config sets `allow_paid: true` (there is no command-line flag) |
| Leakage into the knowledge base | the evidence shown to the model must not contain evaluation questions, answers, rubrics or earlier outputs | `retrieval.check_record_leakage` on every retrieval record, for every backend (§6.1): flagged items are dropped and the row is void `kb_leak`. For the mock backend the whole corpus is also checked before the run (`assert_no_eval_leakage`). For Atlas the whole build is not checked in advance (only what each call returns), so a leaking build shows up as `kb_leak` rows |

Synthetic content is marked at every layer: the fixture cases
(`synthetic: true`), the mock corpus (station code `XX`, the FDSN test code;
`SYNTH-*` sensors), the mock HTTP service (`"synthetic": true` in every
response and the `X-Repere-Synthetic: 1` header), the run warnings and the
plot tags.

## 10. How to run

All commands from the repository root, in the `rca` pixi environment
(`pixi.toml`, feature `rca`: Inspect AI 0.3.298, ObsPy, pandas, pyarrow,
matplotlib, huggingface_hub, jsonschema, pypdf).

| Step | Command | Needs |
|---|---|---|
| Unit tests | `pixi run -e rca rca-test` | nothing external |
| Build the dev fixture | `pixi run -e rca rca-fixture` | nothing external (the pilot also builds it if absent) |
| Offline harness check | `pixi run -e rca rca-pilot-offline` | nothing external: Inspect `mockllm`, all six conditions, 1 epoch, output to `$REPERE_EVAL_DATA_DIR/runs-offline` (default `<repo>/data/private/runs-offline`; the runner sets this for `--model mockllm` when no `--output-dir` is given, because the pixi task shell does not expand `${VAR:-default}`). The pilot config sets `model.vision: true`, so the calibration image is passed to `mockllm` (which ignores it); scores are meaningless by design |
| Start the local model | `scripts/rca_serve_vllm.sh` | a GPU; vLLM is taken from an existing environment on the host, not from the `rca` env |
| Probe the endpoint | `pixi run -e rca rca-probe` (`rca-connectivity` for reachability of every endpoint) | the endpoint; report to `$REPERE_EVAL_DATA_DIR/probes/` |
| Pilot | `pixi run -e rca rca-pilot` | the local endpoint running and serving the configured model id; the runner stops with a message otherwise |
| Mock Atlas over HTTP | `pixi run -e rca rca-mock-atlas`, then `ATLAS_API_URL=http://127.0.0.1:18001` | nothing external; exercises `AtlasHTTPRetriever` against synthetic content |

Running a different experiment: copy `config/rca/pilot.yaml`, change
`experiment_id`, `dataset` (for a hosted dataset: `source: hf`, `repo`,
`revision: <40-hex commit>`), `conditions` and `epochs`. Keep one config per
experiment; do not edit a config after a run whose results you intend to
report (its sha256 is in `run.json`). Endpoint addresses come from the
environment (`.env`, see `.env.example`), not from the config.

## 11. Relation to DESIGN.md and to `rca/run.py`

This layer adds controlled conditions on top of the existing RCA harness; it
does not replace or change it.

`rca/run.py` runs the golden records (`src/repere_suites/rca/seeds/`, YAML)
through `inspect_tasks.py` with the tier-dispatching scorer and the void
taxonomy, writing `rca.result.v0.1` (`samples.jsonl`, `summary.json`). The
bench runner is a separate entry point with its own schema
(`rca.bench.result.v0.1`) and its own dataset layout. Both share: Inspect AI
for model calls, logs and epochs; `repere_suites.rca.cost` and
`pricing/prices.yaml` for cost; `repere.reliability` for the bootstrap and
consistency; `repere.provenance` for host and model pins; `repere.hidden` for
seeds. `run.py` bootstraps over records; the bench bootstraps over
`observation_id`, which is the same thing when a case has no variants.

DESIGN.md §3.1 sorts RCA records by how truth is established (V1 physics,
V2 execution, V3 reference, V4 judgment). The bench's metrics correspond as
follows; the correspondence is about the *metric*, not a claim that the
synthetic cases reach the tier's standard of truth:

| DESIGN.md tier | Bench counterpart | Status in the bench |
|---|---|---|
| V1 physics (oracle, within-tolerance) | `numerical_accuracy` and `answer_accuracy` with per-field tolerances; the clock-drift and missing-samples families | metric implemented. In the fixture the "oracle" is the generator that made the data, which is weaker than an independent measurement; expert cases built on real data (for example a chronfix-derived clock series) are needed for V1-grade truth |
| V2 execution (run the generated code) | none: the model does not write code here; E5 calls fixed tools, scored by `tool_selection` and `tool_execution` | not in scope of this layer; V2 stays with `rca/run.py` |
| V3 reference (corpus, retrieval and citation metrics, abstention) | `retrieval_recall/precision/mrr`, `citation_validity/support`, `fabricated_citations`, abstention metrics; the deployment and abstention families | metrics implemented; a date-bounded real corpus (Atlas) is not yet connected. nDCG is not computed (MRR and recall@k are) |
| V4 judgment (expert rubric) | none | not implemented; no rubric judge in the bench |

## 12. Open items

- Connect the real Atlas API and record its build id as `kg_revision`
  (`ATLAS_BUILD_ID`; the runner refuses an unversioned real KB). Every
  record is checked for leakage; a whole-build check before a run is still
  not done for Atlas (§9).
- Load expert-authored cases from the private Hugging Face dataset at a pinned
  commit; until then no partition contains non-synthetic cases.
- Second model (a remote Gemma endpoint is declared in
  `config/rca/endpoints.yaml` but not configured).
- E5's final tool-free turn is untested on providers that reject tool
  history without tools (§2.1).
- E2/E3/E5 on real data; a scored E5 run.
