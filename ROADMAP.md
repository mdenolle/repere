# Repère roadmap

## Scientific goal

Which changes make a small model useful for a geophysical research task on fresh observations? Repère starts with earthquake catalog building and subsurface monitoring. For each task, reproduce the public benchmark, generate physically defensible private variants at evaluation time and compare **weights, instructions and tools** on the same observations. Report the unit of evidence, from a single decision to a complete workflow.

The [scientific audit](docs/scientific_audit.md) records what exists, what the parent studies support and what would change our conclusions. The [benchmark strategy](docs/benchmark_strategy.md) governs new imports. The [manuscript](paper/manuscript.md#prospective-study-of-task-specific-edits) describes the prospective experiment. December 2026 priorities below supersede the implementation order in the historical issue list.

## Progress on 27 December 2026

The first local validation pass grouped the verification examples, replayed the shifted-window pilot by earthquake and calibrated added noise on 12 traces and three dv/v histories with their zero-change controls. This work is on a separate validation branch. The [audit update](docs/scientific_audit.md#development-update) records its limits. Review the background images and replicate null trends before fixing the live noise doses.

**Next comparison.** Test whether the dv/v edit adds value over a fixed-reference stretching rule. Freeze the rule before scoring and compare the base, the same base with explicit guidance, a deterministic override of its answers and a dedicated edit. Include valid cases where other choices work better. Keep the public development scores separate from the sealed evaluation.

## Development priorities

1. **Freeze the public reference and the splits** ([P2.3](https://github.com/mdenolle/repere/issues/8), P3.5). Deliver a source and scoring record per task, including rights, revisions, parent metrics, modality, reference outputs and departures. Reconcile AgentSeismo label versions and duplicate events. Resolve the two codameter pins and verify sign, units, zero change and a known injection. Allocate fitting, selection, calibration and sealed evaluation groups before deriving prompts or weights. Reserve fresh source events for independent-event claims.
2. **Validate private generation** ([P3.3](https://github.com/mdenolle/repere/issues/13)). Reconcile [the picking pilot](https://github.com/mdenolle/repere/pull/68) with the merged tool runner. Check identical controls, shifted labels, source isolation, event-level intervals and private replay. Extend dv/v generation to branch from one frozen history per pair. Run the offline checks in the [physical study](docs/physical_perturbations.md) before the 672-case screening stage. This study calibrates observation stress separately from editing.
3. **Prepare two independent development paths.** Start a Qwen3.5-4B event-verification edit from the generic checkpoint using training events only. Compare it with expert instructions and instructions distilled from training traces. Obtain expert review of newly rendered evidence before hidden verification. In parallel, archive the 9B dv/v fitting recipe and restore usable 4B daily outputs on development data. Define separate parameter and series targets. Start each 4B edit from the pristine 4B checkpoint. Keep the Atlas edit as a cross-task control. Require reproducible edit manifests and a successful unchanged-weight replay.
4. **Run the first matched comparison.** Freeze one target, one prompt/tool setting, an effect worth detecting, allowable harms, sample size and cost budget on development data. Compare the generic and edited checkpoints on public and sealed pairs. For verification, score real-event precision and recall, balanced accuracy and missing verdicts. If new verification evidence cannot be validated, keep that arm public and use the first validated paired task for the hidden comparison. Advance only on scientific gain with acceptable coverage and collateral effects.
5. **Expand and publish** ([P3.4](https://github.com/mdenolle/repere/issues/14), P3.6). Enable matched guidance on both weight conditions. Cross the three instruction and three tool settings where inputs permit, then compare against a fixed method, a larger model and a matched distilled student where available. Publish null results and failures too. Separate practice, private variants and independent sources by method. Extend to a complete catalog or monitoring workflow with an independently scored final product before making workflow claims.

## Historical infrastructure plan

The phases below track the original AstaBench and InspectAI alignment issues under the `astabench-alignment` label.

## Phases

- **Phase 1 — Quick wins.** No architectural risk. Adds AstaBench-style
  metadata, splits, and Pareto framing to the existing framework. ~1 week
  total if done sequentially.
- **Phase 2 — Medium changes.** Substrate-level: adopt InspectAI as the eval
  loop, ship a pinned sandbox, version the data, build a real multi-step
  agent baseline. ~3–4 weeks.
- **Phase 3 — Larger pivots.** Submit STA/LTA as an `inspect_evals`
  benchmark, scale the truth set to ~50 events, hide the test split,
  reframe the leaderboard around skill-lift. ~6–8 weeks. Added in October
  2026: evaluate every model on every suite with a size ladder on the GPU
  host (P3.6), and take RCA golden items from RCA Atlas (P3.7).

### Phase 2 execution order

After P2.1 (InspectAI substrate) and P2.4 (ReAct baseline) shipped together
as a stacked pair, the remaining Phase 2 items should land in this order:

1. **P2.2 · Pinned sandbox Dockerfile** — next. P2.4 made this urgent:
   the ReAct agent now runs model-generated code through `python_session`
   on every step, so the "whatever Python the host has" sandbox is a
   real reproducibility risk across contributors.
2. **P2.5 · Align JSONLTelemetry with InspectAI's log format** — quick
   S-effort polish; stacks cleanly on P2.1; makes `inspect view` work
   against existing logs.
3. **P2.3 · Move large goldens to DVC or HuggingFace** — defer until
   P3.2 expands the truth set past ~25 events. Premature today (6 events,
   4 plot goldens fit fine in git); the ROADMAP item itself already
   flags this as `Depends on P3.2`.

## Tracking conventions

- **Milestones**: `Phase 1 — Quick wins`, `Phase 2 — Medium`, `Phase 3 — Pivots`.
- **Labels**: `astabench-alignment`, plus one `area:…` label and one `effort:S|M|L` label.
- **Project board**: simple Kanban (Backlog / Up next / In progress / Done) filtered to `astabench-alignment`.
- **Issue template**: [`.github/ISSUE_TEMPLATE/roadmap_item.yml`](.github/ISSUE_TEMPLATE/roadmap_item.yml).
- **Bootstrap**: `bash scripts/create_roadmap_issues.sh` creates labels, milestones, and all issues at once (requires `gh` CLI authenticated).

Each item below uses the structure:

> **Goal** · one-liner.
> **Why** · short paragraph linking to the AstaBench standard it tracks.
> **Deliverables** · the files/tests/code that prove it's done.
> **Acceptance** · observable criteria (test names, leaderboard fields, etc.).
> **Effort** · S (≤1 day), M (2–5 days), L (≥1 week).
> **Depends on** · earlier roadmap items, if any.
> **Tracking** · GitHub issue ref (filled in once the bootstrap script has run).

## Phase 0 — Current state (delivered, for reference)

These shipped during the bring-up sessions and are the baseline this roadmap
builds on:

- Framework primitives: `BudgetGuard`, `JSONLTelemetry`, `AnthropicAdapter`,
  `OpenAICompatAdapter`, `EchoAdapter`, `FrugalRouter`, `LeaderboardRunner`.
- 13-model registry at `config/models.yaml` (nano/small/medium/big/cloud).
- 4 skills with full Anthropic Agent Skill frontmatter + manifest binding
  skills to suites.
- Parametric `(prompt, gold)` fixtures for 4 suites under `tests/fixtures/`,
  protected by drift tests.
- Canonical plot recipe + 2 public + 2 private synthetic plot goldens.
- Static GitHub Pages site with main leaderboard + skill-lift table.
- 97 deterministic tests; offline notebook; offline `scripts/demo_small_models.py`.

---

# Phase 1 — Quick wins

## P1.1 · Add `split` and `visibility` to `events.yaml`

> **Goal** Tag every event as `split: validation | test` and
> `visibility: public | private`. Suites emit only the requested subset.
>
> **Why** AstaBench ships every benchmark with `validation` and `test` splits
> (e.g. `astabench/discoverybench_validation`). Repère currently has one
> bucket, so any model that overfits to `nisqually-2001` looks great forever.
>
> **Deliverables**
> - New required fields on every event in `events.yaml`.
> - `_load_events(split=…)` in `items.py`; `EVENTS_PATH` honours
>   `REPERE_STALTA_SPLIT` env var.
> - Fixture dumper writes `tests/fixtures/sta_lta.<suite>.<split>.json`.
> - Suite tests parameterised on split.
>
> **Acceptance**
> - `STALTAIntentExtractionSuite(split="validation").items()` returns 2
>   events; `split="test"` returns 4.
> - Drift test passes for both splits.
> - `events.yaml` schema doc updated.
>
> **Effort** S
> **Depends on** none
> **Tracking** branch `p1-1-events-yaml-split` · issue _(file with `bash scripts/create_roadmap_issues.sh --only P1.1` and link here)_ · status: implementation complete on branch, awaiting issue file + PR

## P1.2 · Add `cutoff_date` per event

> **Goal** Record the date past which a retrieval-augmented agent must not
> query (catalogs, papers, network status pages).
>
> **Why** AstaBench enforces date cutoffs on its literature-search tools so
> tasks remain valid as new content appears. We don't have RAG agents yet,
> but recording the field now means we don't have to retrofit later.
>
> **Deliverables**
> - `cutoff_date: YYYY-MM-DD` field on every event.
> - Default in YAML loader: `origin_time + 7d` for positive cases,
>   `origin_time - 1d` for negative cases.
> - Pass-through field in fixtures and skill prompts.
>
> **Acceptance**
> - Every event has `cutoff_date`.
> - A new test verifies the default rule for a synthetic event.
>
> **Effort** S
> **Depends on** P1.1 (so we don't churn the YAML twice)
> **Tracking** branch `p1-2-cutoff-date` (stacked on `p1-1-events-yaml-split`) · issue _(file with `bash scripts/create_roadmap_issues.sh --only P1.2`)_ · status: implementation complete on branch, awaiting issue file + PR

## P1.3 · Add `openness` and `toolset` metadata to leaderboard rows

> **Goal** Every row on the static leaderboard declares which AstaBench
> openness and toolset category it falls into so two rows aren't compared
> apples-to-oranges.
>
> **Why** AstaBench requires both at submission time and shows them on the
> leaderboard. Without them, a "raw GPT-4o" row and a "ReAct + custom
> sandbox" row look equivalent and aren't.
>
> **Deliverables**
> - New columns in `LeaderboardRow`: `openness`, `toolset`.
> - `models.yaml` cards gain a `metadata.openness` (open-weight / open-source / closed-api / closed-ui).
> - `build_site_data.py` emits both fields; defaults `toolset: standard`.
> - HTML adds two columns; CSS for category pills.
> - `tests/test_site_data.py` asserts every row has both.
>
> **Acceptance** Leaderboard JSON, leaderboard HTML, and skill-lift JSON
> all carry the two fields.
>
> **Effort** S
> **Depends on** none
> **Tracking** branch `p1-3-leaderboard-metadata` · status: implementation complete on branch, awaiting issue file + PR

## P1.4 · Cost-vs-quality Pareto chart on the leaderboard

> **Goal** Add a scatter chart to the static site that puts cost on one axis,
> quality on the other, and draws the Pareto front.
>
> **Why** This is Repère's whole thesis, but the current leaderboard
> ranks primarily by score. A Pareto plot shows budget-conscious choices at
> a glance and matches AstaBench's framing of cost as a first-class axis.
>
> **Deliverables**
> - Chart.js inline (the only allowed external CDN per the artifact rules
>   we set in earlier sessions).
> - New `<canvas>` panel in `index.html`.
> - `app.js` computes the front client-side from `leaderboard.json`.
>
> **Acceptance**
> - Chart renders for every leaderboard row.
> - Pareto front is highlighted; non-Pareto rows are faded.
> - `tests/test_site_data.py` adds a smoke test that the chart panel is
>   present in the HTML.
>
> **Effort** M
> **Depends on** P1.3 (cost units are now standardised across rows)
> **Tracking** _(issue not yet filed)_

## P1.5 · LLM-judge fallback for the report scorer

> **Tracking** branch `p1-5-judge-fallback` (off main) · status: implementation complete on branch, 20 new tests, 169 total passing
>
> **Goal** When the lexical report scorer returns < 0.5, optionally route to
> an LLM judge with a tight rubric.
>
> **Why** AstaBench's scorers escalate from deterministic to LLM-judge for
> open-ended outputs. Our report scorer is purely lexical and misses
> well-written but novel phrasings. Keep the lexical scorer authoritative
> by default; the judge is an opt-in.
>
> **Deliverables**
> - `make_report_scorer(judge_adapter=None, judge_threshold=0.5)`.
> - Judge prompt under `src/repere_suites/sta_lta/judge_prompts/`,
>   pinned and tested for shape (not output).
> - Off by default; CI never calls the judge.
>
> **Acceptance**
> - When `judge_adapter` is supplied and lexical < 0.5, the scorer calls it.
> - When omitted, behaviour is byte-identical to today.
> - New unit test mocks the judge and asserts the threshold logic.
>
> **Effort** M
> **Depends on** none
> **Tracking** _(issue not yet filed)_

---

# Phase 2 — Medium changes

## P2.1 · Adopt InspectAI as the substrate

> **Tracking** branch `p2-1-inspect-substrate` (off main) · status: implementation complete on branch, 14 new tests, 189 total passing. `python -m inspect_ai list tasks src/repere_suites/sta_lta/inspect_tasks.py` discovers all 5 tasks.


> **Goal** Convert each STA/LTA suite to an `inspect_ai.task.Task` with
> `Sample(input=prompt, target=gold, metadata=…)` records and an
> `@scorer`-decorated wrapper around our existing scorers.
>
> **Why** Adopting InspectAI gets us:
> - free `inspect view` log inspection;
> - a real `TaskState` so we can support multi-step agents that call tools;
> - compatibility with AstaBench's submission tooling and any future
>   `inspect_evals` listing.
>
> The cost is reorganising the suite layer; scorers, sandbox, and skills
> all carry over unchanged.
>
> **Deliverables**
> - `src/repere_suites/sta_lta/inspect_tasks.py` exposing five `@task`
>   functions.
> - Scorer wrappers that call our existing `make_*` scorers.
> - `EvalRunner`, `LeaderboardRunner`, and `BudgetGuard` adapted to use
>   Inspect's run loop, or wrapped to coexist.
> - Optional `inspect_ai` dep behind an `eval` extra in `pyproject.toml`.
>
> **Acceptance**
> - `inspect eval repere/sta_lta_intent_extraction --solver generate
>   --model openai/gpt-4o-mini --limit 1` runs end-to-end.
> - `inspect view logs/*.eval` opens a usable log.
> - Existing 97 tests still pass.
>
> **Effort** L
> **Depends on** P1.1, P1.2, P1.3
> **Tracking** _(issue not yet filed)_

## P2.2 · Pinned sandbox Dockerfile

> **Goal** A single image used by every code/plot/trigger task with
> `obspy`, `matplotlib`, `numpy`, `scikit-image`, `pyyaml` pinned to known
> versions.
>
> **Why** Today the sandbox is `subprocess.run(sys.executable, …)` against
> whatever the host has. AstaBench publishes a Dockerfile and runs every
> task inside it, which kills the entire "works on my machine" failure
> mode and makes scoring reproducible.
>
> **Deliverables**
> - `docker/sandbox.Dockerfile` with pinned deps.
> - `src/repere_suites/sta_lta/sandbox.py` learns to dispatch to the
>   image when `REPERE_USE_DOCKER_SANDBOX=1`.
> - CI builds and caches the image.
>
> **Acceptance**
> - Plot and code suites pass identically with and without
>   `REPERE_USE_DOCKER_SANDBOX`.
> - The image is published as a GHCR artifact on tag.
>
> **Effort** M
> **Depends on** P2.1 (so the Inspect runner is the integration point)
> **Tracking** Branch `p2-2-docker-sandbox` off main. Shipped:
> `docker/sandbox.Dockerfile` (python:3.10-slim-bookworm + pinned numpy /
> scipy / matplotlib / scikit-image / obspy / PyYAML), `docker/README.md`,
> `.github/workflows/sandbox-image.yml` (build on PR, push to GHCR on tag
> + main with buildx GHA cache), `.github/workflows/sandbox-parity.yml`
> (dual job runs the suite under `REPERE_USE_DOCKER_SANDBOX=0` and `=1`),
> a refactored `src/repere_suites/sta_lta/sandbox.py` with a clean
> `_run_snippet_host` / `_run_snippet_docker` split dispatched via
> `_docker_requested()`, `tests/test_docker_sandbox.py` (23 dispatch /
> command-construction / error-path tests, all green without Docker
> installed) and `tests/test_sandbox_parity.py` (deterministic-snippet
> end-to-end test that runs under both backends and asserts identical
> artefact bits; docker leg auto-skips when the daemon isn't reachable).
> Full sweep: **199 passing, 1 skipped** (was 189 before P2.4 + 24 new in
> P2.2). Default behaviour unchanged — host Python path runs identically
> to pre-P2.2 when `REPERE_USE_DOCKER_SANDBOX` is unset.

## P2.3 · Move large goldens to DVC or HuggingFace

> **Goal** Public PNG goldens are tracked outside git once the truth set
> exceeds ~25 events.
>
> **Why** AstaBench uses DVC + a gated HuggingFace dataset. With 50+ events
> and SSIM-checked PNG goldens at ~100 KB each, git history bloats fast.
>
> **Deliverables**
> - DVC config tracking `data/golden/` and the private equivalent.
> - Public goldens published as a HuggingFace dataset
>   `your-org/repere-stalta` (mirrors AstaBench's pattern).
> - `scripts/build_plot_goldens.py` learns `--push` for DVC remote.
>
> **Acceptance**
> - Cloning the repo no longer downloads PNGs by default.
> - `dvc pull` (or `huggingface-cli download`) hydrates them.
>
> **Effort** M
> **Depends on** P3.2 (only worth it once the truth set is bigger)
> **Tracking** _(issue not yet filed)_

## P2.4 · Ship a real multi-step agent baseline

> **Goal** A ReAct-style baseline solver that has access to
> `python_session`, `fdsn_get_waveforms`, and `record(...)` as tools, so
> we can benchmark frontier coding agents not just frontier completion
> models.
>
> **Why** Everything we benchmark today assumes single-shot prompt →
> completion. AstaBench's `ReAct` and `smolagents` baselines are the
> reference comparison for code/data tasks; without one we can't claim
> our coding scores are real.
>
> **Deliverables**
> - `src/repere/agents/react.py` (or InspectAI-native solver after P2.1).
> - Tool wrappers for FDSN fetch and the existing sandbox.
> - Documented baseline run in `notebooks/03_react_baseline.ipynb`.
>
> **Acceptance**
> - Baseline scores higher than `EchoAdapter` on every code/plot suite.
> - Baseline cost is reported alongside score.
>
> **Effort** L
> **Depends on** P2.1, P2.2
> **Tracking** Branch `p2-4-react-baseline` (stacked on `p2-1-inspect-substrate`).
> Shipped: `src/repere/agents/tools.py` (three `@tool` wrappers — `fdsn_get_waveforms`,
> `python_session`, `record_submit`), `src/repere/agents/react.py` (`@solver
> stalta_react` wrapping Inspect's `basic_agent`), `src/repere/agents/__init__.py`
> (no-extra-required `stalta_tools_dict()` descriptor), `tests/test_react_agent.py`
> (13 tests covering descriptor consistency, tool instantiation, end-to-end sandbox
> round-trip, obspy-missing error path, and solver construction), and
> `notebooks/03_react_baseline.ipynb` (`_build_react_baseline.py` is the source of
> truth). Full suite: **202 passing** (was 189). Live `inspect eval --solver` against a
> paid provider is still gated on a budget approval; the notebook ships a
> `mockllm/model` dry-run so CI exercises the wiring for free.

## P2.5 · Align JSONLTelemetry with InspectAI's log format

> **Goal** Rename our telemetry fields to match Inspect's `.eval` schema
> where possible so `inspect view` works against our logs.
>
> **Why** Inspect's log viewer is the AstaBench-native way to debug a run.
> Our JSONLTelemetry is 80% there already.
>
> **Deliverables**
> - Field renames: `generation` → `output`, add `sample_id`, `run_id`.
> - Loader compatibility shim so old logs still load.
> - Documented field mapping in `docs/telemetry.md`.
>
> **Acceptance**
> - `inspect view results/*.jsonl` (or its successor) renders our logs.
> - `tests/test_telemetry.py` covers both old and new schema.
>
> **Effort** S
> **Depends on** P2.1
> **Tracking** Branch `p2-5-telemetry-inspect-alignment` off main.
> Shipped: `src/repere/telemetry.py` bumped to **schema v2** with
> `run_id` (UUID4), `id`/`epoch`/`output` per sample (renames from
> `item_index`/`generation`), and Inspect-style `task` / `task_args` /
> `solver` / `model` / `created` / `completed` on the run header.
> `JSONLTelemetry.log_sample(...)` is the new write method;
> `log_generation(...)` stays as a thin alias for back-compat.
> `read_jsonl(...)` gained a v1 → v2 normalisation shim (toggleable
> via `normalise=False` for raw inspection) and a regression fixture
> at `tests/fixtures/telemetry_v1_sample.jsonl`.
> `EvalRunner` and `LeaderboardRunner` migrated to `log_sample`.
> Tests: **17 telemetry tests** (was 5), covering v2 write shape, run-id
> uniqueness across runs, omitted-attribution case, the alias, custom
> events, the v1 normaliser unit, the frozen v1 fixture, and the raw
> read path. Full sweep: **242 passing** (was 230; +12 new).
> Field-mapping table + versioning policy at
> [`docs/telemetry.md`](docs/telemetry.md). Acceptance: data shape now
> maps cleanly to Inspect's `EvalSample` / `EvalOutput` — direct
> `inspect view` of our `.jsonl` is gated on a future converter (no
> Inspect tool natively reads JSONL today), tracked as a possible
> Phase 3 follow-up.

---

# Phase 3 — Larger pivots

## P3.1 · Submit STA/LTA as an `inspect_evals` benchmark

> **Goal** Get the Repère STA/LTA suite into the
> [`UKGovernmentBEIS/inspect_evals`](https://github.com/UKGovernmentBEIS/inspect_evals)
> registry so it sits next to DiscoveryBench, DS-1000, SUPER, CORE-Bench.
>
> **Why** `inspect_evals` is the AstaBench-recommended path for adding new
> benchmarks. Inclusion gives the seismology benchmark an order-of-magnitude
> larger audience and forces us to conform to a community-reviewed style.
>
> **Deliverables**
> - PR against `inspect_evals` adding `inspect_evals/repere_stalta/`.
> - Migration guide from this repo's suites to the upstream layout.
> - Note in `README.md` that the canonical task definitions live upstream
>   once accepted.
>
> **Acceptance** PR merged. The suite runnable as
> `inspect eval inspect_evals/repere_stalta_intent_extraction`.
>
> **Effort** L
> **Depends on** P2.1, P2.2, P2.5
> **Tracking** _(issue not yet filed)_

## P3.2 · Grow the truth set to 30–50 events

> **Goal** Add events covering volcanic LP, slow-slip / tremor, OBS
> microseism, induced seismicity, and a handful of additional regional and
> teleseismic events.
>
> **Why** Six events is too few for confidence intervals. AstaBench's
> DiscoveryBench has 264 problems. We don't need 264 to claim
> statistical traction, but 30–50 across more source classes is the floor.
>
> **Deliverables**
> - New event categories declared in `events.yaml`.
> - Each event verified against a citable catalog entry; remove all
>   `VERIFY` placeholders or convert them to verified entries.
> - Goldens regenerated for the expanded set.
>
> **Acceptance**
> - At least 30 events; at least 6 distinct categories.
> - No event has `catalog_id: TBD` in the public split.
>
> **Effort** L
> **Depends on** P2.1 (so the schema is settled before scaling)
> **Tracking** _(issue not yet filed)_

## P3.3 · Hidden test split via private HuggingFace dataset

> **Goal** Publish the full test split as a gated HuggingFace dataset,
> with leaderboard scoring done at submission time. Public repo carries
> only the validation split.
>
> **Why** Without a hidden test split, the benchmark contaminates as soon
> as someone trains on the prompts. AstaBench gates `allenai/asta-bench`
> on HuggingFace for exactly this reason.
>
> **Deliverables**
> - `your-org/repere-stalta-test` HuggingFace dataset, gated.
> - Submission flow that runs the test scorer server-side.
> - Public leaderboard rows clearly tagged validation vs test.
>
> **Acceptance** A submission against test labels produces a score that
> the submitter can't reverse-engineer.
>
> **Effort** L
> **Depends on** P3.2 (need a real test set before this matters)
> **Tracking** _(issue not yet filed)_

## P3.4 · Skill-conditioned 3-axis leaderboard

> **Goal** Default leaderboard view becomes model × skill × score, with
> cost overlaid. Single-condition tables become a secondary view.
>
> **Why** AstaBench shows score and cost. Repère's actually new axis
> is the skill. Featuring it as the default view is what makes us
> distinguishable rather than "another agent leaderboard."
>
> **Deliverables**
> - New chart on the static site (Chart.js): grouped bars per model,
>   one bar per skill condition.
> - Skill-lift table promoted above the per-row leaderboard.
> - Updated README screenshots.
>
> **Acceptance** A new visitor lands on the site and sees skill-lift
> first; cost-Pareto second; per-row third.
>
> **Effort** M
> **Depends on** P1.4
> **Tracking** _(issue not yet filed)_

## P3.5 · Per-suite RUBRIC.md documenting scorer rationale

> **Goal** Each suite ships a `RUBRIC.md` explaining what counts as a hit,
> why the lexical/code/SSIM thresholds are where they are, and what
> classes of failure they're designed to catch.
>
> **Why** AstaBench's recent E2E-Bench update post specifies why their
> scorer changed. Our scorers are codified but undocumented; readers
> can't tell whether a 0.7 is good or whether the scorer is too lenient.
>
> **Deliverables**
> - One `RUBRIC.md` per suite under `src/repere_suites/sta_lta/`.
> - Rubric documents the threshold, the scoring formula, and at least
>   one worked positive and one worked negative example.
>
> **Acceptance** A reader who has never run the suite can read the
> rubric and predict, within ±10%, what score a given output will get.
>
> **Effort** M
> **Depends on** none
> **Tracking** _(issue not yet filed)_

## P3.6 · Every model on every suite, on the GPU host, with a size ladder

> **Goal** One sweep protocol evaluates one fixed model list on every suite
> that puts a model in the loop, and the site shows the result as a
> model × suite matrix beside the per-suite frontier. No score is averaged
> across suites.
>
> **Why** Each suite has so far been run on its own model list and protocol,
> and a partial run can replace a full one: the 2026-09-23 sweep scored the
> first 4 items per suite for 3 models and replaced a July board of 5 models
> on every item. A 4×A100 80 GB host makes a family-controlled size ladder
> possible (qwen2.5 7–72B, deepseek-r1 7–70B, olmo2 7–13B, llama 8–70B, all at
> the default ~4-bit tag), which turns "do skills only rescue small models?"
> into a measurable question.
>
> **Deliverables**
> - Ladder registered in `config/models.yaml`; runbook in
>   `docs/remote_runs.md` (PR #56).
> - A full sweep: every item, both skill conditions, K=5, temperature 0.7,
>   Ollama digests recorded, published through `scripts/publish_board.py`.
> - Site: model × suite matrix (score ± 95 % CI, cost, tokens); family as
>   hue and size as a second channel; the cost chart spreads points when
>   every configuration costs $0; the callout text reads from the data.
> - A guard that a run with `--limit` cannot overwrite a full board.
> - Suites added to the sweep as each gains a model harness: the five
>   `sta_lta.*` suites, orchestration, pipeline_regression, paper_workflow,
>   and the Atlas suites of P3.7.
>
> **Acceptance** The board lists every registered ladder model on every
> swept suite with `n_total` equal to the suite size and `n_epochs` = 5, and a
> reader can see skill lift as a function of model size within each family.
>
> **Effort** L
> **Depends on** P3.4
> **Tracking** _(issue not yet filed)_ · PR #56

## P3.7 · RCA Atlas as the external source of RCA golden items

> **Goal** RCA golden items are owned and authored in RCA Atlas
> (`coszo-hub/RCA-Atlas`). Repère pulls them at a pinned commit, verifies
> each file's SHA-256, evaluates its models on them, and displays aggregates.
>
> **Why** One copy of each case, maintained by the people who own the
> science. The Atlas licence is proprietary, so Repère may not commit,
> package or publish Atlas rows; pulling at run time with hash pins is the
> only arrangement that is both reproducible and compliant.
>
> **Deliverables**
> - `src/repere_suites/atlas/` (pins and verified loader),
>   `scripts/pull_atlas.py`, `tests/test_atlas_pull.py`, held-out guard over
>   the RCA seeds (PR #55).
> - An Atlas agent suite in Repère: the 21 `agent_tasks`, the Atlas MCP
>   tools, and three conditions (code only, tools, tools plus a SKILL.md
>   authored in Atlas) to separate tool lift from skill lift.
> - Routing and quake-question suites as model evaluations.
> - Repin to a release tag on Atlas `main`; migrate the overlapping
>   `rca/seeds/` records to Atlas.
>
> **Acceptance** No Atlas row exists in Repère's tree or wheel (enforced by
> test); every Atlas-based board row names the Atlas commit and file hash;
> the Atlas owners have approved publishing aggregates.
>
> **Effort** L
> **Depends on** P3.3, P3.6
> **Tracking** _(issue not yet filed)_ · PR #55

---

# What we're NOT changing

These are Repère's contributions and are explicitly out of scope for
the alignment work. They differentiate the project from AstaBench and
shouldn't be smoothed away in pursuit of standards conformance.

- **Skills system with three injection modes.** AstaBench has tools but no
  skill-conditioned scoring; the `none` / `instructions` / `full` lift is
  ours.
- **Parametric truth set.** events.yaml as the single source of truth, with
  five derived suites, is cleaner than DiscoveryBench's per-task hand
  authoring.
- **Frugality-first framing.** `FrugalRouter` + `BudgetGuard` +
  `LeaderboardRunner` together implement a "cheapest model that meets the
  floor" workflow, which is a different thesis from "rank by quality, show
  cost."
- **Negative-case discipline.** First-class no-event windows + the report
  scorer's `forbidden_terms` for hallucinated detections. AstaBench's
  data-analysis category doesn't have this baked in.
- **SSIM plot scoring.** Unusual, well-suited to scientific figures, and
  worth defending as a contribution rather than swapping for the standard
  exact-match scorer.

# How to add a new roadmap item

1. Open a PR against this file with a new `## Px.y · Title` section that
   uses the Goal/Why/Deliverables/Acceptance/Effort/Depends-on/Tracking
   format above.
2. Once merged, run `bash scripts/create_roadmap_issues.sh --only Px.y`
   to file the corresponding issue.
3. Update `Tracking` in this file with the issue link in a follow-up PR.
