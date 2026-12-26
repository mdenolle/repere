# Submitting a dataset to Repère

Start with the [benchmark strategy](benchmark_strategy.md). Identify the geophysical method, parent paper or report, repository and dataset revision, then specify which transformations preserve the scientific task and how reference answers will be verified. Public-only contributions can enter as practice sets.

This is the contributor guide for adding an evaluation dataset. It covers the
**strict row schema**, the **public/hidden split policy** that keeps scores
honest, the **Hugging Face hosting design** (proposed), and the concrete
**PR checklist**.

The governing principle: **a benchmark is only worth its leakage discipline.**
If gold answers leak into training data, the score measures memorization, not
capability. Everything below is in service of that.

**Starting a new golden set?** Copy
[`golden_packaging/template/`](golden_packaging/template/): a Hugging Face
dataset card with Repère's YAML header, one public `validation` row and the
shape of a held-out `test` row (both checked against the row schema by
`tests/test_golden_dataset_template.py`), and an entry for the release list.
The template points back here for the rules.

---

## 1. The two-split model

Every item declares a `split` and a `visibility`:

| split | visibility | Lives where | Purpose |
|-------|-----------|-------------|---------|
| `validation` | `public` | committed to the repo / public HF dataset | develop against, iterate scorers, reproduce the demo leaderboard |
| `test` | `private` | gated store, **gold never distributed** | the number that goes on the ranked leaderboard |

You develop and debug on `validation`. You are scored on `test`, whose gold you
never see. This mirrors held-out ML practice and is the single most important
thing that separates an evidence benchmark from a leaderboard people overfit to.

`cutoff_date` is the third guard: it bars a retrieval-augmented agent from using
information it could not have had at the time (a catalog entry published after
the event, a paper that post-dates the question). A correct answer obtained with
future knowledge is cheating even when it is correct.

---

## 2. The strict row schema

Datasets serialise to one JSON object per line (JSONL), one object per
`(prompt, gold)` pair. The schema is [`repere.export.BenchmarkRow`](../src/repere/export.py)
— treat it as the contract:

```json
{
  "id":           "pipeline_regression/pipeline_regression/phasenet-p-picks-nc",
  "dataset_id":   "pipeline_regression",
  "suite_id":     "pipeline_regression",
  "version":      "v0.1",
  "task_kind":    "numerical_regression",
  "split":        "validation",
  "visibility":   "public",
  "prompt":       "…",
  "gold":         [12.34, 41.87],
  "scorer_spec":  {"name": "numerical_regression",
                   "config": {"artifact_key": "p_picks", "metric": "pick_f1",
                              "tolerance": 0.5}},
  "metadata":     {"pipeline_id": "…", "tool": "seisbench"}
}
```

Rules that make a row **valid** (enforced by tests + the exporter):

1. **`id` is globally unique** and of the form `dataset_id/suite_id/item_id`.
2. **`task_kind`** is one of the [`TaskKind`](../src/repere/__init__.py) enum
   values (`extraction`, `code_generation`, `plotting`, `report_drafting`,
   `numerical_regression`, `retrieval`, `translation`, `grounded_qa`,
   `orchestration`). Add a member if you truly need a new one.
3. **`scorer_spec` is self-contained and serialisable** — `{"name", "config"}`,
   where `name` resolves in your suite's `make_scorer_from_spec`. This is what
   lets the row be scored by anyone, anywhere, without your Python.
4. **`split` ∈ {validation, test}`, `visibility` ∈ {public, private}`.**
5. **`gold` is JSON-serialisable** and matches what the scorer expects (a dict
   for `json_extraction`, a numeric array for `numerical_regression`, a relevant
   -id list for `retrieval_metrics`, …).
6. **`version`** bumps whenever prompts or golds change; the exporter records a
   sha256 of every JSONL file in a sidecar `manifest.json` so a leaderboard row
   pins to an exact dataset version.

### Why the spec-travels-in-the-row design

Repère never ships a scorer as an opaque callable in the dataset. It ships a
**declarative spec** and reconstructs the callable at score time. That is what
makes a row portable to Hugging Face, to `inspect_evals`, and to a server-side
scorer — and what makes the hidden-split design below possible.

---

## 3. How to author a suite (mechanics)

The clean insertion pattern (all four families follow it):

1. **Truth set** — a YAML file (`events.yaml` / `pipelines.yaml` / `tasks.yaml`)
   holding your items, each with `split`, `visibility`, and the fields your
   prompt/gold need. Keep it parametric where possible so N items derive from
   one source of truth.
2. **Scorer** — a factory in your suite's `scorers.py`, registered in
   `make_scorer_from_spec`. Push it as far up the
   [scorability spectrum](#4-grading-easy--hard) as the task allows; reuse an
   existing scorer if one fits (`numerical_regression`, `retrieval_metrics`, …).
3. **Suite** — a `DenolleGroupSuite` subclass with `_compose(item) -> (prompt,
   gold, scorer_spec, meta)` feeding **both** `items()` (runtime) and
   `export_rows()` (curation). One `_compose`, zero drift.
4. **Inspect tasks** — thin `@task` wrappers in `inspect_tasks.py` reusing
   `_compose`, plus a generic `@scorer` that dispatches on
   `sample.metadata['scorer_spec']`.
5. **Tests** — unit-test the scorer math and round-trip the suite
   (`export_rows` / `items`). See `tests/test_numerical_regression_scorer.py`
   for the template.

The `gaia_data_downloader` stub is the ready-made template for a sandbox-scored
coding task; `lit_rag` and `pipeline_regression` are templates for
deterministic scorers.

---

## 4. Grading easy → hard

Every scorer sits on a **scorability spectrum**; contribute at the highest tier
your task supports.

| Tier | Gold | Scorer examples | Judge noise |
|------|------|-----------------|-------------|
| T0 deterministic | exact/structured value | `json_extraction`, `term_preservation`, `citation_support`, `retrieval_metrics` | none |
| T1 numerical | reference array/scalar | `numerical_regression` | none |
| T2 perceptual | reference artifact | `plot_ssim` | low |
| T3 trajectory | reference process/DAG | `trajectory_dag` | low–med |
| T4 rubric | criteria, no single gold | LLM-judge (fallback only) | high |

**Difficulty** is also a property of the *data*, not just the scorer: harder
stations, ambiguous windows, negative cases (a window that should yield *no*
detection — the regression analogue of `expected_detection: false`), and
tighter tolerances. Label difficulty in `metadata` (`easy`/`medium`/`hard`) so
the leaderboard can slice by it.

---

## 5. Hugging Face hosting

> Implemented for the public split: see [`golden_packaging/HF_RELEASES.md`](golden_packaging/HF_RELEASES.md)
> for how a release is built, described in Croissant, published and given a DOI.

> Status: design. Roadmap items **P2.3** (move large goldens to DVC/HF) and
> **P3.3** (hidden test split via gated HF with server-side scoring) track the
> implementation.

We want three things at once: (a) easy `pull` of public data for development,
(b) large golden artifacts out of git, and (c) hidden test gold that is *never
distributed*. A two-repo layout on Hugging Face does all three.

### 5a. Public dataset repo — `gaia-hazlab/repere-<dataset>` (open)

- Contains **only** `validation` / `public` rows and any large public artifacts
  (plot goldens, corpora) that are painful in git.
- Pulled with `datasets.load_dataset("gaia-hazlab/repere-<dataset>", "<suite_id>", split="validation")`
  or a `pixi run pull-dataset <name>` helper backed by the HF CLI / DVC remote.
- Carries the `manifest.json` sha256 set so a pulled copy is verifiably the
  version a leaderboard row was scored against.
- **No `gold` for any `test` row appears here.** Public rows may ship a
  redacted twin (prompt only) so tooling can *see* a hidden item exists without
  its answer.

### 5b. Hidden test repo — `gaia-hazlab/repere-hidden` (private)

- **Gated** (HF access request / org membership). Access is granted to the
  scoring service, not to model developers.
- Scoring is **server-side**: a submission sends model *outputs* for the hidden
  prompts; the service runs `make_scorer_from_spec` against the gold it holds and
  returns only the aggregate score. Gold never leaves the server.
- Because `scorer_spec` is declarative and self-contained, the server needs no
  submitter code to score — it reconstructs the scorer from the spec.

### 5c. The `pull` for benchmarking vs developing

Two commands, two trust levels:

```bash
# Develop: the PUBLIC validation split ships in-repo. Nothing to pull.
#          Reproduce the demo board on a laptop with no credentials.

# Benchmark: pull the HIDDEN test split (gated dataset, requires access).
huggingface-cli login          # or export HF_TOKEN=hf_...
pixi run -e full python scripts/pull_eval_data.py
#   -> data/private/  (gitignored; suites pick it up automatically)
```

### 5d. Implemented: how the hidden split actually works

This is live for `synthetic_stalta` and is the pattern to copy.

- **Public validation split** (`src/repere_suites/synthetic_stalta/cases.yaml`)
  is committed on purpose: it is the development set, and it keeps the demo board
  reproducible by anyone.
- **Hidden test split** is *not* in git. Crucially, it is also **not
  regenerable from the repo**: every transform in it (event delay, amplitude,
  noise level, second-event gap) is drawn from a **secret master seed** supplied
  at build time. The Repère maintainers keep the seed in a private S3 bucket,
  separate from the gated dataset, and never commit it.

  ```bash
  # Maintainers only. Never commit the seed.
  python scripts/build_synthetic_stalta.py --split test --secret-seed <SECRET>
  #   -> data/private/synthetic_stalta_test.yaml   (gitignored)
  #   then upload that file to the gated HF dataset
  ```

  Without the seed you cannot reconstruct the answers even though you have the
  generator and the public waveform. Publishing the generator is therefore safe.

- **The loader merges** the hidden split when present and degrades gracefully
  when it is not: `split="validation"` always works (CI, a fresh clone), while
  `split="test"` raises a clear error telling you to pull, rather than silently
  scoring on the public split.

- **Two tests enforce the contract**: the committed `cases.yaml` must contain
  *only* `validation`/`public` rows, and requesting the test split without the
  data must fail loudly.

- **The pattern for every suite.** The hidden test split holds seeded variants
  of the public items, built by the same generator under modification rules
  that are written in the dataset card (what changes and over what range), plus
  a few real items that cannot be modified or made public. The rules are public;
  the seed is not. Three conditions:
  1. The gold of a variant is recomputed by the reference implementation, never
     edited by hand. Items whose gold cannot be recomputed (expert-labeled real
     cases, literature questions) stay in the held-back group.
  2. The rules change what the agent has to reason about (where a defect sits,
     which station fails, which event is wrong), not only cosmetic values.
  3. Difficulty parity: a reference baseline scores the same on the public items
     and their variants within a tolerance stated in the card. Otherwise the
     rules changed the task, and the public-to-hidden gap no longer measures
     memorization.

> **A gitignore alone is not protection.** If the generator and its seed are both
> public, the "hidden" answers can be reproduced exactly. Hiding the *seed* — not
> just the file — is what makes the split real.

### 5e. Building the hidden split: generators, rules, parity

The pattern above is implemented by one small interface, `repere.hidden`, and
one generator per suite next to that suite's loader.

| Path | Role |
|---|---|
| `src/repere/hidden/__init__.py` | `HiddenSplitGenerator` base class, `Rule`, `Variant`, seed resolution, per-item streams, tracked-path guard, registry |
| `src/repere/hidden/parity.py` | `difficulty_parity(gen, variants)` |
| `src/repere/hidden/__main__.py` | the `build-hidden` command |
| `src/repere_suites/synthetic_stalta/hidden.py` | STA/LTA generator, plus the plan the old script used |
| `src/repere_suites/dvv/hidden.py` | codameter dv/v generator |
| `tests/test_hidden_split.py` | the contract tests |

Build a split (maintainers only). The seed is fetched out of band from the
maintainers' private S3 bucket into an environment variable for one shell; it is
never written to a file in the repository, to the output, or to HF.

```bash
export REPERE_SECRET_SEED="$(aws s3 cp s3://<private-bucket>/<path> -)"
pixi run build-hidden synthetic_stalta --n-variants 3   # runs in the `full` env
pixi run build-hidden codameter --n-variants 3          # needs codameter, see below
unset REPERE_SECRET_SEED
#  -> $REPERE_EVAL_DATA_DIR (default data/private/), then upload to gaia-hazlab/repere-hidden
pixi run build-hidden <suite> --rules                   # print the rules and tolerance
```

What the command guarantees:

- **No seed, no build.** The seed comes from `--secret-seed`, else a
  suite-specific variable (`REPERE_STALTA_TEST_SEED` for synthetic_stalta), else
  `REPERE_SECRET_SEED`. There is no default. A seed under 64 bits draws a
  warning: anyone holding a hidden waveform could enumerate it. Use
  `python -c 'import secrets; print(secrets.randbits(128))'`.
- **Per-item streams.** Variant `k` of public item `p` in suite `s` is drawn from
  `SHA-256(seed, s, rules_version, p, k, attempt)`. Adding a suite, an item or a
  variant changes no other variant. A variant that fails `validate` is redrawn
  with the next `attempt`.
- **Gold is recomputed** by `recompute_gold`, never edited.
- **Parity is checked before writing.** If the baseline gap exceeds the suite's
  tolerance the command writes nothing and exits 1
  (`--allow-parity-failure` overrides; say why in the card).
- **Nothing lands in a tracked path.** An output directory inside the repository
  must be gitignored (`git check-ignore`), and the written files are scanned for
  the seed's digits.

#### Adding a generator for a new suite

1. Decide which public items can be varied: their gold must be recomputable by
   code you can run. Expert labels and literature answers stay in the held-back
   group of real items.
2. Write `src/repere_suites/<suite>/hidden.py` with a subclass of
   `HiddenSplitGenerator`: `public_items`, `make_variant(item, rng)`,
   `recompute_gold`, `set_gold`, `validate`, `baseline`, `write`, a `rules`
   tuple and a `parity_tolerance`. Write the output in the shape your loader
   already merges (`holdout_policy.md`, "The loader contract").
3. Derive each range from the public items and keep each variant in its
   parent's difficulty class. Draw everything from the `rng` you are given.
4. Register it in `repere.hidden.GENERATORS`.
5. Measure parity with several test seeds before you pick the tolerance, and
   record the numbers here and in the card.
6. Copy the suite block of `tests/test_hidden_split.py`: same seed gives same
   bytes, another seed gives other variants, gold equals the reference, the
   named fields change, no seed in the output, parity holds, and a negative
   control where parity must fail.
7. Put the rules table and the tolerance in the dataset card ("Modification
   rules (mode A)" in `docs/golden_packaging/template/hf/README.md`).

#### synthetic_stalta (rules version 2)

Public items: the 11 cases in `cases.yaml`. Every case gets K variants that keep
its class (clean, low amplitude, noisy, delayed, two events, noise only).
Ranges come from the public transforms: delays 0, 20 and 40 s; amplitude 0.25,
0.5 and 1; noise 0, 0.15 and 0.30 of peak; one two-event case at 55 s and 0.6x.

| Rule | Applies to | Range |
|---|---|---|
| event delay | single-event p1-p4, p6-p8 | uniform 0-45 s; gap filled with noise at 0.15 of peak |
| amplitude | single-event | parent x log-uniform [1/1.25, 1.25] |
| noise level | single-event, n1, n3 | parent x log-uniform [1/1.25, 1.25], new realization; noise-free parents stay noise-free |
| two-event timing | p5 | first delay 0-10 s; second onset at least 40 s later and at most 85 s; second amplitude 0.5-0.8x |
| real-noise shift | n2 | circular shift anywhere, polarity +-1, level x log-uniform [1/1.25, 1.25] |

Gold: onset = `t0` + applied delay, where `t0` is the classic STA/LTA trigger
on the clean Ridgecrest trace (the public `p1-baseline` gold, 29.7 s). Output:
`synthetic_stalta_test.yaml`, same shape as `cases.yaml`, ids opaque
(`t-<10 hex>`), sorted by id so file order does not reveal the parent.

Baseline for parity: obspy `classic_sta_lta` + `trigger_onset` with the case's
parameters, triggers within 30 s of the last kept onset dropped as coda, scored
with the suite's pick-F1. Tolerance **0.05**.

| Run (`difficulty_parity`, rules v2) | Public mean | Variant mean | Gap |
|---|---|---|---|
| 3 test seeds, K=4 (44 variants each) | 0.697 | 0.697, 0.697, 0.697 | 0.000 |
| 1 test seed, K=12 (132 variants) | 0.697 | 0.694 | 0.003 |

`scripts/build_synthetic_stalta.py --split test` still writes the ten-case plan
it always wrote (rules version 1: delay 5-55 s, amplitude 0.2-1.0, noise
0.05-0.30 on all six positives, one two-event case at 35-70 s, three noise
negatives at 0.05-0.35), byte for byte for a given seed. That plan **fails
parity**: the same baseline scores 0.367 on it against 0.697 on the public cases
(3 test seeds), because six of its seven positives carry additive noise,
against three of eight public positives. Use rules version 2 for the next rotation.

#### codameter dv/v (rules version 1)

Public items: codameter's public golden sample (`easy-volcano-01`,
`medium-earthquake_fault-02`, `hard-groundwater-04`, codameter commit 9c3259b).
A variant keeps grade, motif, channels, decorrelation, record length,
application and target depth.

| Rule | Range |
|---|---|
| dv/v amplitude | seasonal, drop, trend, healing time: `golden.AMP` value for the parent's application x log-uniform [1/1.35, 1.35] (the range of `codameter.private_golden`) |
| dv/v timing | seasonal phase uniform 0-365.25 days; event onset uniform at 0.35-0.65 of the record (public: 0.5) |
| noise | SNR = parent x exp(U(-0.2, 0.2)), about +-20 % (public: 12, 4.78, 3.33); noise and coda seed uniform 10000 to 2^31-1 |

Not clipped to the grade's SNR range: the public easy item sits at its top
(12), and clipping made every easy variant noisier than its parent. Gold: the
imposed dv/v(t) is a pure function of the recipe; the expected RMS that sets
each row's scoring band is codameter's recommended config run through
`golden.recover`, as `golden.regenerate_manifest` does. Output:
`codameter_golden/cases.json` and `manifest.json` (public recipes included
unchanged), the layout `CODAMETER_GOLDEN_DIR` expects; `repere_suites.dvv`
points codameter there when the directory exists and the variable is unset.

Baseline for parity: recovery skill `1 - rms/rms_null` of the recommended
config, where `rms_null` is the error of a no-change series (the anchor
`dvv_series` already uses). Tolerance **0.10**.

| Run (`difficulty_parity`) | Public mean | Variant mean | Gap |
|---|---|---|---|
| default rules, 3 test seeds, K=4 | 0.700 | 0.687, 0.670, 0.681 | 0.013-0.029 |
| default rules, 1 test seed, K=12 | 0.700 | 0.656 | 0.043 |
| plus `vary_application`, same 3 seeds, K=4 | 0.700 | 0.779, 0.775, 0.758 | 0.059-0.080 |
| plus `vary_target`, same 3 seeds, K=4 | 0.700 | 0.765, 0.801, 0.669 | 0.031-0.101 |

Public per item: easy 0.813, medium 0.792, hard 0.494. The two optional rules
are implemented and off: both push variants toward easier items (larger dv/v
for landslide and permafrost; shallow targets recover better than the public
deep one). Without the application rule a variant's `param_recommendation`
prompt is identical to its parent's, so that suite's hidden rows test the same
choice of band and window; the `dvv_series` rows do change.

Environment: no pixi environment of this repository carries codameter (and the
`full` env lacks scipy and pandas). The dv/v tests skip cleanly here. They were
run against the pinned commit 9c3259b with codameter's own `test` environment
and the repository's `src/` on `PYTHONPATH`.

Dataset cards for these suites live on branch `hf-releases-croissant`; copy the
two rules tables and tolerances into their "Modification rules (mode A)"
paragraph there.

### 5d. Anti-leakage measures (do all of these)

- **Never commit or upload `test` gold** to any public location. The
  public/private split in the row schema is the mechanical guard; CI should fail
  a PR that puts a `test` row's `gold` in a public file.
- **Canary string.** Embed a unique, searchable canary GUID in the hidden set's
  documentation so you can later detect if it was scraped into a training
  corpus.
- **`cutoff_date` on every item** so retrieval agents cannot time-travel.
- **Version + hash pinning.** A score is meaningless without the dataset version
  it was computed on; `manifest.json` sha256 makes drift detectable.
- **Rotate the hidden set.** Periodically retire and replace hidden items;
  a static hidden set slowly leaks through submissions and public discussion.
- **Decontamination note.** Ask model submitters to attest their training data
  excludes the canary / public prompts, and document the attestation next to the
  leaderboard row.
- **Human-review promotion.** A `validation` item is promoted to a citable
  public golden only after a human verifies the catalog match / source (existing
  policy; see [README §Golden datasets](../README.md#golden-datasets)).

---

## 6. PR checklist

- [ ] Truth-set YAML with `split` + `visibility` on every item; `cutoff_date`
      where retrieval is possible.
- [ ] Scorer factory registered in `make_scorer_from_spec`; at the highest
      scorability tier the task allows; reuses an existing scorer if one fits.
- [ ] Suite subclass with a single `_compose` feeding `items()` +
      `export_rows()`.
- [ ] `@task` wrappers + generic spec-dispatching `@scorer`.
- [ ] Tests: scorer math + suite round-trip; `ruff check` clean.
- [ ] **No `test`/`private` gold in any public file.**
- [ ] `version` set; run the exporter and commit the `manifest.json` diff.
- [ ] A short design doc under `docs/` if you introduced a new scorer or
      `TaskKind` (see `docs/numerical_regression_scorer.md` for the shape).

See also: [`docs/lit_rag_scorers.md`](lit_rag_scorers.md),
[`docs/numerical_regression_scorer.md`](numerical_regression_scorer.md),
[`docs/orchestration_scorer.md`](orchestration_scorer.md),
[`docs/leaderboard_conditions.md`](leaderboard_conditions.md),
[`ROADMAP.md`](../ROADMAP.md).
