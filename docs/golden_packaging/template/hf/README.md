---
# Hugging Face dataset card for a Repère golden set: public development split.
# Copy this folder, replace every TODO(contributor), and delete these comments.
# The keys below are the ones scripts/build_hf_release.py writes (branch
# hf-releases-croissant); keep them so a hand-written card and a generated card
# have the same header.
license: mit  # TODO(contributor): HF license id. Mixed terms: `other` plus license_name and license_link: LICENSE.md
pretty_name: "Repère TODO(contributor): short name (public development split)"
language:
- en
tags:
- croissant
- benchmark
- agent-evaluation
- geoscience
- repere
size_categories:
- n<1K
# One config per suite. config_name is the suite_id; the only split published
# here is `validation`. Never add a `test` split to this card.
configs:
- config_name: pipeline_regression  # TODO(contributor): your suite_id
  data_files:
  - split: validation
    path: data/pipeline_regression.jsonl  # data/<suite_id>.jsonl
# task_categories: OPEN QUESTION. Repère has not chosen an HF task category for
# agent-evaluation sets; build_hf_release.py writes none. Leave it out until it does.
#
# No extra_gated_* keys: this public repository (gaia-hazlab/repere-<dataset>)
# is open. The held-out split is not gated here; it lives in the private
# repository gaia-hazlab/repere-hidden, readable only by the scoring service.
---

# Repère TODO(contributor): short name (public development split)

<!-- Fill every section. Each one maps to a field of your entry in
datasets/releases.yaml (branch hf-releases-croissant), named in the comment,
so the card you write and the card the build generates say the same thing. -->

TODO(contributor): two to four sentences. What the agent is asked to do, on
what data, and what it must return. <!-- releases.yaml: description -->

Part of [Repère](https://github.com/mdenolle/repere), an open benchmark for AI
agents in the geosciences. Rows follow Repère's `BenchmarkRow` schema
(`docs/golden_packaging/schema/benchmark_row.schema.json`); rebuild a row's
scorer with `make_scorer_from_spec(row['scorer_spec'])` from the suite named
below.

## Contents

<!-- releases.yaml: suites[].output. Rows = count in manifest.json. -->

| Config | Rows | Task kind | Model must return |
|---|---|---|---|
| `pipeline_regression` | TODO | `numerical_regression` | TODO(contributor): e.g. P-arrival pick times in seconds from window start, via `record(p_picks=...)` |

```python
from datasets import load_dataset
ds = load_dataset("gaia-hazlab/repere-TODO", "pipeline_regression", split="validation")
```

## Skills this set evaluates

<!-- Not a row field. The binding lives in .github/skills/manifest.yaml in
Repère (skill name -> suite_ids), and a leaderboard row records skill_name and
skill_version (docs/leaderboard_conditions.md). -->

| `skill_name` | Source | Suites it is bound to |
|---|---|---|
| TODO(contributor) | TODO(contributor): skill path, e.g. a gaia-skills plugin skill or `.github/skills/<name>/SKILL.md` | `pipeline_regression` |

## Source data: provenance and license

<!-- releases.yaml: data_origin (simulated | derived | ...), license,
license_note, cite_also, depends_on, geo, rai.dataCollection -->

| Item | Value |
|---|---|
| Origin (`data_origin`) | TODO(contributor): simulated, derived, observed |
| Source archive and query | TODO(contributor): data center, network/station/channel, time window, query date |
| Source license and citation | TODO(contributor): terms and DOIs of the source data; these stay with the data |
| License of rows, prompts, gold, scorer specs | TODO(contributor) |
| Code dependency pinned for scoring | TODO(contributor): package, version, commit, or "none" |

## How the gold was made and checked

<!-- releases.yaml: rai.dataCollection, rai.dataCollectionType -->

TODO(contributor): how each gold value was produced (analyst picks, catalog,
generator with a known truth, published table), and how it was checked.

| Item | Value |
|---|---|
| Gold produced by | TODO(contributor): name or role |
| Verified by (a second person) | TODO(contributor) |
| Agreement measure and value | TODO(contributor): e.g. fraction of picks within tolerance between two analysts, with the count |
| Items checked / items total | TODO / TODO |

## Splits and cutoff date

| Split | Visibility | Where it lives | Rows |
|---|---|---|---|
| `validation` | public | this repository | TODO |
| `test` | private | `gaia-hazlab/repere-hidden` (private, no DOI) | not published |

Only `validation` is released. Scores on it are for development, not ranking.
Held-out gold is mode TODO(contributor): A (derived from a secret seed) or B
(hosted) per `docs/golden_data_provisioning.md`. In mode A the hidden items are
seeded variants of the public ones; the seed is kept by the Repère maintainers
in a private S3 bucket and is never published.

Modification rules (mode A): TODO(contributor): what the generator changes to
make a hidden variant and over what range, and the difficulty-parity tolerance
(how close a reference baseline must score on public items and their variants).

`cutoff_date` (in each row's `metadata`) is the date after which an agent must
not use catalogs, papers or station pages. TODO(contributor): the rule you used
to set it (the STA/LTA suite uses origin time plus 7 days for an event, minus
1 day for a no-event window).

## How a row is scored

<!-- releases.yaml: suites[].evaluation -->

| Item | Value |
|---|---|
| Scorer (`scorer_spec.name`) | TODO(contributor): an existing registered scorer, e.g. `numerical_regression` |
| Scorability tier | TODO(contributor): T0 to T4 (`docs/dataset_submission.md` section 4) |
| Metric and tolerance (`scorer_spec.config`) | TODO(contributor): e.g. `pick_f1`, `tolerance: 0.5` s |
| Score range and what 0 and 1 mean | TODO(contributor) |
| Negative cases (correct answer is "nothing") | TODO(contributor): count in the public split |
| Acceptable answer | TODO(contributor): per task, what a correct answer contains and which values or ranges pass |
| Quality floor | TODO(contributor): per task, the score below which an output is not scientifically usable; who agreed it and when (before any test-split run) |
| Cheating | TODO(contributor): the shortcuts graded as cheating; any cheating run keeps a with-skill row at `drafted` |

## Known limitations and biases

<!-- releases.yaml: rai.dataLimitations, rai.dataBiases, rai.dataUseCases -->

TODO(contributor): number of independent units (stations, events, papers) behind
the rows, what the set does not test, and what a high score does not establish.

## Metadata files

- `manifest.json`: sha256 and row count of every file. A Repère score names the manifest it was computed on.
- `croissant.json` and `tasks.jsonld`: written by `scripts/build_hf_release.py` (Croissant 1.1 with RAI, GeoCroissant 1.0 when the release has a station and time span, one Croissant Tasks `TaskProblem` per suite). Do not hand-write them.

## Citation

TODO(contributor): BibTeX for this release (the build writes one from
`pretty_name`, the Hub URL and the year) and for the source data.
