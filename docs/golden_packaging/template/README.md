# Golden dataset template

Copy this folder to start a golden set that agents and agent skills can be
scored on. It holds the files you fill in; the rules are in the guides it
links to, not here.

| File | What it is | Where it ends up |
|---|---|---|
| [`hf/README.md`](hf/README.md) | Hugging Face dataset card with the YAML header Repère uses | the public Hub repository `gaia-hazlab/repere-<dataset>` |
| [`hf/data/pipeline_regression.jsonl`](hf/data/pipeline_regression.jsonl) | one public `validation` row | `data/<suite_id>.jsonl` in the same repository |
| [`hidden/pipeline_regression_test.shape.jsonl`](hidden/pipeline_regression_test.shape.jsonl) | the shape of a held-out `test` row, gold withheld (`null`) | nowhere; it is a shape, not data |
| [`releases_entry.yaml`](releases_entry.yaml) | an entry for `datasets/releases.yaml` | `datasets/releases.yaml` (branch `hf-releases-croissant`) |

## The example rows

The public row is the first row of Repère's own `pipeline_regression` suite,
produced by `PipelineRegressionSuite(split="validation").export_rows()`, with
the four slicing keys the schema names added to `metadata`: `difficulty`,
`cutoff_date` (window date plus 7 days, the STA/LTA rule), `category` and
`source_case`. Replace it with your rows; do not hand-write rows in the end,
export them from your suite's `_compose` (`docs/dataset_submission.md`
section 3).

The held-out row shows what a `test` row looks like: `split: test`,
`visibility: private`, same `scorer_spec` shape, `gold: null`. Your real
held-out rows are written straight into `$REPERE_EVAL_DATA_DIR` (default
`data/private/`, gitignored) as `<suite>_test.yaml` and uploaded to the private
`gaia-hazlab/repere-hidden`. Never copy a real one into this folder, into
`src/` or into `datasets/`, even for a moment: `git log -S` recovers it.

## Check the rows

```bash
pixi run pytest tests/test_golden_dataset_template.py
```

The test checks every row under `docs/golden_packaging/` against
[`../schema/benchmark_row.schema.json`](../schema/benchmark_row.schema.json),
builds each one as a `BenchmarkRow`, resolves its `scorer_spec` in
`pipeline_regression`'s `make_scorer_from_spec`, and checks that the card's
`configs` point at files that exist and hold only public `validation` rows.
When you copy the template next to your suite, point a copy of that test at
your files and at your suite's `make_scorer_from_spec`.

## Before you open the pull request

Use the existing checklists; this template does not add one.

- [`docs/dataset_submission.md` section 6](../../dataset_submission.md#6-pr-checklist): suite, scorer, tests, manifest.
- [`docs/golden_packaging/README.md` section 6](../README.md#6-pre-merge-checklist): held-out rows, row counts, fresh-clone test run.
- [`docs/holdout_policy.md`](../../holdout_policy.md#checklist-for-a-pull-request-that-touches-golden-data): the held-out guards.

Three items specific to this template:

- [ ] No `TODO(contributor)` left in the card or the releases entry.
- [ ] The skill you want scored is bound to your `suite_id` in `.github/skills/manifest.yaml`.
- [ ] Publishing follows [`HF_RELEASES.md`](https://github.com/mdenolle/repere/blob/hf-releases-croissant/docs/golden_packaging/HF_RELEASES.md) (branch `hf-releases-croissant`): the build writes `croissant.json` and `tasks.jsonld`; do not hand-write them.
