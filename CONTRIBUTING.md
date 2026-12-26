# Contributing to the Repère leaderboard

Start with the [benchmark strategy](docs/benchmark_strategy.md). Choose the geophysical method and describe the research question your contribution tests.

## Bring an existing benchmark

Cite the paper or report, parent repository, dataset revision and license. Document the original split, baseline and metric. Include a small public example where permitted, a reproducible retrieval command and a scorer test. Explain any differences from the published study.

For hidden evaluation, describe the permitted transformations, how answers are recomputed and how difficulty is checked. Keep private examples, labels and seeds outside the pull request. See the [dataset submission guide](docs/dataset_submission.md) and [holdout policy](docs/holdout_policy.md).

## Evaluate an agent

Identify the task, agent and model versions, prompts, tools, data access and budget. Include a reproducible public run with raw task metrics, failures, sample counts and repeats. Distinguish model-only results from agent runs. Label public results as practice. Maintainers can run eligible agents against the same private cases.

## Propose a new geophysical method

Describe the scientific decision, a representative benchmark and the reference evidence needed to judge success. Explain how the method extends the [current categories](config/dashboard/categories.yaml). A proposal can start with a single well-documented task.

## Submit for review

Open a pull request with the supporting evidence, commands and tests. Document limitations and any restrictions on redistribution. The leaderboard is generated from evaluation records. Leave generated rankings to the dashboard build.
