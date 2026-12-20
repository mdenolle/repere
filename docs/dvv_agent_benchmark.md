# dv/v agent benchmark: how to run it

This guide gives the commands. The reasoning behind each design choice is in
[`agent_benchmark_template.md`](agent_benchmark_template.md); read that first if
you have not.

All commands run from the `repere` checkout. Pick a folder for private data
outside the git tree and set it once per shell:

```
export REPERE_EVAL_DATA_DIR=/fd3/repere_eval   # datasets, runs, logs, model weights (HF_HOME)
export HF_HOME=/fd3/hf_cache
```

## 0. One-time setup

```
pixi install -e rca      # the harness: Inspect AI, codameter, plotting
pixi install -e agent    # the agent's toolbox inside the sandbox (python 3.12, numpy, scipy, obspy, codameter)
pixi run -e rca dvv-sandbox-check
```

The sandbox check must end with `sandbox OK`. It confirms that:

- code inside cannot reach the network;
- the private data folder and your home folder are invisible from inside;
- codameter imports;
- files written to `/work` can be read back by the grader.

Requirements: Linux, `bwrap` (bubblewrap, `/usr/bin/bwrap`) and `prlimit`
(util-linux). Unprivileged user namespaces must be enabled; most distributions
enable them by default.

**codameter version.** Both environments install codameter from a fixed commit
(`pixi.toml`). The commit is on branch `fix/eval-robustness`, which carries the
scoring fixes this benchmark needs. Until that branch is pushed, the pin points
at a local clone (`file:///home/mdenolle/codameter`). After pushing, change the
URL to `https://github.com/Denolle-Lab/codameter.git`, keep the same `rev`, and
run `pixi install` again.

## 1. Models

The models and their exact versions are listed in
[`config/models/open_models.yaml`](../config/models/open_models.yaml). To see
which ones are downloaded:

```
pixi run -e rca dvv-models
```

A model is served on `127.0.0.1:8010` (this machine only) on the GPU named in
the file (`gpus: "3"`). You normally don't start servers yourself, because the
runner does it. To try a model by hand:

```
pixi run -e rca python -m repere_suites.dvv.bench.serve qwen3.5-4b start   # waits until ready (1–10 min)
pixi run -e rca python -m repere_suites.dvv.bench.serve qwen3.5-4b status
pixi run -e rca python -m repere_suites.dvv.bench.serve qwen3.5-4b stop
```

Only one model fits on the port at a time. `start` refuses if another model is
already being served there. The vLLM server log is in
`$REPERE_EVAL_DATA_DIR/logs/vllm_8010.log`.

**Adding a model.**
1. Check its licence and whether its chat template supports tools. vLLM needs a
   *tool parser* for the model family; see `vllm serve --help` for
   `--tool-call-parser`.
2. Download it at a fixed commit into `$HF_HOME`.
3. Add an entry to the YAML with the full 40-character `revision`, plus
   `family`, `size_b`, the parsers and `thinking: {enable_thinking: false}` where
   the family supports that switch.

## 2. Build the data

**Development set** (public seed; shareable; for developing and debugging):

```
pixi run -e rca dvv-build-dev
# -> $REPERE_EVAL_DATA_DIR/datasets/dvv_agent_dev
```

This takes the three public codameter cases (volcano, fault zone, groundwater).
For each one it writes:
- the public case itself (`<case>-base`): the starting point, which should be
  tested first;
- six variants, each with a new true dv/v and one nuisance (none, white noise,
  colored noise, time shift, gaps, amplitude changes).

Every case is a parameter question and a series question. The exception is gap
cases, which have no parameter version, because no configuration can repair
missing days. That gives 39 questions and about 450 MB. The build ends with
`validation: ok`: every file is listed with its SHA-256, and nothing the agent
sees contains an answer.

A small set for a first test:

```
pixi run -e rca python -m repere_suites.dvv.bench.build --partition dev --n-variants 2 \
    --parents easy-volcano-01 --out $REPERE_EVAL_DATA_DIR/datasets/dvv_agent_smoke
```

**Frozen test set** (secret seed; the set you report). Generate a secret once
and store it in a password manager, not in a file in the repository:

```
python -c "import secrets; print(2**63 + secrets.randbelow(2**63))"     # copy into your password manager
read -s REPERE_DVV_SECRET_SEED && export REPERE_DVV_SECRET_SEED         # paste; nothing is echoed
pixi run -e rca python -m repere_suites.dvv.bench.build --partition frozen
unset REPERE_DVV_SECRET_SEED
```

The manifest records a salted fingerprint of the seed, never the seed itself.
The frozen set has no `-base` cases, because those are public.

## 3. Run

Start with the public base cases, then the variants:

```
# quick check: one model, two cases per task
pixi run -e rca python -m repere_suites.dvv.bench.run config/dvv/agent_pilot.yaml --models qwen3.5-4b --limit 2

# the pilot: every model in the file, one after the other
pixi run -e rca dvv-pilot
```

To run only the public base cases, list their ids under `ids:` in a copy of the
experiment file (`<case>-base-param`, `<case>-base-series`).

The experiment file [`config/dvv/agent_pilot.yaml`](../config/dvv/agent_pilot.yaml)
sets the dataset, the models (run in order), conditions, tasks, repeats
(`epochs`), the tool budget and time limits, and the generation settings. The
runner then:

1. checks that the dataset validates and that the agent environment exists;
2. for each model, in order:
   - stops the previous model's server;
   - starts this model and waits until it answers;
   - runs each (condition, task) pair, with up to `max_samples` cases at once
     against that one server;
   - writes partial results, so a crash later keeps what finished;
3. stops the server at the end (`--keep-server` leaves it running).

A model that is not fully downloaded, or that fails to start, is skipped and
noted in `run.json`. The sweep continues.

**Time.** The 27–32 B models take 5–15 minutes per agent case, with tools; the
4 B models take less. A full dev pilot (39 questions × 2 conditions × 9 models)
runs overnight. Use `--limit` while developing.

## 4. Outputs

Each run writes `$REPERE_EVAL_DATA_DIR/runs/dvv-agent/<run_id>/`. The folder is
private (0700, files 0600) because it contains reference values.

| File | Contents |
|---|---|
| `run.json` | everything needed to identify the run (see the list below) |
| `results.jsonl`, `results.parquet` | one row per (model, condition, task, case, repeat): score, status, failure reason, nuisance, textbook score, RMS error, coverage, tool calls used, whether the budget ran out, tokens, time |
| `summary.csv` | per model × condition × task: mean score and success rate with 95 % intervals over observations, number of errors, textbook baseline, mean tool calls |
| `summary_by_nuisance.csv` | the same, split by nuisance |
| `summary_by_case.csv` | per case |
| `failures.csv` | every response that did not reach the target, with the reason |
| `plots/score_vs_size.png` | mean score against model size, one line per family; the dashed line is the textbook processing |
| `plots/score_by_nuisance.png` | model × nuisance grid of mean scores; the top row is the textbook processing |
| `logs/*.eval` | complete transcripts (every message, code cell and output); open with `pixi run -e rca inspect view --log-dir <run>/logs` |

`run.json` records:
- the experiment file and its SHA-256;
- the git commit and dirty flag;
- the codameter commit and the agent environment's lock-file hash;
- the host (GPU models, without the hostname);
- the dataset fingerprint;
- each model's exact revision, parsers, context length and generation settings;
- warnings.

**Reading the results.**
1. Look at `failures.csv` and a few transcripts before looking at averages.
2. Compare each model with the textbook baseline on the same nuisance.
3. Within a family, read the slope against size.

Don't compare families by size alone, and don't treat development-set numbers as
findings.

## 5. Hosting the data on Hugging Face (proposed; nothing uploaded yet)

| Repository | Visibility | Contents |
|---|---|---|
| `gaia-hazlab/repere-dvv-agent-dev` | public | the dev build (public seed; includes `scorer/`, since the seed is public anyway) |
| `gaia-hazlab/repere-dvv-agent-frozen` | private, gated | the frozen build; access for the scoring team only |

Upload (after review and approval, with a token that has write access):

```
huggingface-cli upload gaia-hazlab/repere-dvv-agent-dev $REPERE_EVAL_DATA_DIR/datasets/dvv_agent_dev . --repo-type dataset
huggingface-cli upload gaia-hazlab/repere-dvv-agent-frozen $REPERE_EVAL_DATA_DIR/datasets/dvv_agent_frozen . --repo-type dataset --private
```

Then pin the commit that the upload created. A branch name such as `main` is
refused, because it can change.

```yaml
dataset:
  source: hf
  repo: gaia-hazlab/repere-dvv-agent-dev
  revision: <40-character commit shown on the repository's "Files" page>
```

The runner downloads that exact commit to
`$REPERE_EVAL_DATA_DIR/hf/<repo>/<commit>` (owner-only permissions), checks
every file's SHA-256 against the manifest, and records the commit in every
result row. A private repository needs `HF_TOKEN` in the environment. The token
is never printed or stored in results.

## 6. Tests

```
pixi run -e rca dvv-test
```

The tests check:
- transform determinism and parameter ranges;
- that the sandbox walls hold, including the memory cap;
- that the dataset validates and is reproducible from its seed;
- that no answer reaches the agent's inputs;
- that the frozen seed is never written;
- that a perfect answer scores 1 and a useless one 0;
- summaries, plots and file permissions.

## 7. Troubleshooting

| Message | Meaning, what to do |
|---|---|
| `agent Python environment not found` | run `pixi install -e agent` |
| `bwrap: setting up uid map: Permission denied` | unprivileged user namespaces are disabled on this machine; ask the administrator, or use the Docker sandbox type |
| `port 8010 already serves [...]` | another model is up; `serve <name> stop` it (only servers started by `rca_serve_vllm.sh` can be stopped this way) |
| `... is not fully downloaded` | the weights for that revision are incomplete in `$HF_HOME`; finish the download |
| server never becomes ready | read `$REPERE_EVAL_DATA_DIR/logs/vllm_8010.log`; usually GPU memory (lower `max_model_len` or raise `gpu_util` in the model's entry) |
| many `budget_exhausted` with low scores | the model explores without converging; this is a result, not a bug. Compare with a larger budget only as a separate, labelled condition |
| `Could not find sandbox environment plugin for type 'repere_bwrap'` | the repere package was installed before the plugin entry point existed; run `pixi install -e rca` again |
