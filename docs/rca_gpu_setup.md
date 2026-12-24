# Repère-RCA on the GPU evaluation host (Machine 2)

How the lab's evaluation server ("Machine 2") is set up to run the Repère-RCA
benchmark (`src/repere_suites/rca/bench/`): the hardware, the `rca` pixi
environment, the local model server, the endpoint probe, and how to reach
services on Machine 1 without exposing them.

Every statement below is marked as **verified** (checked on this machine, with
the date or file that shows it) or **planned / not configured**. Nothing here
contains an address of another machine, a key, or held-out data.

## 1. Hardware and storage (verified, December 2026)

| Item | Value |
|---|---|
| OS | Debian 13 (trixie), Linux 6.17, x86_64 |
| CPU | 2x Intel Xeon Gold 6130 (64 threads) |
| RAM | 502 GiB |
| GPU | 4x NVIDIA A100 80GB PCIe, driver 610.57.04, CUDA user-mode driver 13.3 |
| `/home` | 652 G (151 G free): repositories and pixi environments |
| `/fd3` | 7.3 T (6.7 T free): Hugging Face cache and private evaluation data |
| `/fd2`, `/fd1` | 7.3 T and 1.9 T, not used by RCA |

Two locations on `/fd3` matter:

| Path | Contents |
|---|---|
| `/fd3/hf_cache` | `HF_HOME`. Five models already downloaded (about 464 GB): `allenai/Olmo-3.1-32B-Think`, `google/gemma-4-31B-it`, `Qwen/Qwen3.6-27B`, `openai/gpt-oss-120b`, `Qwen/Qwen3.5-122B-A10B`. |
| `/fd3/repere_eval` | `REPERE_EVAL_DATA_DIR` (mode 700). Subdirectories `datasets/`, `logs/` (vLLM log and pid), `probes/` (probe reports), `runs/` (run directories). |

`REPERE_EVAL_DATA_DIR` is the private data root described in
`docs/holdout_policy.md`; it is outside the repository, so nothing written
there can be committed. Code that reads it falls back to `data/private/`
(gitignored) when the variable is unset (`runner.py`, `probe.py`,
`dataset.py`). **Set it on this machine** so outputs land on `/fd3`:

```bash
export REPERE_EVAL_DATA_DIR=/fd3/repere_eval
```

Other software on the host (verified): miniconda base with Python 3.12.3 and
three conda environments (not used, not modified); pixi 0.87.0 in
`~/.pixi/bin`; no `uv`; no Ollama. Docker is installed but the daemon is not
running, and the NVIDIA container runtime has not been checked, so nothing in
this setup uses containers. No Hugging Face token is stored on the machine.

## 2. The `rca` pixi environment

Defined in `pixi.toml` (`[feature.rca]`, environment `rca`):

```toml
rca = { features = ["dev", "geo", "plot", "rca"], solve-group = "rca" }
```

It adds Inspect AI, the OpenAI client Inspect uses to talk to vLLM,
`huggingface_hub`, `jsonschema`, `pypdf`, `pillow`, pandas/pyarrow and Jupyter
to the existing `dev`, `geo` (ObsPy) and `plot` features. Resolved versions
(verified in the installed environment):

| Package | Version |
|---|---|
| inspect_ai | 0.3.298 (`pixi.toml` asks for `>=0.3.140`; the version is fixed by `pixi.lock`) |
| openai | 3.74.1 |
| obspy | 1.5.2 |
| numpy / pandas | 2.5.5 / 3.1.2 |
| huggingface_hub | 2.8.0 |
| fsspec | 2026.6.0 |
| python-dateutil | 2.9.0.post0 |

**vLLM is deliberately not in this environment.** The model server is a
separate process with its own CUDA stack (section 3); Repère talks to it over
HTTP. This keeps the evaluation environment small, installable on macOS
(`platforms = ["linux-64", "osx-arm64"]`), and independent of the torch/CUDA
versions vLLM needs.

### Why a separate solve group

`default` and `full` share the solve group `default`. Inspect AI brings its
own upper bounds (below) that would otherwise force downgrades on everyone
using `default`/`full`. With `solve-group = "rca"` those constraints apply to
the `rca` environment only; the existing environments are unchanged.

### Why `fsspec<=2026.6.0` and `python-dateutil<3`

Both pins are on the conda side of the solve, so that the conda and PyPI
halves agree:

- `fsspec = ">=2023.1,<=2026.6.0"`: `inspect_ai` 0.3.298 pins
  `fsspec==2026.6.0` on PyPI. Without the conda-side cap, conda installs a
  newer fsspec and the PyPI step cannot satisfy `inspect_ai`.
- `python-dateutil = ">=2.8,<3"`: `inspect_ai` depends on `s3fs`, whose
  `aiobotocore` requires `python-dateutil<3`. Unpinned, conda resolved
  python-dateutil 4.0, which conflicts.

### Commands

```bash
cd ~/repere
pixi install -e rca
pixi run -e rca rca-test          # pytest tests/test_rca_*.py -q
pixi run -e rca pytest -q         # whole suite in the rca env
```

Test status before the RCA bench tests were added (verified): 660 passed, 21
skipped, 1 failed. The failure is pre-existing and expected on any machine
without the held-out file:
`tests/test_inspect_tasks.py::test_task_function_returns_inspect_task_with_expected_count[intent_extraction-test-4]`
needs `data/private/sta_lta_test.yaml` (`docs/holdout_policy.md`). It used to be
skipped because `inspect_ai` was not installed in the environments where the
tests ran.

Other `rca` tasks in `pixi.toml`: `rca-probe`, `rca-connectivity`,
`rca-fixture`, `rca-pilot`, `rca-pilot-offline` (mock model, no GPU),
`rca-mock-atlas` (synthetic Atlas API on port 18001).

## 3. Serving the local model

### The model and why

| Property | Value | Source |
|---|---|---|
| Model | `Qwen/Qwen3.6-27B` | `config/rca/endpoints.yaml`, `scripts/rca_serve_vllm.sh` |
| Revision | `1cda14dd71a3f47115850eb790f416f165da1cb5` (immutable HF commit) | same; probe `model_pin` matches `refs/main` on disk |
| Weights | bf16, no quantization | probe `model_pin.dtype`, `quantization` |
| Architecture | `Qwen3_5ForConditionalGeneration`, vision-language | probe `model_pin` (`has_vision: true`) |
| Licence | Apache-2.0 | model card |
| GPUs | one A100 80GB (GPU 3), tensor parallel 1 | script default `LOCAL_MODEL_GPUS=3` |
| Context | 32,768 tokens (`--max-model-len`) | script default |

Reasons for this choice:

- **Fits one A100 in bf16.** 27 B parameters in bf16 are about 54 GB of
  weights; with `--gpu-memory-utilization 0.90` vLLM reserves about 72 GiB and
  the rest becomes KV cache, enough for 32k context. No quantization means no
  quantization error to account for in the results. The other three GPUs stay
  free.
- **Vision.** RCA cases include a PNG calibration figure; a text-only model
  would get `unsupported_modality` rows for those (`runner.py`).
- **Tool calls.** Condition E5 gives the model Inspect tools
  (`bench/tools.py`); `--tool-call-parser qwen3_coder` with
  `--enable-auto-tool-choice` parses Qwen3's tool-call format into OpenAI
  `tool_calls`.
- **Reasoning separated from the answer.** `--reasoning-parser qwen3` moves
  `<think>` content out of the message text. The pilot sets
  `enable_thinking: false` (Qwen chat-template switch) in
  `config/rca/pilot.yaml`, and the probe does the same.
- **Already on disk.** It is in `/fd3/hf_cache`, so the server runs with
  `HF_HUB_OFFLINE=1` and never downloads.

32k is a choice, not the model's maximum: it bounds KV-cache memory on one
GPU. Prompts over the limit are rejected with HTTP 400 rather than truncated
(probe, section 4).

### Where vLLM comes from

`scripts/rca_serve_vllm.sh` reuses the pixi environment `gpu` of
`~/metascience-and-AI` (`VLLM_PIXI_MANIFEST`, `VLLM_PIXI_ENV`) instead of
installing vLLM a second time. Verified in that environment: vLLM 0.35.0,
torch 2.14.0+cu130 (`torch.version.cuda` = 13.0). That environment's
`pixi.toml` declares `system-requirements = { cuda = "12" }`, which only sets
a minimum for the driver; the installed torch wheel is the CUDA 13.0 build,
which the 13.3 driver supports.

If `~/metascience-and-AI` moves or its lock changes, the vLLM version changes
with it. Record the version from the log header when reporting results.

### Start, status, stop

```bash
cd ~/repere
export REPERE_EVAL_DATA_DIR=/fd3/repere_eval   # script default is the same

scripts/rca_serve_vllm.sh start       # background; refuses if the GPU already has a compute process
until curl -sf http://127.0.0.1:8010/health; do sleep 10; done   # loading takes minutes
scripts/rca_serve_vllm.sh status      # pid, /v1/models, nvidia-smi for the selected GPU(s)
scripts/rca_serve_vllm.sh stop        # TERM to the process group, KILL after 30 s
scripts/rca_serve_vllm.sh foreground  # same command, attached to the terminal
```

What the script does (read from the script, not inferred):

- Runs `pixi run --manifest-path $VLLM_PIXI_MANIFEST -e $VLLM_PIXI_ENV vllm serve ...`
  with `--revision`, `--host`, `--port`, `--tensor-parallel-size` (number of
  comma-separated GPUs), `--max-model-len`, `--gpu-memory-utilization`,
  `--generation-config vllm` (vLLM defaults rather than the model's
  `generation_config.json`, so sampling is set only by the request),
  `--enable-auto-tool-choice --tool-call-parser ... --reasoning-parser ...`
  and `--limit-mm-per-prompt '{"image": 4, "video": 0}'`. With more than one
  GPU it adds `--disable-custom-all-reduce`.
- Exports `HF_HOME`, `HF_HUB_OFFLINE=1`, `CUDA_VISIBLE_DEVICES=$LOCAL_MODEL_GPUS`,
  and `NCCL_IB_DISABLE=1`, `NCCL_P2P_DISABLE=1` unless already set.
- `start` launches with `setsid` so the launcher leads a process group; `stop`
  signals that group (vLLM spawns workers) and only acts on the pid in its own
  pid file. It never stops a server it did not start.
- Writes the full command line as the first line of the log, then the server
  output: `$REPERE_EVAL_DATA_DIR/logs/vllm_<port>.log`; pid in
  `vllm_<port>.pid`.
- `start` and `foreground` also write the status file
  `$REPERE_EVAL_DATA_DIR/logs/vllm_<port>.json` (schema `rca.vllm_status.v0.1`:
  model id, revision, `max_model_len`, tool and reasoning parsers, GPUs, host,
  port, pid, start time); `stop` removes it. The runner reads it for a loopback
  endpoint whose pid is alive, refuses to run when the served revision differs
  from `LOCAL_MODEL_REVISION`, and records it in `run.json` → `model.served_status`
  (a missing file is a warning, "served revision not verified").

### Configuration (environment variables)

| Variable | Default | Notes |
|---|---|---|
| `LOCAL_MODEL_ID` | `Qwen/Qwen3.6-27B` | also read by `config/rca/endpoints.yaml` |
| `LOCAL_MODEL_REVISION` | `1cda14dd…165da1cb5` | must exist in `HF_HOME` (offline) |
| `LOCAL_MODEL_GPUS` | `3` | `CUDA_VISIBLE_DEVICES`; e.g. `2,3` gives tensor parallel 2 |
| `LOCAL_MODEL_PORT` | `8010` | |
| `LOCAL_MODEL_HOST` | `127.0.0.1` | see "Loopback binding" |
| `LOCAL_MODEL_MAX_LEN` | `32768` | |
| `LOCAL_MODEL_GPU_UTIL` | `0.90` | fraction of GPU memory vLLM reserves |
| `LOCAL_MODEL_TOOL_PARSER` | `qwen3_coder` | change with the model family |
| `LOCAL_MODEL_REASONING_PARSER` | `qwen3` | |
| `LOCAL_MODEL_API_KEY` | unset | optional, see below |
| `VLLM_PIXI_MANIFEST` | `~/metascience-and-AI/pixi.toml` | |
| `VLLM_PIXI_ENV` | `gpu` | |
| `HF_HOME` | `/fd3/hf_cache` | |
| `REPERE_EVAL_DATA_DIR` | `/fd3/repere_eval` | logs go to `logs/` under it |

The client side reads `LOCAL_MODEL_BASE_URL` (default
`http://127.0.0.1:8010/v1`), `LOCAL_MODEL_ID`, `LOCAL_MODEL_REVISION`,
`LOCAL_MODEL_API_KEY` and `LOCAL_MODEL_GPUS` through
`config/rca/endpoints.yaml` and `bench/endpoints.py`. If you change the port
or the model for the server, export the same values for the client (or put
them in a `.env` at the repository root; `.env` and `.env.*` are gitignored).

### GPU selection

Choose GPUs that are idle: `nvidia-smi --query-compute-apps=pid,used_memory --format=csv`.
`start` refuses (exit 3) if any selected GPU already has a compute process. At
inventory all four GPUs were idle; the RCA server now occupies GPU 3 only
(73,121 / 81,920 MiB used, of which most is vLLM's 90 % reservation, not
load). The probe and the runner sample memory only on the GPUs named by
`LOCAL_MODEL_GPUS` (`GPUSampler` in `runner.py`).

### Loopback binding and the optional API key

The default bind address is `127.0.0.1`: the server is reachable only from
this machine (or through an SSH forward that someone with a login sets up).
vLLM started without a key accepts any request, so binding to a public
interface would expose an unauthenticated model server. The script enforces
this: with `LOCAL_MODEL_HOST` other than `127.0.0.1`/`localhost` and no
`LOCAL_MODEL_API_KEY` it exits with status 2.

If you set `LOCAL_MODEL_API_KEY`, the script passes it to vLLM as
`VLLM_API_KEY` through the environment (never on the command line, where `ps`
would show it), and `status` sends it as a Bearer token. The client reads the
same variable. A key is not a substitute for a firewall; prefer loopback plus
SSH forwarding (section 5).

## 4. Probing the endpoint

`bench/probe.py` checks that an OpenAI-compatible server behaves as the
evaluation assumes before any run is trusted:

```bash
pixi run -e rca rca-probe                 # local endpoint, all checks
pixi run -e rca rca-connectivity          # reachability of every configured endpoint
pixi run -e rca python -m repere_suites.rca.bench.probe --target remote_gemma   # when configured
pixi run -e rca python -m repere_suites.rca.bench.probe --skip image,latency
```

Checks (temperature 0, `enable_thinking: false`):

| Check | What passes |
|---|---|
| `basic` | "pong" returned for a fixed prompt |
| `json_schema` | `response_format` JSON schema output parses, validates, and has the right value (0.05 s/day) |
| `tool_call` | model calls `get_station_epochs` with `XX.SYN01`, receives the result, answers "3" |
| `image` | a solid red 64x64 PNG is named "red" |
| `context` | a needle at the start of a prompt about 1,024 tokens below `max_model_len` is recalled, and an over-limit prompt is rejected (not silently truncated) |
| `latency` | three streamed 256-token answers; median time to first token and decode rate (informational) |
| `usage` | every non-streamed response reported prompt and completion tokens |

The report also records the endpoint (key name and whether it is set, never
the key), GPU memory before and after, and `model_pin`: what is on disk in
`HF_HOME` for the model (revision, dtype, quantization, architectures, vision,
sha256 of `model.safetensors.index.json`). Reports go to
`$REPERE_EVAL_DATA_DIR/probes/probe_<target>_<UTC stamp>.json`. Exit status is
0 only if every check passed.

### Last results (verified)

Report `/fd3/repere_eval/probes/probe_local_20261220T052539Z.json`
(2026-12-20 05:25 UTC):

| Check | Result |
|---|---|
| basic | PASS (`pong`) |
| json_schema | PASS (`{"drift_s_per_day": 0.05, "unit": "s/day"}`) |
| tool_call | PASS (one call, correct arguments, final answer "3 deployment epochs") |
| image | PASS (`Red`) |
| context | PASS: needle recalled at 28,607 prompt tokens; over-limit request rejected with HTTP 400 |
| usage | PASS (6 of 6 responses) |
| latency | TTFT median 0.089 s; decode median 27.7 tokens/s single stream at 256 tokens |
| GPU 3 memory | 73,121 / 81,920 MiB after the probe |
| model_pin | revision `1cda14dd…` present, bf16, no quantization, `Qwen3_5ForConditionalGeneration`, vision |

At about 28 tokens/s, an 8,192-token answer takes about 5 minutes single
stream. vLLM batches concurrent requests, so throughput across samples can be
higher than this single-stream figure; aggregate throughput has not been
measured.

### Findings from the live smoke test

- With `max_tokens: 2048`, three answers were cut off while the model was doing
  visible step-by-step arithmetic. The pilot therefore uses `max_tokens: 8192`
  (`config/rca/pilot.yaml`), and `scoring.failure_reason` records
  `truncated_max_tokens` separately so truncation is never counted as a wrong
  answer without being visible.
- The E5 tool loop was verified live: the model called `fit_clock_drift` and
  `find_waveform_gaps` with correct arguments.

## 5. Connecting to Machine 1 (Atlas API, Gemma)

Status: **not configured.** The Atlas API is not reachable from this machine,
no `ATLAS_*` or `REMOTE_GEMMA_*` variables are set, and the Machine 1 address
is not recorded here. Runs so far use the synthetic mock Atlas
(`retrieval.backend: mock` in `config/rca/pilot.yaml`; `bench/mock_corpus.py`,
`bench/mock_services.py`), and every retrieval record says so.

The plan, when access exists, is SSH local port forwarding from Machine 2,
so that both services stay bound to loopback on Machine 1 and nothing new is
opened on either machine's network interfaces:

```bash
# On Machine 2. <user>@<machine-1> comes from your own ~/.ssh/config, not from this repo.
# Atlas Graph-RAG API: its compose file publishes 127.0.0.1:${GRAPHRAG_API_PORT:-8000} on Machine 1.
# Gemma: an OpenAI-compatible server on Machine 1's loopback, port <gemma-port>.
ssh -N -o ExitOnForwardFailure=yes \
    -L 127.0.0.1:18000:127.0.0.1:8000 \
    -L 127.0.0.1:18020:127.0.0.1:<gemma-port> \
    <user>@<machine-1>
```

Then, in `.env` (gitignored) or the shell on Machine 2:

```bash
ATLAS_API_URL=http://127.0.0.1:18000
ATLAS_API_KEY=...            # Atlas requires X-API-Key; get it from the Atlas maintainers
ATLAS_BUILD_ID=...           # corpus/graph version (Atlas /health does not report it)
REMOTE_GEMMA_BASE_URL=http://127.0.0.1:18020/v1
REMOTE_GEMMA_MODEL_ID=...
REMOTE_GEMMA_API_KEY=...     # if the Gemma server requires one
```

and check with `pixi run -e rca rca-connectivity`. Retrieval switches to the
real API with `retrieval.backend: atlas` in the experiment config
(`make_retriever` in `bench/retrieval.py` requires `ATLAS_API_URL`).

Rules:

- **Never expose an unauthenticated service.** Do not bind vLLM, the mock
  Atlas, or a forward to `0.0.0.0`; always give the `127.0.0.1:` prefix to
  `-L`. Do not use `-g` or `GatewayPorts`. Do not open firewall ports for
  these services.
- Keep the forward local ports (18000 for Atlas, 18020 for Gemma in the
  example) different from the mock Atlas port (18001, `rca-mock-atlas`) and
  the local vLLM port (8010), so a run cannot silently talk to the wrong
  service.
- Keys live only in the environment or `.env`. `Endpoint.public()` and the
  probe write the variable name and `api_key_set`, never the value; the base
  URL is recorded without userinfo, query or fragment (`endpoints.public_url`).
- Atlas content is proprietary: retrieved Atlas chunks go to
  `$REPERE_EVAL_DATA_DIR` run directories only, never to the repository
  (`docs/holdout_policy.md`). Every retrieved record is checked for leaked
  evaluation material (`bench/retrieval.py` `check_record_leakage`).

## 6. Reproducing the setup from scratch

```bash
# 1. Repositories (SSH key access to GitHub works on this machine)
git clone git@github.com:mdenolle/repere.git ~/repere
cd ~/repere && git switch feature/rca-evaluation

# 2. Private data root
mkdir -p /fd3/repere_eval && chmod 700 /fd3/repere_eval
export REPERE_EVAL_DATA_DIR=/fd3/repere_eval HF_HOME=/fd3/hf_cache

# 3. Evaluation environment
pixi install -e rca
pixi run -e rca rca-test

# 4. vLLM environment (reused from ~/metascience-and-AI, env "gpu")
pixi install --manifest-path ~/metascience-and-AI/pixi.toml -e gpu

# 5. Weights: already in /fd3/hf_cache. On a fresh machine, download the pinned
#    revision once with network access (the server itself runs offline):
#    pixi run -e rca python -c "from huggingface_hub import snapshot_download; \
#      snapshot_download('Qwen/Qwen3.6-27B', revision='1cda14dd71a3f47115850eb790f416f165da1cb5')"

# 6. Serve and probe
scripts/rca_serve_vllm.sh start
until curl -sf http://127.0.0.1:8010/health; do sleep 10; done
pixi run -e rca rca-probe

# 7. Synthetic pilot (5 SYNTHETIC cases x E0, E1, E4 x 3 epochs = 45 responses)
pixi run -e rca rca-pilot
# or without a GPU or server (mock model, all six conditions; writes to
# $REPERE_EVAL_DATA_DIR/runs-offline, default <repo>/data/private/runs-offline):
pixi run -e rca rca-pilot-offline

# 8. Free the GPU when done
scripts/rca_serve_vllm.sh stop
```

## 7. Not yet available

| Item | Status |
|---|---|
| Atlas Graph-RAG API from Machine 2 | not reachable; mock used, labelled synthetic |
| Gemma on Machine 1 | not configured (`remote_gemma` endpoint has no URL) |
| Machine 1 address | unknown here; keep it in personal SSH config, not in the repo |
| Private RCA dataset on Hugging Face (`coszo-hub/rca-benchmark-private`) | not accessed: no HF token on this machine |
| `RCA_HF_Template.zip` | not found |
| Commercial providers (`anthropic`, `openai` in `endpoints.yaml`) | configured by variable name only; the pilot never calls them |
| Other models in `/fd3/hf_cache` | downloaded, not yet probed with the RCA probe; need their own tool and reasoning parsers |
