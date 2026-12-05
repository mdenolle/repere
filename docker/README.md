# Repère sandbox image

A pinned execution environment for the STA/LTA suite scorers and the
ReAct agent's `python_session` tool. Same Python, same library versions
across every contributor's machine and CI.

## Build locally

From the repo root:

```bash
docker build -f docker/sandbox.Dockerfile -t repere-sandbox:dev .
```

The build is single-stage and finishes in ~2 minutes on a cold cache,
~10 seconds on a warm one. Final image size is ~700 MB (driven by
numpy + scipy + matplotlib + obspy + scikit-image).

## Run the sandbox path locally

The host-Python sandbox is the default. Opt into the Docker sandbox
with one env var:

```bash
REPERE_USE_DOCKER_SANDBOX=1 REPERE_SANDBOX_IMAGE=repere-sandbox:dev pytest
```

`REPERE_SANDBOX_IMAGE` defaults to `ghcr.io/mdenolle/repere-sandbox:latest`
once the CI workflow has pushed an image. Pin a release instead of `latest`
for anything whose numbers you intend to publish: the current pin is
`ghcr.io/mdenolle/repere-sandbox:v0.5.0`, and that is what the RCA seed
records under `src/repere_suites/rca/seeds/` name. Images published before
the Repère rename carry the old `frugalmind-sandbox` name and are kept so
v0.4.0 results stay reproducible.

## Pinned versions

| Library | Pin | Why pinned here |
| --- | --- | --- |
| Python | 3.10 (slim-bookworm) | Matches the project's test target. |
| numpy | 1.26.4 | Held below 2.0 — obspy 1.4.1 hasn't declared numpy 2 compatibility, and bumping silently changes float-printing in plot golden text. |
| scipy | 1.13.1 | Last release with broad obspy compatibility before the FFT API churn. |
| matplotlib | 3.9.2 | Backend pinned via `MPLBACKEND=Agg` env. |
| scikit-image | 0.24.0 | SSIM API stable since 0.20; this is the last release with the public-API helpers used by the plot scorer. |
| obspy | 1.4.1 | Current stable. |
| PyYAML | 6.0.2 | Stable. |

When you bump any of these, regenerate the plot goldens
(`python scripts/build_plot_goldens.py`) and verify the drift tests
still pass against the committed PNGs.

## CI

`.github/workflows/sandbox-image.yml` builds the image on every PR and
pushes to GHCR (`ghcr.io/mdenolle/repere-sandbox`) on tag pushes
and merges to `main`. `.github/workflows/sandbox-parity.yml` runs the
relevant test set twice — once with `REPERE_USE_DOCKER_SANDBOX=0` (host
Python), once with `REPERE_USE_DOCKER_SANDBOX=1` against the locally-built
`repere-sandbox:ci` tag — and the dual-job matches the ROADMAP P2.2
acceptance criterion. The pre-existing `.github/workflows/evals.yml`
runs Pixi smoke tests and is unrelated to the sandbox parity flow.

## seismo_agents image (`seismo_agents.Dockerfile`) — UNTESTED

The sandbox for the `seismo_agents` suite: Python 3.12, git, jq, pixi, and the seismo-agents
plugin at commit e1eabce5 laid out as a local marketplace in `/opt/seismo-agents-marketplace`,
without the plugin's eval files, with its pixi environment installed from `pixi.lock` so its
tools run in a container with no network. `seismo_agents.compose.yaml` is the Inspect sandbox
spec (`network_mode: none`, working directory `/work`). It has never been built: the authoring
host has no Docker daemon.

```bash
docker build -f docker/seismo_agents.Dockerfile -t repere/seismo-agents:e1eabce5 docker
# offline checks before any live run
docker run --rm --network=none repere/seismo-agents:e1eabce5 \
    /opt/seismo-agents-marketplace/plugins/seismo-agents/bin/seismo depth --help
docker run --rm --network=none repere/seismo-agents:e1eabce5 \
    test ! -e /opt/seismo-agents-marketplace/plugins/seismo-agents/evals
pixi run -e eval inspect eval src/repere_suites/seismo_agents/inspect_tasks.py@seismo_agents \
    -T baseline=good --model mockllm/model          # docker sandbox, no model: 1.0
```

Claude Code itself is not in the image: `inspect_swe` downloads it on the host and copies it in.
