# syntax=docker/dockerfile:1
# =============================================================================
# Sandbox image for the seismo_agents suite.   UNTESTED: NEVER BUILT.
# =============================================================================
# Written on a host with no Docker daemon. Build it, then run the offline checks in
# docker/README.md ("seismo_agents image") before any live run.
#
# What it holds:
#   - Python 3 (fixture scripts use the standard library only), git (gate cases), jq (the plugin's
#     hooks), bash;
#   - pixi, and the seismo-agents plugin at the pinned commit laid out as a local marketplace in
#     /opt/seismo-agents-marketplace (.claude-plugin/marketplace.json + plugins/seismo-agents),
#     WITHOUT the plugin's eval files (evals/, evals_local/, docs/EVALUATION.md);
#   - the plugin's pixi environment, installed from its pixi.lock at build time, so `seismo ...`
#     runs inside a container started with --network=none.
#
# What it does not hold: Claude Code. inspect_swe downloads the binary on the harness host and
# copies it into the sandbox (claude_code(version="auto")), which works with no network inside.
# Bake a pinned binary here instead if you want the same Claude Code version on every run.
#
# Build (from the repository root; needs network at build time only):
#   docker build -f docker/seismo_agents.Dockerfile -t repere/seismo-agents:e9f1a536 docker
# v1 condition (claude-code+seismo-agents-1.0.0rc1; docker/seismo_agents_v1.compose.yaml): the same file
# with the v1 commit as a build argument (the commit must be fetchable, i.e. agents/plugin-v1 pushed):
#   docker build -f docker/seismo_agents.Dockerfile \
#     --build-arg PLUGIN_COMMIT=b7f70251bf531aa3af7a78ad37966e28bbdececd \
#     -t repere/seismo-agents:b7f70251 docker
# PLUGIN_COMMIT must be the full 40-character hash: the build checks it against the fetched HEAD.
# =============================================================================

FROM python:3.12-slim-bookworm

ARG PLUGIN_REPO=https://github.com/Denolle-Lab/cascadia_obs_ensemble.git
ARG PLUGIN_COMMIT=e9f1a5365cfbb423e37c9744b4b7d463658dfebf
ARG PIXI_VERSION=v0.76.2

RUN apt-get update \
 && apt-get install -y --no-install-recommends bash ca-certificates curl git jq procps \
 && rm -rf /var/lib/apt/lists/*

# pixi, system-wide
ENV PIXI_HOME=/opt/pixi
RUN curl -fsSL https://pixi.sh/install.sh | PIXI_VERSION=${PIXI_VERSION} PIXI_HOME=/opt/pixi \
      PIXI_NO_PATH_UPDATE=1 bash
# Must equal plugin_loading.SANDBOX_PATH.
ENV PATH=/opt/pixi/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

# The plugin at the pinned commit, as a directory marketplace, minus its eval files.
ARG MKT=/opt/seismo-agents-marketplace
RUN git init -q /tmp/src \
 && git -C /tmp/src remote add origin "${PLUGIN_REPO}" \
 && git -C /tmp/src fetch -q --depth 1 origin "${PLUGIN_COMMIT}" \
 && git -C /tmp/src checkout -q FETCH_HEAD \
 && test "$(git -C /tmp/src rev-parse HEAD)" = "${PLUGIN_COMMIT}" \
 && mkdir -p "${MKT}/plugins" \
 && cp -r /tmp/src/.claude-plugin "${MKT}/" \
 && cp -r /tmp/src/plugins/seismo-agents "${MKT}/plugins/" \
 && rm -rf /tmp/src \
 && cd "${MKT}/plugins/seismo-agents" \
 && rm -rf evals evals_local docs/EVALUATION.md .pytest_cache .pixi \
 && test ! -e evals && test ! -e evals_local && test ! -e docs/EVALUATION.md

# The plugin's environment from its lock file; shared cache readable by any user.
ENV PIXI_CACHE_DIR=/opt/pixi-cache \
    RATTLER_CACHE_DIR=/opt/pixi-cache \
    PIXI_FROZEN=true
RUN cd "${MKT}/plugins/seismo-agents" \
 && pixi install --frozen \
 && pixi run --frozen python -c "import seismo_agents, numpy, pandas, xarray, netCDF4, yaml" \
 && chmod -R a+rX /opt/pixi /opt/pixi-cache "${MKT}"

# The offline promise, checked at build time as far as a build can check it: the tool layer
# answers --help through bin/seismo (pixi run, frozen, no solve).
RUN "${MKT}/plugins/seismo-agents/bin/seismo" depth --help >/dev/null

WORKDIR /work
# Claude Code refuses --dangerously-skip-permissions as root unless it is told it is sandboxed.
ENV IS_SANDBOX=1
CMD ["sleep", "infinity"]
