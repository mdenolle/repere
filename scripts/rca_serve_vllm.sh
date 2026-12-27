#!/usr/bin/env bash
# Serve one local open-weight model with vLLM's OpenAI-compatible API, for the
# Repère-RCA evaluations (docs/rca_gpu_setup.md).
#
#   scripts/rca_serve_vllm.sh start     # background, logs to $REPERE_EVAL_DATA_DIR/logs
#   scripts/rca_serve_vllm.sh status    # pid, /v1/models, GPU memory
#   scripts/rca_serve_vllm.sh stop      # stops only the server this script started
#   scripts/rca_serve_vllm.sh foreground
#
# Everything is configurable through the environment (defaults in brackets):
#   LOCAL_MODEL_ID          [Qwen/Qwen3.6-27B]
#   LOCAL_MODEL_REVISION    [1cda14dd71a3f47115850eb790f416f165da1cb5]  immutable HF commit
#   LOCAL_MODEL_PATH        []           folder with weights that are not on the Hub (an edited model,
#                           docs/edited_models.md); served under the name LOCAL_MODEL_ID
#   LOCAL_MODEL_GPUS        [3]          CUDA_VISIBLE_DEVICES; tensor parallel = count
#   LOCAL_MODEL_PORT        [8010]
#   LOCAL_MODEL_HOST        [127.0.0.1]  never 0.0.0.0 without an API key and a firewall
#   LOCAL_MODEL_MAX_LEN     [32768]
#   LOCAL_MODEL_GPU_UTIL    [0.90]
#   LOCAL_MODEL_TOOL_PARSER [qwen3_coder] LOCAL_MODEL_REASONING_PARSER [qwen3]; set the
#                           reasoning parser to "none" for models without a thinking mode
#   LOCAL_MODEL_IMAGES      [4]          images per prompt; 0 for text-only models
#   LOCAL_MODEL_EXTRA_ARGS  []           extra vLLM flags, space-separated
# Per-model values live in config/models/open_models.yaml; `python -m
# repere_suites.dvv.bench.serve <name> start` exports them and calls this script.
#   LOCAL_MODEL_API_KEY     optional; when set vLLM requires it as a Bearer token
#   VLLM_PIXI_MANIFEST      pixi.toml of the environment that has vLLM
#                           [~/metascience-and-AI/pixi.toml, env "gpu": vLLM 0.35.0, torch 2.14.0+cu130 (reports CUDA 13.0)]
#   VLLM_PIXI_ENV           [gpu]
#   HF_HOME                 [/fd3/hf_cache]
#   REPERE_EVAL_DATA_DIR    [/fd3/repere_eval]
#
# The server is started with HF_HUB_OFFLINE=1: it serves the weights already in
# HF_HOME at the pinned revision and never downloads.
#
# start/foreground also write $REPERE_EVAL_DATA_DIR/logs/vllm_<port>.json (model_id,
# revision, max_model_len, parsers, gpus, pid, started_at). The RCA runner reads it
# (same REPERE_EVAL_DATA_DIR, port from the endpoint URL) and refuses to run when the
# served revision differs from LOCAL_MODEL_REVISION. stop removes it.
set -euo pipefail

: "${LOCAL_MODEL_ID:=Qwen/Qwen3.6-27B}"
: "${LOCAL_MODEL_REVISION:=1cda14dd71a3f47115850eb790f416f165da1cb5}"
: "${LOCAL_MODEL_PATH:=}"
: "${LOCAL_MODEL_GPUS:=3}"
: "${LOCAL_MODEL_PORT:=8010}"
: "${LOCAL_MODEL_HOST:=127.0.0.1}"
: "${LOCAL_MODEL_MAX_LEN:=32768}"
: "${LOCAL_MODEL_GPU_UTIL:=0.90}"
: "${LOCAL_MODEL_TOOL_PARSER:=qwen3_coder}"
: "${LOCAL_MODEL_REASONING_PARSER=qwen3}"
: "${LOCAL_MODEL_IMAGES:=4}"
: "${LOCAL_MODEL_EXTRA_ARGS:=}"
: "${LOCAL_MODEL_CHAT_TEMPLATE:=}"   # file replacing the model's own chat template (empty = model's own)
: "${VLLM_PIXI_MANIFEST:=$HOME/metascience-and-AI/pixi.toml}"
: "${VLLM_PIXI_ENV:=gpu}"
: "${HF_HOME:=/fd3/hf_cache}"
: "${REPERE_EVAL_DATA_DIR:=/fd3/repere_eval}"

LOG_DIR="$REPERE_EVAL_DATA_DIR/logs"
PID_FILE="$LOG_DIR/vllm_${LOCAL_MODEL_PORT}.pid"
LOG_FILE="$LOG_DIR/vllm_${LOCAL_MODEL_PORT}.log"
STATUS_FILE="$LOG_DIR/vllm_${LOCAL_MODEL_PORT}.json"
mkdir -p "$LOG_DIR"

json_str() {  # minimal JSON string escaping (backslash, double quote)
  local v=${1//\\/\\\\}
  printf '"%s"' "${v//\"/\\\"}"
}

write_status() {  # $1: pid of the server process
  local tmp="$STATUS_FILE.tmp.$$"
  {
    printf '{\n'
    printf '  "schema": "rca.vllm_status.v0.1",\n'
    printf '  "model_id": %s,\n' "$(json_str "$LOCAL_MODEL_ID")"
    printf '  "revision": %s,\n' "$(json_str "$LOCAL_MODEL_REVISION")"
    printf '  "weights_path": %s,\n' "$(json_str "$LOCAL_MODEL_PATH")"
    printf '  "max_model_len": %d,\n' "$LOCAL_MODEL_MAX_LEN"
    printf '  "tool_call_parser": %s,\n' "$(json_str "$LOCAL_MODEL_TOOL_PARSER")"
    printf '  "reasoning_parser": %s,\n' "$(json_str "$LOCAL_MODEL_REASONING_PARSER")"
    printf '  "chat_template": %s,\n' "$(json_str "$LOCAL_MODEL_CHAT_TEMPLATE")"
    printf '  "gpus": %s,\n' "$(json_str "$LOCAL_MODEL_GPUS")"
    printf '  "host": %s,\n' "$(json_str "$LOCAL_MODEL_HOST")"
    printf '  "port": %d,\n' "$LOCAL_MODEL_PORT"
    printf '  "pid": %d,\n' "$1"
    printf '  "started_at": %s\n' "$(json_str "$(date -u +%Y-%m-%dT%H:%M:%SZ)")"
    printf '}\n'
  } > "$tmp"
  mv -f "$tmp" "$STATUS_FILE"
}

if [[ "$LOCAL_MODEL_HOST" != "127.0.0.1" && "$LOCAL_MODEL_HOST" != "localhost" && -z "${LOCAL_MODEL_API_KEY:-}" ]]; then
  echo "refusing to bind $LOCAL_MODEL_HOST without LOCAL_MODEL_API_KEY (unauthenticated public service)" >&2
  exit 2
fi

tp=$(awk -F, '{print NF}' <<<"$LOCAL_MODEL_GPUS")

if [[ -n "$LOCAL_MODEL_PATH" ]]; then weights=("$LOCAL_MODEL_PATH" --served-model-name "$LOCAL_MODEL_ID")
else weights=("$LOCAL_MODEL_ID" --revision "$LOCAL_MODEL_REVISION"); fi

cmd=(pixi run --manifest-path "$VLLM_PIXI_MANIFEST" -e "$VLLM_PIXI_ENV"
  vllm serve "${weights[@]}"
  --host "$LOCAL_MODEL_HOST" --port "$LOCAL_MODEL_PORT"
  --tensor-parallel-size "$tp"
  --max-model-len "$LOCAL_MODEL_MAX_LEN"
  --gpu-memory-utilization "$LOCAL_MODEL_GPU_UTIL"
  --generation-config vllm
  --enable-auto-tool-choice --tool-call-parser "$LOCAL_MODEL_TOOL_PARSER"
)
[[ -n "$LOCAL_MODEL_REASONING_PARSER" && "$LOCAL_MODEL_REASONING_PARSER" != none ]] && \
  cmd+=(--reasoning-parser "$LOCAL_MODEL_REASONING_PARSER")
[[ -n "$LOCAL_MODEL_CHAT_TEMPLATE" ]] && cmd+=(--chat-template "$LOCAL_MODEL_CHAT_TEMPLATE")
(( LOCAL_MODEL_IMAGES > 0 )) && cmd+=(--limit-mm-per-prompt "{\"image\": $LOCAL_MODEL_IMAGES, \"video\": 0}")
# shellcheck disable=SC2206  # word splitting intended
[[ -n "$LOCAL_MODEL_EXTRA_ARGS" ]] && cmd+=($LOCAL_MODEL_EXTRA_ARGS)
(( tp > 1 )) && cmd+=(--disable-custom-all-reduce)

# API key goes through the environment, never on the command line (ps shows argv).
export HF_HOME HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="$LOCAL_MODEL_GPUS"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}" NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
[[ -n "${LOCAL_MODEL_API_KEY:-}" ]] && export VLLM_API_KEY="$LOCAL_MODEL_API_KEY"

case "${1:-status}" in
  start)
    if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      echo "already running (pid $(cat "$PID_FILE")) on $LOCAL_MODEL_HOST:$LOCAL_MODEL_PORT"; exit 0
    fi
    busy=$(nvidia-smi -i "$LOCAL_MODEL_GPUS" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c . || true)
    if (( busy > 0 )); then
      echo "GPU(s) $LOCAL_MODEL_GPUS already have $busy compute process(es); pick free GPUs with LOCAL_MODEL_GPUS" >&2; exit 3
    fi
    echo "${cmd[*]}" > "$LOG_FILE"
    setsid "${cmd[@]}" >>"$LOG_FILE" 2>&1 < /dev/null &
    echo $! > "$PID_FILE"
    write_status "$(cat "$PID_FILE")"
    echo "started pid $(cat "$PID_FILE") on http://$LOCAL_MODEL_HOST:$LOCAL_MODEL_PORT/v1 (GPU $LOCAL_MODEL_GPUS); log $LOG_FILE"
    echo "wait for readiness: until curl -sf http://$LOCAL_MODEL_HOST:$LOCAL_MODEL_PORT/health; do sleep 10; done"
    ;;
  stop)
    if [[ -f "$PID_FILE" ]]; then
      pid=$(cat "$PID_FILE")
      # setsid made the launcher a process-group leader: stop the whole group (vLLM spawns workers).
      kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
      for _ in $(seq 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
      kill -0 "$pid" 2>/dev/null && kill -KILL -- "-$pid" 2>/dev/null || true
      rm -f "$PID_FILE" "$STATUS_FILE"; echo "stopped $pid"
    else
      echo "no pid file at $PID_FILE; nothing started by this script"
    fi
    ;;
  status)
    [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null && echo "pid $(cat "$PID_FILE") running" || echo "not running (by this script)"
    curl -sf ${LOCAL_MODEL_API_KEY:+-H "Authorization: Bearer $LOCAL_MODEL_API_KEY"} "http://$LOCAL_MODEL_HOST:$LOCAL_MODEL_PORT/v1/models" | head -c 600; echo
    nvidia-smi -i "$LOCAL_MODEL_GPUS" --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
    ;;
  foreground)
    write_status "$$"   # exec keeps this pid
    exec "${cmd[@]}"
    ;;
  *) echo "usage: $0 start|stop|status|foreground" >&2; exit 2 ;;
esac
