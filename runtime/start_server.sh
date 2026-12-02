#!/usr/bin/env bash
set -euo pipefail

# Task 2.1: Deterministic local llama-server on :8080 (Vulkan iGPU, Q8_0 KV, explicit thinking toggle)
#
# Usage:
#   ./runtime/start_server.sh [options]
#
# Options / Env vars:
#   --model, -m <preset|path>   q4 | qad-q4_0 | q8 | q8_0 | q4_k_m | dus-q4 | dus-q8 | /path/to.gguf
#                               (default: MODEL=qad-q4_0 -> models/LFM3-1.7B-QAD-Q4_0.gguf)
#   --thinking <off|on|concise> Thinking mode toggle (default: THINKING=off; LFM3 enables <think> by default)
#   --reasoning-budget <N>      Override token budget for thinking (0=off, -1=unrestricted, N>0=cap)
#   --host <addr>               Bind address (default: HOST=127.0.0.1)
#   --port <port>               Listen port (default: PORT=8080)
#   --ctx-size <N>              Context size (default: CTX_SIZE=16384)
#   --n-predict <N>             Max predicted tokens per completion (default: N_PREDICT=2048)
#   --parallel <N>              Parallel slots (default: PARALLEL=1; total ctx = CTX_SIZE * PARALLEL if >1)
#   --alias <name>              Served model alias for /v1/models (default: derived from GGUF filename)
#   --help, -h                  Show this help

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVER_BIN="${SERVER_BIN:-${ROOT_DIR}/engines/llama.cpp/build-vk/bin/llama-server}"
MODELS_DIR="${MODELS_DIR:-${ROOT_DIR}/models}"

MODEL="${MODEL:-qad-q4_0}"
THINKING="${THINKING:-off}"
REASONING_BUDGET="${REASONING_BUDGET:-}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
CTX_SIZE="${CTX_SIZE:-16384}"
N_PREDICT="${N_PREDICT:-2048}"
PARALLEL="${PARALLEL:-1}"
TEMP="${TEMP:-0.1}"
TOP_K="${TOP_K:-50}"
REPEAT_PENALTY="${REPEAT_PENALTY:-1.1}"
ALIAS="${ALIAS:-}"
CACHE_RAM="${CACHE_RAM:-4096}"
EXTRA_ARGS=()

usage() {
  sed -n '3,22p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -m|--model)
      MODEL="$2"; shift 2 ;;
    --thinking)
      THINKING="$2"; shift 2 ;;
    --reasoning-budget)
      REASONING_BUDGET="$2"; shift 2 ;;
    --host)
      HOST="$2"; shift 2 ;;
    --port)
      PORT="$2"; shift 2 ;;
    --ctx-size)
      CTX_SIZE="$2"; shift 2 ;;
    --n-predict)
      N_PREDICT="$2"; shift 2 ;;
    --parallel)
      PARALLEL="$2"; shift 2 ;;
    --alias)
      ALIAS="$2"; shift 2 ;;
    -h|--help)
      usage; exit 0 ;;
    --)
      shift; EXTRA_ARGS+=("$@"); break ;;
    *)
      EXTRA_ARGS+=("$1"); shift ;;
  esac
done

resolve_model() {
  local spec="$1"
  if [[ -f "${spec}" ]]; then
    echo "${spec}"
    return
  fi
  if [[ -f "${MODELS_DIR}/${spec}" ]]; then
    echo "${MODELS_DIR}/${spec}"
    return
  fi
  case "${spec,,}" in
    q4|qad|qad-q4_0|q4_0|speed|fast)
      echo "${MODELS_DIR}/LFM3-1.7B-QAD-Q4_0.gguf" ;;
    q8|q8_0|precision|ref)
      echo "${MODELS_DIR}/LFM3-1.7B-Q8_0.gguf" ;;
    q4_k_m|q4km)
      echo "${MODELS_DIR}/LFM3-1.7B-Q4_K_M.gguf" ;;
    dus-q4|dus28-q4)
      echo "${MODELS_DIR}/LFM3-1.7B-DUS28L-Q4_K_M.gguf" ;;
    dus-q8|dus28-q8)
      echo "${MODELS_DIR}/LFM3-1.7B-DUS28L-Q8_0.gguf" ;;
    *)
      echo "ERROR: Unknown model preset or missing file: ${spec}" >&2
      exit 1 ;;
  esac
}

if [[ ! -x "${SERVER_BIN}" ]]; then
  echo "ERROR: llama-server not found at ${SERVER_BIN}. Run scripts/02_build_engine.sh first." >&2
  exit 1
fi

MODEL_PATH="$(resolve_model "${MODEL}")"
if [[ ! -f "${MODEL_PATH}" ]]; then
  echo "ERROR: Model file not found: ${MODEL_PATH}" >&2
  exit 1
fi

if [[ -z "${ALIAS}" ]]; then
  ALIAS="$(basename "${MODEL_PATH}" .gguf)"
fi

THINK_ARGS=()
case "${THINKING,,}" in
  off|false|0|disabled|none)
    BUDGET="${REASONING_BUDGET:-0}"
    THINK_ARGS=(
      --reasoning off
      --reasoning-budget "${BUDGET}"
      --no-reasoning-preserve
      --chat-template-kwargs '{"enable_thinking":false}'
    )
    THINK_LABEL="off (enable_thinking=false, reasoning_budget=${BUDGET})"
    ;;
  concise|short)
    BUDGET="${REASONING_BUDGET:-256}"
    THINK_ARGS=(
      --reasoning on
      --reasoning-budget "${BUDGET}"
      --chat-template-kwargs '{"enable_thinking":true}'
    )
    THINK_LABEL="concise (enable_thinking=true, reasoning_budget=${BUDGET})"
    ;;
  on|true|1|enabled)
    BUDGET="${REASONING_BUDGET:--1}"
    THINK_ARGS=(
      --reasoning on
      --reasoning-budget "${BUDGET}"
      --chat-template-kwargs '{"enable_thinking":true}'
    )
    THINK_LABEL="on (enable_thinking=true, reasoning_budget=${BUDGET})"
    ;;
  *)
    echo "ERROR: Invalid --thinking value '${THINKING}'. Use off, concise, or on." >&2
    exit 1 ;;
esac

TOTAL_CTX=$(( CTX_SIZE * PARALLEL ))

echo "==> Starting llama-server (Vulkan iGPU)"
echo "    Binary     : ${SERVER_BIN}"
echo "    Model      : ${MODEL_PATH} (alias=${ALIAS})"
echo "    Endpoint   : http://${HOST}:${PORT}/v1"
echo "    Vulkan KV  : -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 --ctx-size ${TOTAL_CTX} (parallel=${PARALLEL}, ${CTX_SIZE}/slot)"
echo "    Prefix KV  : --cache-prompt --cache-ram ${CACHE_RAM} --slot-prompt-similarity 0.1"
echo "    Sampling   : temp=${TEMP} top_k=${TOP_K} repeat_penalty=${REPEAT_PENALTY} n_predict=${N_PREDICT}"
echo "    Thinking   : ${THINK_LABEL}"

exec "${SERVER_BIN}" \
  -m "${MODEL_PATH}" \
  --alias "${ALIAS}" \
  --host "${HOST}" \
  --port "${PORT}" \
  -ngl 99 \
  -fa 1 \
  -ctk q8_0 \
  -ctv q8_0 \
  --ctx-size "${TOTAL_CTX}" \
  --parallel "${PARALLEL}" \
  --n-predict "${N_PREDICT}" \
  --temp "${TEMP}" \
  --top-k "${TOP_K}" \
  --repeat-penalty "${REPEAT_PENALTY}" \
  --jinja \
  --cache-prompt \
  --cache-ram "${CACHE_RAM}" \
  --slot-prompt-similarity 0.1 \
  --metrics \
  --slots \
  "${THINK_ARGS[@]}" \
  "${EXTRA_ARGS[@]}"
