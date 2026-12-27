#!/usr/bin/env bash
set -euo pipefail

# Task 2.1: Deterministic local llama-server on :8080 (Vulkan iGPU, Q8_0 KV, explicit thinking toggle)
#
# Usage:
#   ./runtime/start_server.sh [options]
#
# Options / Env vars:
#   --model, -m <preset|path>   q4 | qad-q4_0 | q8 | q8_0 | q4_k_m | dus-q4 | dus-q8
#                               | minicpm5-q4_0 | minicpm5-q4_k_m | minicpm5-q8_0
#                               | nanbeige-q4_k_m | nanbeige-q6_k | nanbeige-q8_0 | /path/to.gguf
#                               (default: MODEL=qad-q4_0 -> models/LFM3-1.7B-QAD-Q4_0.gguf)
#   --thinking <off|on|concise> Thinking mode toggle (default: THINKING=off)
#   --reasoning-budget <N>      Override token budget for thinking (0=off, -1=unrestricted, N>0=cap)
#   --ngl <N>                   GPU layers to offload (default: NGL=99; 0 = CPU-only)
#   --threads <N>               CPU threads (optional; unset lets llama-server pick default)
#   --cpu-moe                   Keep all MoE expert weights on CPU (for MoE hybrid offload)
#   --n-cpu-moe <N>             Keep first N MoE layers' experts on CPU
#   --dspark [path]             Enable DSpark speculative decoding (default draft: models/MiniCPM5-15B-A2.5B-DSpark.gguf)
#   --spec-draft-n-max <N>      Max speculative tokens per round for DSpark (default: SPEC_DRAFT_N_MAX=3)
#   --temp <val>                Sampling temperature (default: TEMP=0.1)
#   --top-p <val>               Top-p sampling (optional)
#   --top-k <val>               Top-k sampling (default: TOP_K=50)
#   --min-p <val>               Min-p sampling (auto-defaults to 0 for MiniCPM5 models)
#   --repeat-penalty <val>      Repeat penalty (default: REPEAT_PENALTY=1.1)
#   --presence-penalty <val>    Presence penalty (optional)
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
NGL="${NGL:-99}"
THREADS="${THREADS:-}"
CPU_MOE="${CPU_MOE:-0}"
N_CPU_MOE="${N_CPU_MOE:-}"
DSPARK="${DSPARK:-}"
SPEC_DRAFT_N_MAX="${SPEC_DRAFT_N_MAX:-3}"
SPEC_DRAFT_NGL="${SPEC_DRAFT_NGL:-99}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
CTX_SIZE="${CTX_SIZE:-16384}"
N_PREDICT="${N_PREDICT:-2048}"
PARALLEL="${PARALLEL:-1}"
TEMP="${TEMP:-0.1}"
TOP_P="${TOP_P:-}"
TOP_K="${TOP_K:-50}"
MIN_P="${MIN_P:-}"
REPEAT_PENALTY="${REPEAT_PENALTY:-1.1}"
PRESENCE_PENALTY="${PRESENCE_PENALTY:-}"
ALIAS="${ALIAS:-}"
CACHE_RAM="${CACHE_RAM:-4096}"
EXTRA_ARGS=()

usage() {
  sed -n '3,34p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -m|--model)
      MODEL="$2"; shift 2 ;;
    --thinking)
      THINKING="$2"; shift 2 ;;
    --reasoning-budget)
      REASONING_BUDGET="$2"; shift 2 ;;
    --ngl|-ngl)
      NGL="$2"; shift 2 ;;
    --threads|-t)
      THREADS="$2"; shift 2 ;;
    --cpu-moe|-cmoe)
      CPU_MOE="1"; shift ;;
    --n-cpu-moe|-ncmoe)
      N_CPU_MOE="$2"; shift 2 ;;
    --dspark)
      if [[ $# -ge 2 && "$2" != -* ]]; then
        DSPARK="$2"; shift 2
      else
        DSPARK="on"; shift
      fi ;;
    --spec-draft-n-max)
      SPEC_DRAFT_N_MAX="$2"; shift 2 ;;
    --temp)
      TEMP="$2"; shift 2 ;;
    --top-p)
      TOP_P="$2"; shift 2 ;;
    --top-k)
      TOP_K="$2"; shift 2 ;;
    --min-p)
      MIN_P="$2"; shift 2 ;;
    --repeat-penalty)
      REPEAT_PENALTY="$2"; shift 2 ;;
    --presence-penalty)
      PRESENCE_PENALTY="$2"; shift 2 ;;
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
    minicpm5-q4|minicpm5-q4_0|mcpm5-q4|mcpm5-q4_0)
      echo "${MODELS_DIR}/MiniCPM5-15B-A2.5B-Q4_0.gguf" ;;
    minicpm5-q4_k_m|minicpm5-q4km|mcpm5-q4km)
      echo "${MODELS_DIR}/MiniCPM5-15B-A2.5B-Q4_K_M.gguf" ;;
    minicpm5-q8|minicpm5-q8_0|mcpm5-q8)
      echo "${MODELS_DIR}/MiniCPM5-15B-A2.5B-Q8_0.gguf" ;;
    nanbeige-q4|nanbeige-q4_k_m|nanbeige-q4km|nb43-q4_k_m|nb43-q4km)
      echo "${MODELS_DIR}/Nanbeige4.3-3B-Q4_K_M.gguf" ;;
    nanbeige-q6|nanbeige-q6_k|nanbeige-q6k|nb43-q6_k|nb43-q6k)
      echo "${MODELS_DIR}/Nanbeige4.3-3B-Q6_K.gguf" ;;
    nanbeige-q8|nanbeige-q8_0|nb43-q8|nb43-q8_0)
      echo "${MODELS_DIR}/Nanbeige4.3-3B-Q8_0.gguf" ;;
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

# MiniCPM5 explicitly requires --min-p 0 to avoid repetition loops in llama.cpp
if [[ -z "${MIN_P}" && "${MODEL_PATH,,}" == *"minicpm5"* ]]; then
  MIN_P="0"
fi

BACKEND_ARGS=(-ngl "${NGL}")
if [[ -n "${THREADS}" ]]; then
  BACKEND_ARGS+=(-t "${THREADS}")
fi
if [[ "${CPU_MOE}" == "1" ]]; then
  BACKEND_ARGS+=(--cpu-moe)
elif [[ -n "${N_CPU_MOE}" ]]; then
  BACKEND_ARGS+=(--n-cpu-moe "${N_CPU_MOE}")
fi

SAMPLING_ARGS=(
  --temp "${TEMP}"
  --top-k "${TOP_K}"
  --repeat-penalty "${REPEAT_PENALTY}"
)
if [[ -n "${TOP_P}" ]]; then
  SAMPLING_ARGS+=(--top-p "${TOP_P}")
fi
if [[ -n "${MIN_P}" ]]; then
  SAMPLING_ARGS+=(--min-p "${MIN_P}")
fi
if [[ -n "${PRESENCE_PENALTY}" ]]; then
  SAMPLING_ARGS+=(--presence-penalty "${PRESENCE_PENALTY}")
fi

SPEC_ARGS=()
SPEC_LABEL="off"
if [[ -n "${DSPARK}" && "${DSPARK,,}" != "off" && "${DSPARK,,}" != "0" && "${DSPARK,,}" != "false" ]]; then
  if [[ "${DSPARK,,}" == "on" || "${DSPARK,,}" == "1" || "${DSPARK,,}" == "true" ]]; then
    DSPARK_PATH="${MODELS_DIR}/MiniCPM5-15B-A2.5B-DSpark.gguf"
  else
    DSPARK_PATH="${DSPARK}"
  fi
  if [[ ! -f "${DSPARK_PATH}" ]]; then
    echo "ERROR: DSpark draft model not found: ${DSPARK_PATH}" >&2
    exit 1
  fi
  SPEC_ARGS=(
    -md "${DSPARK_PATH}"
    --spec-type draft-dspark
    --spec-draft-n-max "${SPEC_DRAFT_N_MAX}"
    --spec-draft-p-min 0
    --n-gpu-layers-draft "${SPEC_DRAFT_NGL}"
  )
  SPEC_LABEL="draft-dspark ($(basename "${DSPARK_PATH}"), n_max=${SPEC_DRAFT_N_MAX}, ngld=${SPEC_DRAFT_NGL})"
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

echo "==> Starting llama-server"
echo "    Binary     : ${SERVER_BIN}"
echo "    Model      : ${MODEL_PATH} (alias=${ALIAS})"
echo "    Endpoint   : http://${HOST}:${PORT}/v1"
echo "    Backend/KV : ${BACKEND_ARGS[*]} -fa 1 -ctk q8_0 -ctv q8_0 --ctx-size ${TOTAL_CTX} (parallel=${PARALLEL}, ${CTX_SIZE}/slot)"
echo "    Prefix KV  : --cache-prompt --cache-ram ${CACHE_RAM} --slot-prompt-similarity 0.1"
echo "    Sampling   : ${SAMPLING_ARGS[*]} n_predict=${N_PREDICT}"
echo "    Speculative: ${SPEC_LABEL}"
echo "    Thinking   : ${THINK_LABEL}"

exec "${SERVER_BIN}" \
  -m "${MODEL_PATH}" \
  --alias "${ALIAS}" \
  --host "${HOST}" \
  --port "${PORT}" \
  "${BACKEND_ARGS[@]}" \
  -fa 1 \
  -ctk q8_0 \
  -ctv q8_0 \
  --ctx-size "${TOTAL_CTX}" \
  --parallel "${PARALLEL}" \
  --n-predict "${N_PREDICT}" \
  "${SAMPLING_ARGS[@]}" \
  --jinja \
  --cache-prompt \
  --cache-ram "${CACHE_RAM}" \
  --slot-prompt-similarity 0.1 \
  --metrics \
  --slots \
  "${SPEC_ARGS[@]}" \
  "${THINK_ARGS[@]}" \
  "${EXTRA_ARGS[@]}"
