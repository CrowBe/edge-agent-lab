#!/usr/bin/env bash
set -euo pipefail

# Task 2.2: Cortheon proxy on :18652 -> llama-server :8080
# Verified against upstream ashhart/Cortheon v2.6.0 (`cortheon proxy --help`):
#   - Auto-rescue (B=3 death-spiral backtracking on tool loops): ON by default
#   - OS sandbox: `linux-bwrap` automatically enabled when `bwrap` is on PATH
#   - Trajectory/DPO logging: `--record-flywheel --flywheel-path <jsonl>`
#
# Usage:
#   ./runtime/start_cortheon.sh [options]
#
# Options / Env vars:
#   --upstream <url>         Upstream OpenAI base URL (default: UPSTREAM=http://127.0.0.1:8080/v1)
#   --host <addr>            Bind address (default: HOST=127.0.0.1)
#   --port <port>            Listen port (default: PORT=18652)
#   --streams <N>            Parallel verification streams (default: STREAMS=4)
#   --flywheel-path <path>   DPO/rescue JSONL log path (default: FLYWHEEL_PATH=<repo>/results/cortheon_flywheel.jsonl)
#   --no-auto-rescue         Disable B=3 death-spiral auto-rescue on tool loops
#   --help, -h               Show this help

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CORTHEON_BIN="${CORTHEON_BIN:-${ROOT_DIR}/.venv/bin/cortheon}"

UPSTREAM="${UPSTREAM:-http://127.0.0.1:8080/v1}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18652}"
STREAMS="${STREAMS:-4}"
FLYWHEEL_PATH="${FLYWHEEL_PATH:-${ROOT_DIR}/results/cortheon_flywheel.jsonl}"
EXTRA_ARGS=()

usage() {
  sed -n '3,21p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --upstream)
      UPSTREAM="$2"; shift 2 ;;
    --host)
      HOST="$2"; shift 2 ;;
    --port)
      PORT="$2"; shift 2 ;;
    --streams)
      STREAMS="$2"; shift 2 ;;
    --flywheel-path)
      FLYWHEEL_PATH="$2"; shift 2 ;;
    -h|--help)
      usage; exit 0 ;;
    --)
      shift; EXTRA_ARGS+=("$@"); break ;;
    *)
      EXTRA_ARGS+=("$1"); shift ;;
  esac
done

if [[ ! -x "${CORTHEON_BIN}" ]]; then
  echo "ERROR: cortheon CLI not found at ${CORTHEON_BIN}." >&2
  echo "Install with: uv pip install --python .venv/bin/python -e engines/Cortheon" >&2
  exit 1
fi

if ! command -v bwrap >/dev/null 2>&1; then
  echo "ERROR: bubblewrap (bwrap) not found on PATH; required for linux-bwrap sandbox containment." >&2
  exit 1
fi

# Ensure OS-level bwrap sandboxing is never bypassed via environment.
unset CORTHEON_UNSAFE_NO_SANDBOX

# Wait briefly for upstream /v1/models to return HTTP 200 (avoids 503 race during llama-server boot)
WAIT_UPSTREAM_S="${WAIT_UPSTREAM_S:-30}"
if (( WAIT_UPSTREAM_S > 0 )); then
  UPSTREAM_MODELS="${UPSTREAM%/}/models"
  ready=0
  for _ in $(seq 1 $(( WAIT_UPSTREAM_S * 2 ))); do
    if curl -sf "${UPSTREAM_MODELS}" >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 0.5
  done
  if (( ready == 0 )); then
    echo "ERROR: Upstream ${UPSTREAM_MODELS} did not become ready within ${WAIT_UPSTREAM_S}s." >&2
    exit 1
  fi
fi

mkdir -p "$(dirname "${FLYWHEEL_PATH}")"

echo "==> Starting Cortheon proxy"
echo "    Binary        : ${CORTHEON_BIN}"
echo "    Listen        : http://${HOST}:${PORT}/v1 (cockpit: http://${HOST}:${PORT}/ui)"
echo "    Upstream      : ${UPSTREAM}"
echo "    OS Sandbox    : linux-bwrap ($(bwrap --version))"
echo "    Streams       : ${STREAMS}"
echo "    Flywheel Log  : ${FLYWHEEL_PATH} (--record-flywheel)"

exec "${CORTHEON_BIN}" proxy \
  --upstream "${UPSTREAM}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --streams "${STREAMS}" \
  --record-flywheel \
  --flywheel-path "${FLYWHEEL_PATH}" \
  "${EXTRA_ARGS[@]}"
