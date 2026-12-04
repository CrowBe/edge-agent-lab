#!/usr/bin/env bash
set -euo pipefail

# MiniCPM5-15B-A2.5B llama-bench sweep across quants (Q4_0, Q4_K_M, optional Q8_0)
# and backends: Vulkan iGPU (-ngl 99), Hybrid MoE (-ngl 99 -ncmoe 28), and CPU AVX2 (-ngl 0).
# Usage: ./scripts/04_bench_minicpm5.sh [models_dir] [results_dir]

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${1:-${ROOT_DIR}/models}"
RESULTS_DIR="${2:-${ROOT_DIR}/results}"
BENCH_BIN="${ROOT_DIR}/engines/llama.cpp/build-vk/bin/llama-bench"

mkdir -p "${RESULTS_DIR}"

if [[ ! -x "${BENCH_BIN}" ]]; then
  echo "ERROR: ${BENCH_BIN} not found. Run scripts/02_build_engine.sh first." >&2
  exit 1
fi

echo "==> Available Vulkan/Compute devices:"
"${BENCH_BIN}" --list-devices

OUT_JSONL="${RESULTS_DIR}/minicpm5_llama_bench.jsonl"
: > "${OUT_JSONL}"

run_bench() {
  local label="$1"
  shift
  echo
  echo "=== ${label} ==="
  "${BENCH_BIN}" "$@" -o jsonl | tee -a "${OUT_JSONL}"
}

for quant in Q4_0 Q4_K_M Q8_0; do
  model="${MODELS_DIR}/MiniCPM5-15B-A2.5B-${quant}.gguf"
  [[ -f "${model}" ]] || { echo "[skip] missing ${model}"; continue; }

  # 1. Full Vulkan iGPU (FA=1, Q8_0 KV, pp512/tg128 @ d=0)
  run_bench "Vulkan iGPU (${quant}, -ngl 99, FA=1, KV=q8_0, pp512/tg128)" \
    -m "${model}" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 128 -r 2

  # 2. Full Vulkan iGPU pp4096 and tg128 @ depth 4096 (single rep to limit thermal soak)
  run_bench "Vulkan iGPU (${quant}, -ngl 99, FA=1, KV=q8_0, pp4096)" \
    -m "${model}" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 4096 -n 0 -r 1
  run_bench "Vulkan iGPU (${quant}, -ngl 99, FA=1, KV=q8_0, tg128 @ depth 4096)" \
    -m "${model}" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 0 -n 128 -d 4096 -r 1

  # 3. Hybrid MoE: attention/dense on Vulkan iGPU, MoE experts on CPU AVX2
  for threads in 4 6; do
    run_bench "Hybrid MoE (${quant}, -ngl 99 -ncmoe 28, t=${threads}, pp512/tg128)" \
      -m "${model}" -ngl 99 -ncmoe 28 -t "${threads}" -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 128 -r 1
  done

  # 4. Pure CPU AVX2 (best thread counts on 2P+8E i7-1355U)
  for threads in 4 6 8; do
    run_bench "CPU AVX2 (${quant}, -ngl 0, t=${threads}, pp512/tg128)" \
      -m "${model}" -ngl 0 -t "${threads}" -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 128 -r 1
  done
done

if [[ -x "${ROOT_DIR}/.venv/bin/python" && -f "${ROOT_DIR}/scripts/04b_summarize_minicpm5.py" ]]; then
  "${ROOT_DIR}/.venv/bin/python" "${ROOT_DIR}/scripts/04b_summarize_minicpm5.py" \
    "${OUT_JSONL}" "${RESULTS_DIR}/minicpm5_bench.md"
fi

echo
echo "==> Raw JSONL saved to ${OUT_JSONL}"
