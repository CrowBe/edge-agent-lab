#!/usr/bin/env bash
set -euo pipefail

# Task 1.3: Baseline llama-bench sweep across CPU threads, Vulkan iGPU, quants, and 24L vs 28L
# Usage: ./scripts/03_bench_baseline.sh [models_dir] [results_dir]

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

OUT_JSONL="${RESULTS_DIR}/phase1_llama_bench.jsonl"
: > "${OUT_JSONL}"

run_bench() {
  local label="$1"
  shift
  echo
  echo "=== ${label} ==="
  "${BENCH_BIN}" "$@" -o jsonl | tee -a "${OUT_JSONL}"
}

# 0. Verify Iris Xe boost clock under Vulkan load
echo
echo "=== GPU Clock Check Under Load ==="
(
  max_mhz=0
  for _ in $(seq 1 40); do
    cur="$(cat /sys/class/drm/card1/gt_act_freq_mhz 2>/dev/null || echo 0)"
    (( cur > max_mhz )) && max_mhz="${cur}"
    sleep 0.1
  done
  echo "Peak observed Iris Xe gt_act_freq_mhz under load: ${max_mhz} MHz" | tee "${RESULTS_DIR}/gpu_clock_check.txt"
) &
MON_PID=$!
"${BENCH_BIN}" -m "${MODELS_DIR}/LFM3-1.7B-Q8_0.gguf" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 2048 -n 32 -r 1 >/dev/null
wait "${MON_PID}" || true

# 1. Quantization & Backend sweep on 24L LFM3-1.7B
for quant in QAD-Q4_0 Q4_K_M Q6_K Q8_0; do
  model="${MODELS_DIR}/LFM3-1.7B-${quant}.gguf"
  [[ -f "${model}" ]] || { echo "[skip] missing ${model}"; continue; }

  # Vulkan iGPU (FA=1, Q8_0 KV, pp512/pp4096/tg128)
  run_bench "Vulkan iGPU (24L ${quant}, FA=1, KV=q8_0, pp512/pp4096/tg128)" \
    -m "${model}" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512,4096 -n 128 -r 2

  # Vulkan iGPU at 4k depth (and 16k depth for Q4_K_M / Q8_0)
  if [[ "${quant}" == "Q8_0" || "${quant}" == "Q4_K_M" ]]; then
    run_bench "Vulkan iGPU (24L ${quant}, FA=1, KV=q8_0, depth=4096/16384)" \
      -m "${model}" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 0 -n 128 -d 4096,16384 -r 1
  else
    run_bench "Vulkan iGPU (24L ${quant}, FA=1, KV=q8_0, depth=4096)" \
      -m "${model}" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 0 -n 128 -d 4096 -r 1
  fi

  # CPU-only thread sweep on Q8_0 and Q4_K_M
  if [[ "${quant}" == "Q8_0" || "${quant}" == "Q4_K_M" ]]; then
    for threads in 4 6 8 10; do
      run_bench "CPU AVX2 (24L ${quant}, t=${threads}, pp512/tg128)" \
        -m "${model}" -ngl 0 -t "${threads}" -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 128 -r 2
    done
    run_bench "CPU AVX2 (24L ${quant}, t=6, pp4096)" \
      -m "${model}" -ngl 0 -t 6 -fa 1 -ctk q8_0 -ctv q8_0 -p 4096 -n 0 -r 1
  fi
done

# 2. 16k prefill check on Vulkan Q4_K_M and Q8_0
for quant in Q4_K_M Q8_0; do
  model="${MODELS_DIR}/LFM3-1.7B-${quant}.gguf"
  [[ -f "${model}" ]] || continue
  run_bench "Vulkan iGPU (24L ${quant}, FA=1, KV=q8_0, pp16384)" \
    -m "${model}" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 16384 -n 0 -r 1
done

# 3. 28-layer DUS LFM3-1.7B comparison
for quant in Q4_K_M Q8_0; do
  model="${MODELS_DIR}/LFM3-1.7B-DUS28L-${quant}.gguf"
  [[ -f "${model}" ]] || continue
  run_bench "Vulkan iGPU (28L DUS ${quant}, FA=1, KV=q8_0, pp512/pp4096/tg128)" \
    -m "${model}" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512,4096 -n 128 -r 2
  run_bench "Vulkan iGPU (28L DUS ${quant}, FA=1, KV=q8_0, depth=4096/16384)" \
    -m "${model}" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 0 -n 128 -d 4096,16384 -r 1
  run_bench "Vulkan iGPU (28L DUS ${quant}, FA=1, KV=q8_0, pp16384)" \
    -m "${model}" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 16384 -n 0 -r 1
  run_bench "CPU AVX2 (28L DUS ${quant}, t=6, pp512/tg128)" \
    -m "${model}" -ngl 0 -t 6 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 128 -r 2
done

if [[ -x "${ROOT_DIR}/.venv/bin/python" && -f "${ROOT_DIR}/scripts/03c_summarize_bench.py" ]]; then
  "${ROOT_DIR}/.venv/bin/python" "${ROOT_DIR}/scripts/03c_summarize_bench.py" \
    "${OUT_JSONL}" "${RESULTS_DIR}/phase1_baseline.md"
fi

echo
echo "==> Raw JSONL saved to ${OUT_JSONL}"
