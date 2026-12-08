#!/usr/bin/env bash
# Merge optional LoRA adapter -> BF16 HF checkpoint -> upstream llama.cpp GGUF
# -> multi-quant export (Q8_0, Q6_K, Q4_K_M, Q4_0; optional imatrix).
#
# Usage:
#   qualia/export_gguf.sh \
#     --checkpoint /path/to/hf_or_lora_dir \
#     --out-dir models/lfm3_pi_sft_concise \
#     --name LFM3-1.7B-pi-sft-concise \
#     [--base-model LiquidAI/LFM3-1.7B] \
#     [--quants "Q8_0 Q6_K Q4_K_M Q4_0"] \
#     [--imatrix /path/to/imatrix.dat] \
#     [--llama-dir engines/llama.cpp] \
#     [--dry-run]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CHECKPOINT=""
BASE_MODEL=""
OUT_DIR=""
NAME="LFM3-1.7B-tuned"
QUANTS="Q8_0 Q6_K Q4_K_M Q4_0"
IMATRIX=""
LLAMA_DIR="${REPO_ROOT}/engines/llama.cpp"
LLAMA_QUANTIZE=""
PYTHON_BIN="${PYTHON_BIN:-python3}"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --checkpoint) CHECKPOINT="$2"; shift 2 ;;
    --base-model) BASE_MODEL="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --quants) QUANTS="$2"; shift 2 ;;
    --imatrix) IMATRIX="$2"; shift 2 ;;
    --llama-dir) LLAMA_DIR="$2"; shift 2 ;;
    --llama-quantize) LLAMA_QUANTIZE="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "${CHECKPOINT}" || -z "${OUT_DIR}" ]]; then
  echo "ERROR: --checkpoint and --out-dir are required." >&2
  exit 2
fi

if [[ -z "${LLAMA_QUANTIZE}" ]]; then
  for candidate in \
    "${LLAMA_DIR}/build-vk/bin/llama-quantize" \
    "${LLAMA_DIR}/build/bin/llama-quantize" \
    "$(command -v llama-quantize 2>/dev/null || true)"; do
    if [[ -n "${candidate}" && -x "${candidate}" ]]; then
      LLAMA_QUANTIZE="${candidate}"
      break
    fi
  done
fi

CONVERTER="${LLAMA_DIR}/convert_hf_to_gguf.py"
MERGED_DIR="${OUT_DIR}/merged_bf16"
BF16_GGUF="${OUT_DIR}/${NAME}-BF16.gguf"

run_cmd() {
  echo "+ $*"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    "$@"
  fi
}

mkdir -p "${OUT_DIR}"

HF_SOURCE="${CHECKPOINT}"
if [[ -f "${CHECKPOINT}/adapter_config.json" ]]; then
  echo "[1/3] Detected LoRA adapter at ${CHECKPOINT}; merging into ${MERGED_DIR} ..."
  if [[ -z "${BASE_MODEL}" ]]; then
    BASE_MODEL="$("${PYTHON_BIN}" -c "import json, sys; print(json.load(open(sys.argv[1]))['base_model_name_or_path'])" "${CHECKPOINT}/adapter_config.json")"
  fi
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "+ ${PYTHON_BIN} <merge peft adapter ${CHECKPOINT} onto ${BASE_MODEL} -> ${MERGED_DIR}>"
  else
    "${PYTHON_BIN}" - "${BASE_MODEL}" "${CHECKPOINT}" "${MERGED_DIR}" <<'PY'
import sys, shutil
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id, adapter_dir, out_dir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
out_dir.mkdir(parents=True, exist_ok=True)
tok = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)
base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, trust_remote_code=True)
merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
merged.save_pretrained(str(out_dir), safe_serialization=True)
tok.save_pretrained(str(out_dir))
# Preserve LFM3 custom code & chat_template.jinja if base is a local directory
base_path = Path(base_id)
if base_path.is_dir():
    for fname in ("configuration_lfm3.py", "modeling_lfm3.py", "lfm3_conv.py", "chat_template.jinja"):
        src = base_path / fname
        if src.is_file() and not (out_dir / fname).exists():
            shutil.copy2(src, out_dir / fname)
print(f"Merged BF16 checkpoint -> {out_dir}")
PY
  fi
  HF_SOURCE="${MERGED_DIR}"
else
  echo "[1/3] Using full HF checkpoint directly: ${HF_SOURCE}"
fi

if [[ "${DRY_RUN}" -eq 0 && ! -f "${CONVERTER}" ]]; then
  echo "ERROR: llama.cpp converter not found at ${CONVERTER}" >&2
  exit 1
fi

echo "[2/3] Converting HF checkpoint -> BF16 GGUF: ${BF16_GGUF}"
run_cmd "${PYTHON_BIN}" "${CONVERTER}" "${HF_SOURCE}" --outfile "${BF16_GGUF}" --outtype bf16

if [[ "${DRY_RUN}" -eq 0 && -z "${LLAMA_QUANTIZE}" ]]; then
  echo "ERROR: llama-quantize binary not found. Pass --llama-quantize or build engines/llama.cpp." >&2
  exit 1
fi

echo "[3/3] Quantizing BF16 GGUF into [${QUANTS}] ..."
for q in ${QUANTS}; do
  Q_OUT="${OUT_DIR}/${NAME}-${q}.gguf"
  if [[ -n "${IMATRIX}" ]]; then
    run_cmd "${LLAMA_QUANTIZE:-llama-quantize}" --imatrix "${IMATRIX}" "${BF16_GGUF}" "${Q_OUT}" "${q}"
  else
    run_cmd "${LLAMA_QUANTIZE:-llama-quantize}" "${BF16_GGUF}" "${Q_OUT}" "${q}"
  fi
done

echo "Done! Exported GGUFs in ${OUT_DIR}:"
for q in ${QUANTS}; do
  echo "  - ${OUT_DIR}/${NAME}-${q}.gguf"
done
echo "Next: evaluate all exported quants via eval/run_daytona_matrix.py or eval/run_eval.py."
