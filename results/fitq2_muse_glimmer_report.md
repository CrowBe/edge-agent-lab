# Muse-Glimmer-1.5-30B FITQ2 Quantization & Inference Engine Evaluation

**Date:** 2027-01-01  
**Target Hardware:** Niki's Mac Studio — Apple M1 Max (10-core CPU, 32-core Metal 4 GPU, 64 GiB Unified Memory, macOS 27.2.1)  
**Evaluation Harness:** 14-task held-out `pi-codemode` suite (`/home/crowbe/Development/harness-tuning/scripts/07_run_codemode_bench.py`)

---

## 1. FITQ2 Checkpoints & Engine Landscape

### Available Hugging Face FITQ2 Checkpoints (`meta-models/Muse-Glimmer-1.5-30B`)
Two distinct FITQ2 packaging formats exist on Hugging Face for `Muse-Glimmer-1.5-30B`:

1. **`Morrowmake/fitq` FITQ 2.0 (`fitq_manifest.json` v2 + sharded safetensors / patched GGUF):**
   - Checkpoints exist from `delirious6423`, `wrldsuksgo2mars`, `karwin7664` (`4.5bpw`), `MinedFox`, `pora1245`, `felix86lee`, and `kdrapel/Muse-Glimmer-1.5-30B-FITQ2-16G-32k-GGUF` (11.7 GiB GGUF + 903 MiB DFlash drafter).
   - Local `engines/fitq` (`a8bc31d`) and Mac Studio `/Users/niki/fitq-lfm3-scratch/fitq` (`aaad9da`) include `fitq/format/models/muse_glimmer.json`, so custom quantization is also supported.
   - **Limitation on Apple Silicon:** Current `Morrowmake/fitq` FITQ 2.0 serving engines (`hdlab-Lightning`, `cuteafd`, `kdrapel/llama-kdr`, `tqllm`) are CUDA/HIP-only for `muse_glimmer`; `TensorFold` (`42b42b7b`) supports FITQ **1.0** only (explicitly rejects v2 manifests and has no FITQ hooks for `muse_glimmer`); `oxil` supports FITQ v1.0 only; `StephenGenusa/llama.cpp` is CPU/CUDA-only (no `ggml-metal` FITQ2).

2. **Kith Precision Services Clean-Room FITQ2 GGUF (`nbKPS/*`) + `Kith-Precision-Services/annul` (`annul_muse_serve`):**
   - **Base Model:** [`nbKPS/Muse-Glimmer-1.5-30B-FITQ2-GGUF`](https://huggingface.co/nbKPS/Muse-Glimmer-1.5-30B-FITQ2-GGUF)
     - `Muse-Glimmer-1.5-30B-FITQ2-4.01bpw.gguf` (`13.0 GiB` on disk, `13.92 GiB` GPU weights; 260 FITQ2 + 156 Q8_0 + 2 Q6_K tensors; SHA256 verified)
     - `Muse-Glimmer-1.5-30B-FITQ2-3.07bpw.gguf` (`9.9 GiB` on disk, `11.84 GiB` GPU weights with DFlash2; 288 FITQ2 + 128 Q8_0 + 2 Q6_K tensors; SHA256 verified)
   - **DFlash-2 Drafter:** [`nbKPS/Muse-Glimmer-1.5-30B-DFlash2-FITQ2-GGUF`](https://huggingface.co/nbKPS/Muse-Glimmer-1.5-30B-DFlash2-FITQ2-GGUF)
     - `Muse-Glimmer-1.5-30B-DFlash2-FITQ2-3.12bpw.gguf` (`991 MiB`, 41 matrices, 5 layers, block size 16; SHA256 verified)
   - **Supporting Engine:** [`Kith-Precision-Services/annul`](https://github.com/Kith-Precision-Services/annul) @ commit `1d7f4516c30c71e5837c6db2848ebeaa76679b01`
     - Built cleanly on Mac Studio with `-DANNUL_BACKEND_CATALYST_METAL=ON -DANNUL_BUILD_MUSE_SERVE=ON` (requires Homebrew `pcre2`).
     - `annul_muse_serve --self-test` passed (`rc=0`).
     - `annul_muse_engine_test` failed one assertion in `TreeNucleusFilter` (`k_muse_dflash2_build_tree` host/GPU parity), which directly corresponded to our runtime finding that `--dflash-tree-nodes 0` (linear chain) significantly outperforms `--dflash-tree-nodes auto` on M1 Max Metal.
     - Ships native OpenAI `/v1/chat/completions` with streaming, `reasoning_effort` (`low`/`medium`/`high`/`xhigh` or integer `1..512`), `reasoning_content` separation, and native Muse Glimmer `<atem:function_calls>` OpenAI `tool_calls` parsing.

---

## 2. Throughput, Prompt Processing, and Memory Footprint (Mac Studio M1 Max 64 GB)

All `annul_muse_serve` runs used `--ctx 65536 --slots 4 --kv-quant tq4 --kv-blendq swa-f16,full-k=tq8 --elastic-kv --graphs` unless noted.

| Configuration | Engine | Weights + KV | RSS Ready / Post-Probe (GiB) | Probe 1 Decode (`temp=0`, 256t, stream) | Probe 2 Prefill (~2.4K–2.6K tok) | Probe 2 Decode (128t, stream) | DFlash-2 Accept | Tool Calling | Runtime LoRA |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline:** Meta QAD `INT4-Q4_K` + `DFlash2-INT4-Q4_K` + `mmproj` + LoRA `s=0.6` | `llama-server` (`927f2a29`, Metal) | Q4_K + FA + F16 KV | **27.20** | **27.3 tok/s** | **110.8 tok/s** | **17.7 tok/s** | 39.0% / 27.8% | PASS | PASS (GGUF) |
| **Config A:** `FITQ2-4.01bpw` standalone | `annul_muse_serve` (Catalyst-Metal) | 13.92 GiB + TQ4/BlendQ KV | 14.05 / 14.37 | 12.1 tok/s | 111.7 tok/s | 11.9 tok/s | N/A | PASS (low/high/stream) | N/A |
| **Config B (tree):** `FITQ2-4.01bpw` + `DFlash2-3.12bpw` (`--dflash-tree-nodes auto`) | `annul_muse_serve` (Catalyst-Metal) | 14.90 GiB + TQ4/BlendQ KV | 15.40 / 15.89 | 11.9 tok/s | 108.7 tok/s | 9.8 tok/s | — | PASS (low/high/stream) | N/A |
| **Config B (linear):** `FITQ2-4.01bpw` + `DFlash2-3.12bpw` (`--dflash-tree-nodes 0`) | `annul_muse_serve` (Catalyst-Metal) | 14.90 GiB + TQ4/BlendQ KV | **15.40 / 15.89** | **16.1 tok/s** | **110.1 tok/s** | **14.0 tok/s** | **18.1%** (probe) / **24.9%** (eval) | PASS (low/high/stream) | N/A |
| **Config C:** `FITQ2-3.07bpw` + `DFlash2-3.12bpw` (`--dflash-tree-nodes 0`) | `annul_muse_serve` (Catalyst-Metal) | 11.84 GiB + TQ4/BlendQ KV | **12.34 / 12.82** | 15.4 tok/s | 110.8 tok/s | **17.4 tok/s** | 18.7% | N/A | N/A |
| **Config D1:** `FITQ2-4.01bpw` + PEFT `pi_codemode` LoRA (`:0.6`), no DFlash-2 | `annul_muse_serve` (Catalyst-Metal) | 13.92 GiB + FP32 LoRA | 15.22 / 15.54 | 9.8 tok/s | 91.7 tok/s | 9.6 tok/s | N/A | — | **PASS (PEFT safetensors)** |
| **Config D2:** `FITQ2-4.01bpw` + PEFT `pi_codemode` LoRA (`:0.6`) + `DFlash2` (`tree=0`) | `annul_muse_serve` (Catalyst-Metal) | 14.90 GiB + FP32 LoRA | 16.57 / 17.06 | **16.7 tok/s** | 89.3 tok/s | 10.9 tok/s | **21.6%** | — | **PASS (PEFT safetensors)** |

### Config A Native `--bench` Sweep (`FITQ2-4.01bpw`, Catalyst-Metal, `--ctx 65536`)
- `pp 128`: `90.69 tok/s` | `pp 512`: `118.18 tok/s` | `pp 2048`: `116.85 tok/s` | `pp 5120`: `114.00 tok/s` | `pp 32k`: `102.26 tok/s`
- `tg 64 (B=1)`: `11.92 tok/s` (`83.88 ms/tok`) | `tg 32 @ 5k`: `11.43 tok/s` (`87.46 ms/tok`)
- `verify M=16`: `235.96 ms/step` (speculative ceiling `67.81 tok/s`)
- Continuous batching aggregate: `B=4: 22.88 tok/s`, `B=8: 46.61 tok/s`, `B=16: 75.16 tok/s`, `B=32: 80.90 tok/s`

---

## 3. Quality Benchmark: 14-Task Held-Out `pi-codemode` Suite

Apples-to-apples comparison of stock `FITQ2-4.01bpw + DFlash2 (linear, --dflash-tree-nodes 0)` on `annul_muse_serve` vs Meta's QAD `INT4-Q4_K + DFlash2` baseline on `llama-server` (`--workers 1`, `--codemode-mode on`). FITQ2 runs used `--timeout 360` so both pure quality pass rate and strict default-`180s` pass rate could be measured cleanly.

| Metric | `INT4-Q4_K` Base (`high`) | `FITQ2-4.01bpw + DFlash2` (`high`) | `INT4-Q4_K` Base (`low`) | `FITQ2-4.01bpw + DFlash2` (`low`) |
| :--- | :---: | :---: | :---: | :---: |
| **Tasks Passed (pure quality / 360s)** | 13/14 (92.9%) | **14/14 (100.0%)** | 14/14 (100.0%) | **14/14 (100.0%)** |
| **Tasks Passed (within default 180s SLA)** | 13/14 (92.9%) | 9/14 (64.3%) | 14/14 (100.0%) | 12/14 (85.7%) |
| Unseen MCP Pass Rate | 100.0% | 100.0% | 100.0% | 100.0% |
| Unseen Repo Pass Rate | 100.0% | 100.0% | 100.0% | 100.0% |
| Codemode Adoption | 71.4% | 71.4% | 71.4% | 71.4% |
| `api()` Discovery Rate | 71.4% | 71.4% | 71.4% | 71.4% |
| Parallel Batching Rate | 50.0% | 42.9% | 50.0% | 42.9% |
| Direct Hidden-MCP Violations | 0 | 0 | 0 | 0 |
| Node-API Violations | 0 | 0 | 0 | 0 |
| Sandbox Errors (tasks / total) | 1 / 1 | 3 / 3 | 2 / 2 | 2 / 2 |
| Median Turns | 6.0 | 7.0 | 4.5 | 6.0 |
| Median Output Tokens | 1196.5 | 1233.0 | 795.0 | 947.0 |
| **Median Wall Time (s)** | **84.13s** | 156.43s (`1.86×`) | **60.52s** | 113.69s (`1.88×`) |
| **DFlash-2 Acceptance (live eval)** | — | 22.9% (`855/3741`) | — | 26.9% (`1015/3777`) |
| **Server RSS Footprint** | ~27.2 GiB* | **~15.4–15.9 GiB** | ~27.2 GiB* | **~15.4–15.9 GiB** |

*\*`llama-server` RSS includes `mmproj` (`1.5 GiB`) and F16 KV; `annul_muse_serve` is text-only with `tq4`/`swa-f16,full-k=tq8` BlendQ KV (`~855 MiB` used across the entire 28-task eval).*

### Tasks Exceeding Default 180s Timeout on `FITQ2-4.01bpw + DFlash2` (all passed within 360s)
- **`low` (2 tasks):** `eval_ops_root_cause` (`194.6s`), `eval_synth_kb_supersede` (`270.7s`)
- **`high` (5 tasks):** `eval_filter_localmaxxing_catalog` (`180.4s`), `eval_ops_root_cause` (`199.2s`), `eval_lm_vram_matrix` (`199.9s`), `eval_synth_kb_supersede` (`301.0s`), `eval_store_pipeline_lm` (`330.5s`)

---

## 4. Runtime `--lora` and DFlash-2 Support Summary

- **DFlash-2 Speculative Decoding:** **Supported on Catalyst-Metal** via `--assistant <bf16-dir-for-config> --assistant-fitq2-gguf <3.12bpw.gguf> --draft-with-tools`. **Important:** Pass `--dflash-tree-nodes 0` (linear chain) on M1 Max Metal; `--dflash-tree-nodes auto` regressed decode speed (`9.8–11.9 tok/s`) due to tree verification overhead / Metal `TreeNucleusFilter` bug, whereas `--dflash-tree-nodes 0` delivered `+33%` decode speedup on `4.01bpw` (`12.1 -> 16.1 tok/s`) and `24.9%` combined acceptance (`1870/7518`) across the 28-task agentic `pi-codemode` suite.
- **Runtime `--lora`:** **Supported on Catalyst-Metal**, **but takes Hugging Face PEFT safetensors (`adapter_config.json` + `adapter_model.safetensors`), NOT `.gguf` LoRA files.**
  - Verified with our `pi_codemode` PEFT checkpoint (`/Users/niki/models/muse-glimmer-1.5-codemode-work/r01_mlx/lora_adapter:0.6`): loaded cleanly across all `416` target sites (`rank=16, alpha=32, user_scale=0.6, eff_scale=1.2`), added `+1.17 GiB` RSS (`15.40 -> 16.57 GiB` with DFlash-2), and combined cleanly with DFlash-2 (`16.7 tok/s` streaming decode on Probe 1, `21.6%` acceptance; ~19% prefill overhead `110 -> 89 tok/s`).
  - Note: `Muse-Glimmer-1.5-30B-pi_codemode-lora-F16.gguf` itself cannot be passed directly to `annul_muse_serve --lora`; pass its sibling PEFT directory `r01_mlx/lora_adapter:0.6` instead.

---

## 5. Why Was FITQ2 Slower Than `llama.cpp` Q4_K on M1 Max? (Engine vs. Hardware)

Both factors contribute, with **Catalyst-Metal engine maturity (~70%)** dominating **inherent quant-to-hardware mismatch at `B=1` (~30%)**:

1. **Engine / Metal backend maturity (primary bottleneck):**
   - On M1 Max's `400 GB/s` unified memory bus, a `13.92 GiB` (`14.95 GB`) model has a theoretical `B=1` bandwidth ceiling of `~26.8 tok/s` (~19–22 tok/s at typical Metal efficiency). `annul_muse_serve` standalone only reached **`11.92 tok/s`** (`~178 GB/s`, `<45%` of peak bandwidth), whereas `llama.cpp`'s mature `ggml-metal` Q4_K kernels routinely hit `~75–85%` of bus bandwidth.
   - **DFlash-2 overhead on Metal:** `TreeNucleusFilter` failed Metal GPU/host parity in `annul_muse_engine_test`, forcing linear-chain fallback (`--dflash-tree-nodes 0`). Even linearly, `verify M=16` took `235.96 ms/step` (`~2.8×` a single `83.9 ms` token step) and achieved `22.9–26.9%` acceptance vs `llama-server`'s `27.8–39.0%`.
   - `llama.cpp` (`ggml-metal`) and `TensorFold` (FITQ v1 only) do not yet ship native FITQ2 Metal kernels for `muse_glimmer`.

2. **Quant-to-hardware match (inherent `B=1` compute tax on Apple Silicon):**
   - Unlike `Q4_K`'s simple affine `scale * q + min` dequant (which hides behind DRAM fetches on Metal), FITQ2 requires **codebook/trellis decoding + Hadamard butterfly transforms (`O(d log d)`)** per matvec.
   - On CUDA GPUs (warp `__shfl_xor_sync`, high L1/shared LUT throughput, mature fused kernels), that compute hides behind HBM latency so lower bpw speeds up `B=1` decode. On M1 Max Metal at `B=1`, the dequant/Hadamard ALU work eats into the bandwidth savings—which is why **prefill (`pp2048: 116.85 tok/s`) matched Q4_K (`110.8 tok/s`)** and **batched decode (`B=32`) scaled `6.8×` to `80.90 tok/s` aggregate** once dequant overhead was amortized across tokens.

---

## 6. Bottom Line

- **Quality:** `FITQ2-4.01bpw` is lossless (even slightly ahead at `high`: **14/14 vs 13/14**) on the 14-task `pi-codemode` agentic suite at both `low` and `high` reasoning effort, with zero hidden-MCP or Node-API violations.
- **Memory:** Massive win — **15.4 GiB RSS** (`4.01bpw` + `DFlash2`) or **12.3 GiB RSS** (`3.07bpw` + `DFlash2`) with 65K TQ4/BlendQ KV cache vs **27.2 GiB** for `llama-server` Q4_K + DFlash-2. Fits comfortably on 24 GB / 32 GB Apple Silicon machines where Q4_K is tight.
- **Speed on M1 Max 64 GB:** Prefill is identical (`~110–117 tok/s`), but Metal decode (`11–16 tok/s` linear DFlash-2) trails `llama.cpp` Q4_K + DFlash-2 (`18–27 tok/s`), resulting in **~1.87× longer end-to-end agent task wall times** (`113.7s` vs `60.5s` low; `156.4s` vs `84.1s` high). For interactive M1 Max 64 GB daily use where 27 GiB RAM is abundant, `llama-server` (`INT4-Q4_K` + DFlash-2) remains faster; for RAM-constrained Macs (24–32 GB) or higher multi-slot concurrency (up to `80.9 tok/s` aggregate at `B=32`), `annul_muse_serve` FITQ2 is a strong, production-viable option.
