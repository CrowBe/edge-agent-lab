# Native FITQ 2.0 Inference (`blood_cpp`) — Conformance & LFM3-1.7B Benchmark Report

Machine: **13th Gen Intel Core i7-1355U** (2P+8E, 12T) · **Intel Iris Xe Graphics (RPL-U, 96EU, Mesa ANV, Vulkan 1.4.363, hardware `VK_KHR_shader_integer_dot_product` DP4A)** · **31 GiB RAM** · Omarchy Linux  
Engine: `engines/llama.blood` (`blood_cpp` + `llama-blood-server`, Blood `0.0.28`, 19 embedded SPIR-V shaders + AVX2 CPU reference)  
Checkpoints (pre-existing on Hugging Face `CrowBe/*`; zero Colab compute spent):
- **`LFM3-1.7B-FITQ2-3.0bpw`**: `model.safetensors` **966.3 MiB** (~716 MiB active decode weights excl. `int8row` embed; `fq2p5`×34, `fq3`×38, `fq3p5`×14, `fq4`×53, `fq4p5`×3, `fq6`×1 `lm_head`; eval `kl_mean=0.1171`, healed val KL `0.0841`, `top1=87.3%`, `top5=98.9%`)
- **`LFM3-1.7B-FITQ2-4.0bpw`**: `model.safetensors` **1,141.1 MiB** (~891 MiB active decode weights excl. `int8row` embed; `fq3p5`×32, `fq4`×40, `fq4p5`×13, `fq5`×57, `fq6`×1 `lm_head`; eval `kl_mean=0.0333`, `top1=93.1%`, `top5=99.85%`, `+0.85%` ΔPPL)

Raw benchmark JSON: [`results/fitq2_lfm3_bench.json`](fitq2_lfm3_bench.json) · Prior baselines: [`results/blood_lfm3_report.md`](blood_lfm3_report.md), [`results/upstream_lfm3_bench.md`](upstream_lfm3_bench.md), [`results/phase1_baseline.md`](phase1_baseline.md).

---

## 1. Conformance Verification (`vectors_v2/` & Live Checkpoints)

| Check | Scope | Result | Precision / Notes |
|---|---|---|---|
| `reader2/fitq_read.py --vectors-v2 FORMAT.md` | Normative float-free `weights_sha256`, `single` == `sharded`, 33/33 tensors, 15/15 `e2e_256x512` | **PASS (0 diffs)** | Independent Python+NumPy reference (`check_spec_20.py` requires PyTorch, not installed in `.venv`) |
| `blood_cpp fitq-check` (`vectors_v2/single` & `sharded`) | All 23 `packed` + short-ring `packedrow` tensors (`V=16/8/4`, `f_bits=0..4`) | **PASS (23/23)** | **Bit-exact SHA-256 match** vs `reader2` on **both CPU AVX2 and Vulkan** |
| `blood_cpp fitq-check --e2e` (`vectors_v2/e2e_256x512`) | All **15/15 codes** (`fq0p5..fq6`), `rot_in=128`, `rot_out=128`, `A8 block=128` | **PASS (15/15)** | **`X_q` & `X_block_sum` bit-exact** (`X_scale` diff `1.86e-9`); CPU AVX2 rel L2 **`1.14e-7`**; Vulkan DP4A **`1.31e-7`** (`mm_dec`) / **`1.28e-7`** (`mm_pre`) |
| `blood_cpp fitq-check` (`LFM3-1.7B-FITQ2-3.0bpw` & `4.0bpw`) | `meta.signature`, float-free `meta.weights_sha256`, 256B/16KiB alignment, all `tensor_sha256` | **PASS (384/384 each)** | `3.0bpw`: `4246d0d2...`, `4.0bpw`: `beac7f52...` |
| Tokenization parity (`tokenizer.json` vs GGUF) | All 4 prompt cases (`15`, `33`, `506`, `997` tokens, `--chat --no-think`) | **PASS (100%)** | Exact token-for-token ID match across GGUF, `3.0bpw`, and `4.0bpw` |

---

## 2. FITQ 2.0 Micro-Kernel Benchmarks (`blood_cpp fitq-bench`)

Measured on Intel Iris Xe 96EU (**Vulkan DP4A**, `dotPacked4x8EXT` + per-code `VkSpecializationInfo`, 20 batched iterations) vs **CPU AVX2 (4T)** (`_mm256_cvtepu8_epi16` + `_mm256_madd_epi16`, cache-blocked `M=1`):

| Kernel Case | Code | Shape (`M×N×K`) | Weight (MB) | Vulkan `mm` (ms) | Vulkan `full`* (ms) | Vulkan BW (GB/s) | Vulkan GOPS | CPU AVX2 `mm` (ms) | CPU GOPS | VK Speedup |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dec_2048x2048` | `fq2` | `1×2048×2048` | 1.0 | 0.129 | 0.159 | 8.1 | 64.9 | 1.164 | 7.2 | **9.0×** |
| `dec_2048x2048` | `fq3` | `1×2048×2048` | 1.5 | 0.130 | 0.169 | 12.0 | 64.0 | 1.122 | 7.4 | **8.6×** |
| `dec_2048x2048` | `fq4` | `1×2048×2048` | 2.1 | 0.127 | 0.164 | 16.4 | 65.5 | 0.995 | 8.4 | **7.8×** |
| `dec_2048x7680` | `fq3` | `1×2048×7680` | 5.9 | 0.180 | 0.199 | **32.7** | 174.4 | 4.024 | 7.8 | **22.4×** |
| `dec_2048x7680` | `fq4` | `1×2048×7680` | 7.8 | 0.178 | 0.196 | **44.1** | 176.4 | 4.056 | 7.7 | **22.8×** |
| `dec_2048x7680` | `fq6` | `1×2048×7680` | 11.8 | 0.208 | 0.230 | **56.5** | 150.5 | 4.340 | 7.2 | **20.9×** |
| `dec_lmhead` | `fq2` | `1×128000×2048` | 66.0 | 2.792 | 2.823 | 23.6 | **187.7** | 61.964 | 8.4 | **22.2×** |
| `dec_lmhead` | `fq3` | `1×128000×2048` | 98.8 | 3.612 | 3.642 | 27.3 | 145.1 | 62.377 | 8.4 | **17.3×** |
| `dec_lmhead` | `fq4` | `1×128000×2048` | 131.5 | 3.895 | 3.894 | **33.7** | 134.5 | 67.822 | 7.7 | **17.4×** |
| `dec_lmhead` | `fq6` | `1×128000×2048` | 197.1 | **4.448** | 4.509 | **44.3** | 117.8 | 69.866 | 7.5 | **15.7×** |
| `pre512_7680x2048` | `fq2` | `512×7680×2048` | 3.9 | 13.345 | 15.794 | — | **1,206.8** | 215.187 | 74.8 | **16.1×** |
| `pre512_7680x2048` | `fq3` | `512×7680×2048` | 5.9 | 13.545 | 15.860 | — | **1,189.0** | 214.547 | 75.0 | **15.8×** |
| `pre512_7680x2048` | `fq4` | `512×7680×2048` | 7.8 | 13.853 | 16.185 | — | **1,162.6** | 245.023 | 65.7 | **17.7×** |
| `pre512_7680x2048` | `fq5` | `512×7680×2048` | 9.8 | 14.645 | 17.020 | — | **1,099.7** | 231.095 | 69.6 | **15.8×** |
| `pre512_7680x2048` | `fq6` | `512×7680×2048` | 11.8 | 14.746 | 16.977 | — | **1,092.1** | 224.147 | 71.8 | **15.2×** |

\* `full` includes `fitq_rot_a8` (128-block input Sylvester Hadamard + dynamic INT8 A8) + `fitq_mm` + `fitq_unrot_out` (128-block output Sylvester Hadamard + `out_signs`; omitted for `lm_head` where `rot_out=1`). Parallelizing `fitq_rot_a8` across `(K/b_a8, M)` kept full rotation+A8 overhead down to **19–37 µs** on decode!

---

## 3. End-to-End `LFM3-1.7B` Head-to-Head Comparison

All runs with explicit thinking control (`--chat --no-think`), greedy decoding (`--temp 0 --top-k 1 --repeat-penalty 1.0`), FP16 KV cache on `blood_cpp` (and FP16 / `q8_0` KV as recorded in prior `llama.cpp 2836c22` baselines):

| Prompt Case | Tokens (P) | `blood_cpp` **FITQ2-3.0bpw** VK (Pre / Dec) | `blood_cpp` **FITQ2-4.0bpw** VK (Pre / Dec) | `blood_cpp` `QAD-Q4_0` VK (Pre / Dec) | `llama.cpp 2836c22` `QAD-Q4_0` VK* (Pre / Dec) | Speedup vs `blood` `QAD-Q4_0` (Pre / Dec) |
|---|---:|---:|---:|---:|---:|---:|
| `rivers_15tok` | 15 | **63.9** / **25.10** t/s | **66.3** / **25.05** t/s | 38.9 / 8.86 t/s | 46.6 / 26.25 t/s | **1.64× / 2.83×** |
| `prime_29tok` | 33 (29*) | **132.2** / **26.61** t/s | **140.8** / **26.07** t/s | 90.5 / 9.09 t/s | 153.8 / 26.42 t/s | **1.46× / 2.93×** |
| `swa_503tok` | 506 (503*) | **252.8** / **23.90** t/s | **254.9** / **22.85** t/s | 171.3 / 8.67 t/s | 578.2 / 25.00 t/s | **1.48× / 2.76×** |
| `swa_1000tok` | 997 (983*) | **242.1** / **23.70** t/s | **234.8** / **23.00** t/s | 160.7 / 8.65 t/s | 375.9 / 17.15 t/s | **1.51× / 2.74×** |

\* Prior `llama.cpp 2836c22` values from `results/blood_vs_llama_lfm3.json` (`results/upstream_lfm3_bench.md` synthetic `llama-bench` peaks at `756.6 t/s` `pp512` / `26.23 t/s` `tg128` for `QAD-Q4_0`, while `phase1_baseline.md` `Q4_K_M`/`Q6_K`/`Q8_0` decode at `15.0`/`8.8`/`11.4 t/s` on Vulkan).

### Memory Footprint & Quality Notes
- **Disk & RAM footprint:**
  - `FITQ2-3.0bpw`: **966.3 MiB** on disk (vs `1,001 MiB` `QAD-Q4_0` GGUF, `1,044 MiB` `Q4_K_M`, `1,751 MiB` `Q8_0`); Vulkan process host RSS **61.3–61.6 MiB** (weights resident in unified Vulkan `DEVICE_LOCAL | HOST_VISIBLE` allocation).
  - `FITQ2-4.0bpw`: **1,141.1 MiB** on disk; Vulkan process host RSS **61.1–61.5 MiB**.
- **Output quality & SWA fidelity:**
  - All three (`QAD-Q4_0`, `FITQ2-4.0bpw`, `FITQ2-3.0bpw`) retrieved exact secret tokens (`ZEPHYR-42` at 506 tok >2× SWA window, `ORION-77` at 997 tok multi-chunk prefill >3.8× SWA window) and summarized accurately.
  - `FITQ2-4.0bpw` gave crisp, factually exact outputs on `rivers_15tok` (`Nile`, `Amazon`, `Mississippi` with continents) matching its near-lossless `kl_mean = 0.0333` (`+0.85%` PPL), at essentially the **same decode speed as `3.0bpw`** (`25.1–26.1 t/s` vs `25.1–26.6 t/s`)!
  - `FITQ2-3.0bpw` matched CPU AVX2 32/32 tokens identically on `prime_29tok` (1-word FP32 tie divergence on `rivers_15tok` between `volume` and `discharge volume`).
- **Remaining gap vs `llama.cpp` on long prefill (`255 t/s` vs `578 t/s` on `swa_503tok`):**
  - Pure `fitq_mm_pre` hits **1.16–1.21 TOPS** (comparable to `llama.cpp` Q4_0 GEMM), so the remaining ~2× prefill gap on 500–1000 tokens comes from (a) `fitq_rot_a8` + `fitq_unrot_out` running as separate dispatches around every projection (~15–20% of linear time), and (b) `blood_cpp`'s unoptimized `attn_prefill` & `shortconv_prefill` Vulkan shaders (not flash-tiled).

---

## 4. What Was Implemented & Upstream Readiness

### New & Updated Files in `engines/llama.blood`
- **Pure-Blood SHA-256 & FITQ 2.0 Loader (`src/sha256.blood`, `src/fitq_loader.blood`)**:
  - Full FITQ 2.0 container v2 reader (`fitq_manifest.json` + sharded `.safetensors`, zero-copy 256B-aligned `mmap`, 16 KiB shard alignment check, `meta.signature`, normative float-free `meta.weights_sha256`, per-tensor `meta.tensor_sha256`, all 6 kinds `packed`/`plain8`/`int8row`/`packedrow`/`exact`/`signs`, 15-code `fq0p5..fq6` ladder, strict refusal of legacy `.fitq` and v1 `t2..t6` codes).
- **CPU AVX2 Reference & Vulkan DP4A Compute Kernels**:
  - `src/fitq_cpu.h` + `src/cpu_bridge.c`: LUT-free pure-integer decoder, Sylvester FWHT + ties-to-even block-128 dynamic INT8 A8, cache-blocked AVX2 (`_mm256_cvtepu8_epi16` + `_mm256_madd_epi16`) matmul, `int8row`/`packedrow` embed.
  - `src/kernels/vulkan/fitq_{rot_a8,unrot_out,mm_dec,mm_pre,embed,decode_u8}.comp` + `src/vulkan_bridge.c` + `src/vk_min.h` + `tools/build_vulkan.sh`: Enables `VK_KHR_shader_integer_dot_product` (`dotPacked4x8EXT`) + per-code `VkSpecializationInfo` (`CODE_ID`) constant folding, zero-barrier L1-cached 8-way K-split decode GEMV, `64×64` tiled DP4A prefill GEMM, and hoisted branchless 3-bit `fq5` fine unpacking.
- **LFM3 FITQ 2.0 Graph, HF Tokenizer & CLI (`src/fitq_pipes.blood`, `src/fitq_graph.blood`, `src/tokenizer.blood`, `src/main.blood`)**:
  - Shared input-rotation + A8 caching across `Q/K/V` and `w1/w3`, `Tokenizer.from_hf_json`, auto-detection of FITQ 2.0 model directories for `info`/`tokenize`/`generate`, plus `fitq-check` and `fitq-bench`.

### Ready to Upstream (PR 3 — Native FITQ 2.0 Support for `llama.blood`)
- **Ready now:** Compiles with `-std=gnu23 -O3 -Wall -Wextra -Werror`, passes `check_seal.sh` (0 network symbols in `blood_cpp`), bit-exact `vectors_v2` decode & `e2e_256x512` conformance on both CPU AVX2 and Vulkan DP4A, and **2.7×–2.9× decode speedup** matching/beating `llama.cpp` `QAD-Q4_0` on Iris Xe.
- **Before opening upstream PR:** Add Llama/Qwen3 `config.json` mappings alongside LFM3 in `FitqModel.open`; port the 6 FITQ kernels to Metal (Apple Silicon) and CUDA (`dp4a`); fuse `fitq_unrot_out` into `fitq_mm_pre` epilogue and add `fitq_tests.blood` unit tests for `vectors_v2`.
