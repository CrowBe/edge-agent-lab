# `blood.cpp` (`llama.blood`) — Vulkan Compute + CPU AVX2 + LFM3-1.7B Prototype Report

Machine: **13th Gen Intel Core i7-1355U** (2P+8E, 12T) · **Intel Iris Xe Graphics (RPL-U, 96EU, Mesa ANV, Vulkan 1.4.363)** · **31 GiB RAM** · Omarchy Linux  
Model: `models/LFM3-1.7B-QAD-Q4_0.gguf` (1001 MiB, 24L tri-hybrid: 13 ShortConv `k=7`, 5 SWA `w=256`, 6 Global Attn, partial RoPE, head-wise attention gate, sandwich norm, tied `Q6_K` embeddings)  
Toolchain: **Blood `0.0.28`** (`#de7e0ab5`) · `glslc` SPIR-V compiler · Upstream `llama.cpp` **`2836c22`**  
Raw benchmark JSON: `results/blood_vs_llama_lfm3.json`

## 1. Greedy Output & Tokenization Parity (vs Upstream `llama.cpp 2836c22`)

Every prompt was rendered with explicit thinking control (`--no-think` / `<think></think>`) and run greedily (`--temp 0 --top-k 1 --repeat-penalty 1.0`) with FP16 KV cache on all three engines (`blood_cpp` Vulkan, `blood_cpp` CPU AVX2, and `llama-server` Vulkan):

| Prompt Case | Prompt Tokens (Blood vs llama.cpp) | Greedy Tokens Matched (`blood_cpp` VK vs `llama.cpp` VK) | `blood_cpp` VK == `blood_cpp` CPU | Exercised LFM3 Features |
|---|---:|---:|---|---|
| `rivers_15tok` | **15 / 15** (exact) | **17 / 17** (100%) | Exact match | ShortConv `k=7`, Global Attn, Head Gate, Sandwich Norm, Partial RoPE |
| `prime_29tok` | **29 / 29** (exact) | **64 / 64** (100%) | Exact match | Multi-step code generation, rolling ShortConv state |
| `swa_503tok` | **503 / 503** (exact) | **64 / 64** (100%) | Exact match | **SWA `window=256` (>2× window)**, SWA RoPE `base=10000` vs Global `base=1000000` |
| `swa_1000tok` | **983 / 983** (exact) | **64 / 64** (100%) | — | **Multi-chunk prefill (`512 + 470`)**, cross-chunk rolling ShortConv state, **SWA (>3.8× window)** |
| **Total** | **1,530 / 1,530 (100%)** | **209 / 209 (100%)** | **145 / 145 (100%)** | Full tri-hybrid parity |

Layer-0 hidden state max absolute difference (`gate0_run model`, CPU vs Vulkan): **`4e-7`**; full 24-layer 128K-vocab logits max abs diff: **`0.00124`** (identical argmax). Multi-agent shared-prefix decode (`blood_cpp agents`, 2 concurrent agents sharing a system prefix) also verified cleanly on Vulkan (`agent 0`: rivers, `agent 1`: planets), confirming per-agent `shared_conv → tail_conv` handoff and batched `r=8` decode kernels.

## 2. Performance: `blood_cpp` (Vulkan / CPU AVX2) vs Upstream `llama.cpp` (`2836c22`, Vulkan)

All runs on `models/LFM3-1.7B-QAD-Q4_0.gguf`, FP16 KV cache, greedy decoding (`--no-think`):

| Prompt Case | Tokens (P / G) | `blood_cpp` Vulkan Prefill | `blood_cpp` Vulkan Decode | `blood_cpp` CPU AVX2 (4T) Prefill | `blood_cpp` CPU AVX2 (4T) Decode | `llama.cpp` Vulkan Prefill | `llama.cpp` Vulkan Decode |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rivers_15tok` | 15 / 17 | 358.4 ms (**39.1 t/s**) | **8.71 t/s** | 25.3 t/s | 9.10 t/s | 321.7 ms (46.6 t/s) | 26.25 t/s |
| `prime_29tok` | 29 / 64 | 359.2 ms (**77.9 t/s**) | **9.20 t/s** | 27.8 t/s | 9.53 t/s | 188.6 ms (153.8 t/s) | 26.42 t/s |
| `swa_503tok` | 503 / 64 | 2,933.1 ms (**171.1 t/s**) | **8.80 t/s** | 20.1 t/s | 7.71 t/s | 869.9 ms (578.2 t/s) | 25.00 t/s |
| `swa_1000tok` | 983 / 64 | 6,507.7 ms (**150.9 t/s**) | **6.64 t/s** | — | — | 2,615.0 ms (375.9 t/s) | 17.15 t/s |

Binary & seal checks:
- `blood_cpp`: **1.5 MB** (all 13 Vulkan SPIR-V shaders + AVX2 CPU fallback embedded; **0 network symbols** verified by `tests/check_seal.sh`).
- `llama-blood-server`: **2.2 MB** (builds cleanly against the new Linux Vulkan/CPU bridge).

## 3. What Was Built in `engines/llama.blood`

### A. Compute Backend for Linux (Vulkan 1.2 + CPU AVX2 Reference)
- `src/bc_backend.h` & `src/linux_bridge.c`: Clean vtable dispatcher behind `metal_bridge.h`'s 23 `bc_*` symbols. Runtime backend selection via `BLOOD_BACKEND=vulkan|cpu` (defaults to Vulkan compute when available, falling back to CPU AVX2).
- `src/vulkan_bridge.c` + `src/vk_min.h` + `tools/build_vulkan.sh` + `src/kernels/vulkan/*.comp` (13 GLSL compute shaders -> 236 KB `kernels_spv.h`):
  - Dynamically loads `libvulkan.so.1` via `dlopen` (zero link-time Vulkan SDK dependency; `vk_min.h` provides spec-exact Vulkan 1.2 fallback types if `<vulkan/vulkan.h>` is absent).
  - Unified `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` allocation path on integrated GPUs (Iris Xe) with zero-copy host reads/writes.
  - Handles arbitrary 32-byte GGUF tensor alignments via `minStorageBufferOffsetAlignment`-aligned SSBO bindings + push-constant sub-offsets.
  - Dedicated `vec4`/`uint16_t` `mm_dec_q4_0.comp`, `mm_dec_q6_K.comp` (critical for LFM3's 210 MB tied `Q6_K` LM head), `BM=64×BN=64` shared-memory tiled `mm_pre_q4_0.comp`, plus `embed`, `rms_norm`, `rope_q`, `kv_store`, `elem`, `argmax`, `shortconv`, `attn_prefill`, `attn_decode`, and `mm_generic` (`Q4_1`, `Q4_K`, `Q8_0`, `F16`, `BF16`).
- `src/cpu_bridge.c`: Multi-threaded (`pthread`, `BLOOD_THREADS=N`) CPU reference backend with runtime-dispatched `__attribute__((target("avx2,fma,f16c")))` kernels for `Q4_0` (1-row and 4-row batched), `Q6_K`, and `Q8_0`, plus full scalar fallbacks.

### B. `LFM3` Tri-Hybrid Architecture Support
- `src/model.blood` & `src/gguf_loader.blood`: Parses `general.architecture == "lfm3"`, per-layer `head_count_kv` arrays (`0` = ShortConv, `>0` = Attention), `sliding_window_pattern` bool arrays, `sliding_window`, `rope.freq_base_swa`, `shortconv.l_cache`, optional sandwich norms (`post_attention_norm`, `post_ffw_norm`), `attn_gate.weight`, and `shortconv.{conv,in_proj,out_proj}.weight`. Allocates KV cache only for attention layers (`11/24`, saving 54% KV RAM).
- `src/enc_ops.blood`, `src/enc_attn.blood`, `src/enc_matmul.blood`: Optional `Lfm3Pipes` (`shortconv_prefill`, `shortconv_decode`, `attn_head_gate`) and `SwaAttnPipes` (`attn_prefix_swa`, `attn_tail_swa`, `attn_prefill_swa`) opened lazily only when `is_lfm3` / `sliding_window > 0` so existing Llama/Qwen3/Mistral Metal/CUDA paths remain untouched.
- `src/graph.blood`: Full LFM3 prefill & decode graph with dual `inv_freq` / `inv_freq_swa` tables (partial RoPE via `rope_freqs.weight` on global layers, full RoPE `base=10000` on SWA layers), fused rolling ShortConv state (`shared_conv` -> `tail_conv` per-agent handoff), SWA masking (`q_pos - k_pos < 256`), head-wise sigmoid attention gating, and sandwich RMS norms.
- `src/tokenizer.blood` & `src/chat.blood`: Adds `"lfm2"` pre-tokenizer (`llama-bpe` rules, `max_digits=3`) and `ChatStyle.Lfm3` (leading BOS `<|startoftext|>`, ChatML turns, `--no-think` emitting `<think></think>`).

## 4. Upstream PR Roadmap for `Heman10x-NGU/llama.blood`

The work splits cleanly into **two independent, upstreamable PRs**:

1. **PR 1 — Linux Vulkan 1.2 Compute + CPU Reference Backend** (`bc_backend.h`, `linux_bridge.c`, `vulkan_bridge.c`, `vk_min.h`, `cpu_bridge.c`, `src/kernels/vulkan/*.comp`, `tools/build_vulkan.sh`, `src/package.blood`):
   - **Ready now:** Compiles with `-std=gnu23 -O3 -Wall -Wextra -Werror`, passes `check_seal.sh` (0 network symbols), runs both `blood_cpp` and `llama-blood-server`, and passes `gate0_run` logit parity.
   - **Before opening PR:** Wire `cuda_bridge.c` into `linux_bridge.c` as the 3rd backend (auto-priority `cuda -> vulkan -> cpu` when `kernels_fatbin.h` is present) so existing NVIDIA Linux users keep zero-regression CUDA behavior; add `GL_EXT_integer_dot_product` (`dotPacked4x8EXT`) + `Q8_1` activation quantization for `mm_dec_q4_0` to close the remaining ~2.7× decode gap to `llama.cpp` on Iris Xe; run `tests/check_logits.py` on Llama 3.2 1B/3B and Qwen3 GGUFs.
2. **PR 2 — LFM3 Tri-Hybrid Architecture Support** (`model.blood`, `gguf_loader.blood`, `graph.blood`, `enc_ops.blood`, `enc_attn.blood`, `enc_matmul.blood`, `tokenizer.blood`, `chat.blood`):
   - **Ready now:** 100% prompt tokenization and greedy token parity (209/209 tokens up to ~1K context across multi-chunk prefill & SWA) against upstream `llama.cpp`. Existing Llama/Qwen3/Mistral pipelines are unaffected because `Lfm3Pipes` and `SwaAttnPipes` are only instantiated for models that need them.
   - **Before opening PR:** Port the 3 tiny LFM3 kernels (`shortconv_prefill`, `shortconv_decode`, `attn_head_gate`) and SWA window guard to Metal (`src/kernels/*.metal`) and CUDA (`src/kernels/cuda/*.cu`) so LFM3 runs across all 3 GPU backends; add `lfm3` unit tests to `model_tests.blood` and `chat_tests.blood`; zero `shared_conv` in `Graph.reset()` and serialize conv state if `export_block`/`import_block` SSD caching is used on LFM3.
