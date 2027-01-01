# Upstream `llama.cpp` Refresh Benchmark — LFM3-1.7B (`QAD-Q4_0`)

Machine: **13th Gen Intel Core i7-1355U** (2P+8E, 12T) · **Intel Iris Xe Graphics (RPL-U, 96EU, Mesa ANV)** · **31 GiB RAM** · Omarchy Linux  
Model: `models/LFM3-1.7B-QAD-Q4_0.gguf` (1001 MiB, 24L tri-hybrid: 13 ShortConv k=7, 5 SWA w=256, 6 Global Attn)  
Upstream HEAD: **`2836c22`** (`#36357`) vs Phase 1 Baseline **`b12921`** (`08dc1ce`, from `results/phase1_baseline.md`)  
Raw JSONL: `results/upstream_lfm3_llama_bench.jsonl`

## Vulkan iGPU Comparison (`-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`)

| Test | Depth | `b12921` (tok/s) | `2836c22` (tok/s) | Delta | `2836c22` Wall (ms) |
|---|---:|---:|---:|---:|---:|
| `pp512` | 0 | 607.34 ± 6.79 | **756.63 ± 3.46** | **+24.6%** | 676.7 |
| `pp4096` | 0 | 456.61 ± 5.00 | **580.54 ± 11.00** | **+27.1%** | 7,056.8 |
| `tg128` | 0 | 23.05 ± 0.41 | **26.23 ± 0.04** | **+13.8%** | 4,879.4 |
| `tg128` | 4096 | 13.65 ± 0.00 | **23.16 ± 0.00** | **+69.7%** | 5,527.5 |

## CPU AVX2 Thread Sweep (`-ngl 0 -fa 1 -ctk q8_0 -ctv q8_0`, `QAD-Q4_0`)

| Threads | Test | Depth | `2836c22` Avg (tok/s) | StdDev | Wall (ms) | Note |
|---:|---|---:|---:|---:|---:|---|
| 4 | `pp512` | 0 | **515.83** | ±23.01 | 993.6 | Best CPU config (2P+2E sweet spot) |
| 4 | `pp4096` | 0 | **332.19** | ±0.00 | 12,330.3 | — |
| 4 | `tg128` | 0 | **15.92** | ±2.06 | 8,107.9 | Sustained after Vulkan warmup |
| 4 | `tg128` | 4096 | **12.54** | ±0.00 | 10,205.8 | — |
| 6 | `pp512` | 0 | 331.46 | ±2.09 | 1,544.7 | E-core contention |
| 6 | `tg128` | 0 | 13.97 | ±0.76 | 9,179.2 | — |
| 8 | `pp512` | 0 | 346.10 | ±2.53 | 1,479.4 | — |
| 8 | `tg128` | 0 | 11.36 | ±2.67 | 11,585.7 | — |
| 10 | `pp512` | 0 | 335.87 | ±4.03 | 1,524.5 | — |
| 10 | `tg128` | 0 | 13.96 | ±0.39 | 9,174.3 | — |

## Key Takeaways

1. **Major Vulkan iGPU gains across the board:** Prefill jumped **+24.6% (`pp512`)** and **+27.1% (`pp4096`)**, dropping 4K cold TTFT from `8.97 s` down to **`7.06 s`**.
2. **Depth=4096 decode regression fixed:** `tg128 @ d=4096` jumped **+69.7%** (`13.65 → 23.16 tok/s`), holding **88% of d=0 decode throughput** at 4K context thanks to LFM3's 6 global attention layers + improved Vulkan flash-attention / `q8_0` KV paths.
3. **CPU AVX2 4T remains the CPU sweet spot:** `QAD-Q4_0` at 4 threads hits **515.8 tok/s** `pp512` (vs 344.6 tok/s for `Q4_K_M` on `b12921`), while Vulkan iGPU still leads by **1.47× (`pp512`)**, **1.75× (`pp4096`)**, and **1.65×–1.85× (`tg128`)**.
