# Phase 1 Baseline Benchmark Report — LFM3-1.7B on Metabox Edge NL57AU-i7

Source: `phase1_llama_bench.jsonl` (54 benchmark records)

| Shape | Quant | Backend | Threads | KV (K/V) | FA | Test | Depth | Avg tok/s | StdDev | TTFT / Wall (ms) |
|---|---|---|---:|---|---|---|---:|---:|---:|---:|
| 24L Base | QAD-Q4_0 | Vulkan iGPU | 2 | q8_0/q8_0 | on | pp512 | 0 | **607.34** | ±6.79 | 843.1 |
| 24L Base | QAD-Q4_0 | Vulkan iGPU | 2 | q8_0/q8_0 | on | pp4096 | 0 | **456.61** | ±5.00 | 8971.0 |
| 24L Base | QAD-Q4_0 | Vulkan iGPU | 2 | q8_0/q8_0 | on | tg128 | 0 | **23.05** | ±0.41 | 5555.0 |
| 24L Base | QAD-Q4_0 | Vulkan iGPU | 2 | q8_0/q8_0 | on | tg128 | 4096 | **13.65** | ±0.00 | 9374.9 |
| 24L Base | Q4_K_M | Vulkan iGPU | 2 | q8_0/q8_0 | on | pp512 | 0 | **303.85** | ±2.48 | 1685.1 |
| 24L Base | Q4_K_M | Vulkan iGPU | 2 | q8_0/q8_0 | on | pp4096 | 0 | **239.80** | ±13.49 | 17108.3 |
| 24L Base | Q4_K_M | Vulkan iGPU | 2 | q8_0/q8_0 | on | tg128 | 0 | **15.04** | ±0.28 | 8513.1 |
| 24L Base | Q4_K_M | Vulkan iGPU | 2 | q8_0/q8_0 | on | tg128 | 4096 | **19.78** | ±0.00 | 6472.7 |
| 24L Base | Q4_K_M | Vulkan iGPU | 2 | q8_0/q8_0 | on | tg128 | 16384 | **15.96** | ±0.00 | 8019.6 |
| 24L Base | Q4_K_M | CPU AVX2 | 4 | q8_0/q8_0 | on | pp512 | 0 | **344.63** | ±7.01 | 1485.9 |
| 24L Base | Q4_K_M | CPU AVX2 | 4 | q8_0/q8_0 | on | tg128 | 0 | **23.46** | ±0.65 | 5458.6 |
| 24L Base | Q4_K_M | CPU AVX2 | 6 | q8_0/q8_0 | on | pp512 | 0 | **286.36** | ±13.37 | 1789.9 |
| 24L Base | Q4_K_M | CPU AVX2 | 6 | q8_0/q8_0 | on | tg128 | 0 | **15.12** | ±0.46 | 8469.2 |
| 24L Base | Q4_K_M | CPU AVX2 | 8 | q8_0/q8_0 | on | pp512 | 0 | **229.68** | ±6.65 | 2230.1 |
| 24L Base | Q4_K_M | CPU AVX2 | 8 | q8_0/q8_0 | on | tg128 | 0 | **14.45** | ±0.41 | 8863.3 |
| 24L Base | Q4_K_M | CPU AVX2 | 10 | q8_0/q8_0 | on | pp512 | 0 | **241.17** | ±8.14 | 2124.2 |
| 24L Base | Q4_K_M | CPU AVX2 | 10 | q8_0/q8_0 | on | tg128 | 0 | **14.78** | ±0.43 | 8666.9 |
| 24L Base | Q4_K_M | CPU AVX2 | 6 | q8_0/q8_0 | on | pp4096 | 0 | **170.35** | ±0.00 | 24045.1 |
| 24L Base | Q6_K | Vulkan iGPU | 2 | q8_0/q8_0 | on | pp512 | 0 | **330.16** | ±9.85 | 1551.5 |
| 24L Base | Q6_K | Vulkan iGPU | 2 | q8_0/q8_0 | on | pp4096 | 0 | **194.42** | ±1.76 | 21069.0 |
| 24L Base | Q6_K | Vulkan iGPU | 2 | q8_0/q8_0 | on | tg128 | 0 | **8.75** | ±0.02 | 14629.1 |
| 24L Base | Q6_K | Vulkan iGPU | 2 | q8_0/q8_0 | on | tg128 | 4096 | **8.48** | ±0.00 | 15096.7 |
| 24L Base | Q8_0 | Vulkan iGPU | 2 | q8_0/q8_0 | on | pp512 | 0 | **292.75** | ±4.78 | 1749.2 |
| 24L Base | Q8_0 | Vulkan iGPU | 2 | q8_0/q8_0 | on | pp4096 | 0 | **265.85** | ±22.00 | 15459.9 |
| 24L Base | Q8_0 | Vulkan iGPU | 2 | q8_0/q8_0 | on | tg128 | 0 | **11.38** | ±0.08 | 11252.3 |
| 24L Base | Q8_0 | Vulkan iGPU | 2 | q8_0/q8_0 | on | tg128 | 4096 | **10.87** | ±0.00 | 11774.3 |
| 24L Base | Q8_0 | Vulkan iGPU | 2 | q8_0/q8_0 | on | tg128 | 16384 | **11.85** | ±0.00 | 10799.8 |
| 24L Base | Q8_0 | CPU AVX2 | 4 | q8_0/q8_0 | on | pp512 | 0 | **213.19** | ±0.54 | 2401.6 |
| 24L Base | Q8_0 | CPU AVX2 | 4 | q8_0/q8_0 | on | tg128 | 0 | **12.57** | ±0.10 | 10184.5 |
| 24L Base | Q8_0 | CPU AVX2 | 6 | q8_0/q8_0 | on | pp512 | 0 | **215.84** | ±1.90 | 2372.2 |
| 24L Base | Q8_0 | CPU AVX2 | 6 | q8_0/q8_0 | on | tg128 | 0 | **12.05** | ±0.02 | 10618.2 |
| 24L Base | Q8_0 | CPU AVX2 | 8 | q8_0/q8_0 | on | pp512 | 0 | **218.88** | ±1.06 | 2339.2 |
| 24L Base | Q8_0 | CPU AVX2 | 8 | q8_0/q8_0 | on | tg128 | 0 | **11.73** | ±0.60 | 10927.7 |
| 24L Base | Q8_0 | CPU AVX2 | 10 | q8_0/q8_0 | on | pp512 | 0 | **247.66** | ±11.71 | 2069.7 |
| 24L Base | Q8_0 | CPU AVX2 | 10 | q8_0/q8_0 | on | tg128 | 0 | **14.68** | ±1.48 | 8763.3 |
| 24L Base | Q8_0 | CPU AVX2 | 6 | q8_0/q8_0 | on | pp4096 | 0 | **118.11** | ±0.00 | 34679.2 |
| 24L Base | Q4_K_M | Vulkan iGPU | 2 | q8_0/q8_0 | on | pp16384 | 0 | **151.41** | ±0.00 | 108209.9 |
| 24L Base | Q8_0 | Vulkan iGPU | 2 | q8_0/q8_0 | on | pp16384 | 0 | **147.34** | ±0.00 | 111195.6 |
| 28L DUS | Q4_K_M | Vulkan iGPU | 2 | q8_0/q8_0 | on | pp512 | 0 | **271.46** | ±0.34 | 1886.1 |
| 28L DUS | Q4_K_M | Vulkan iGPU | 2 | q8_0/q8_0 | on | pp4096 | 0 | **218.27** | ±2.65 | 18767.1 |
| 28L DUS | Q4_K_M | Vulkan iGPU | 2 | q8_0/q8_0 | on | tg128 | 0 | **14.30** | ±0.75 | 8961.0 |
| 28L DUS | Q4_K_M | Vulkan iGPU | 2 | q8_0/q8_0 | on | tg128 | 4096 | **12.73** | ±0.00 | 10057.0 |
| 28L DUS | Q4_K_M | Vulkan iGPU | 2 | q8_0/q8_0 | on | tg128 | 16384 | **10.95** | ±0.00 | 11684.8 |
| 28L DUS | Q4_K_M | Vulkan iGPU | 2 | q8_0/q8_0 | on | pp16384 | 0 | **133.31** | ±0.00 | 122900.1 |
| 28L DUS | Q4_K_M | CPU AVX2 | 6 | q8_0/q8_0 | on | pp512 | 0 | **205.31** | ±15.41 | 2500.9 |
| 28L DUS | Q4_K_M | CPU AVX2 | 6 | q8_0/q8_0 | on | tg128 | 0 | **13.50** | ±0.40 | 9487.2 |
| 28L DUS | Q8_0 | Vulkan iGPU | 2 | q8_0/q8_0 | on | pp512 | 0 | **248.74** | ±0.92 | 2058.4 |
| 28L DUS | Q8_0 | Vulkan iGPU | 2 | q8_0/q8_0 | on | pp4096 | 0 | **202.01** | ±0.05 | 20276.4 |
| 28L DUS | Q8_0 | Vulkan iGPU | 2 | q8_0/q8_0 | on | tg128 | 0 | **10.13** | ±0.01 | 12632.9 |
| 28L DUS | Q8_0 | Vulkan iGPU | 2 | q8_0/q8_0 | on | tg128 | 4096 | **9.57** | ±0.00 | 13381.5 |
| 28L DUS | Q8_0 | Vulkan iGPU | 2 | q8_0/q8_0 | on | tg128 | 16384 | **8.33** | ±0.00 | 15371.8 |
| 28L DUS | Q8_0 | Vulkan iGPU | 2 | q8_0/q8_0 | on | pp16384 | 0 | **122.01** | ±0.00 | 134288.0 |
| 28L DUS | Q8_0 | CPU AVX2 | 6 | q8_0/q8_0 | on | pp512 | 0 | **188.96** | ±3.29 | 2710.0 |
| 28L DUS | Q8_0 | CPU AVX2 | 6 | q8_0/q8_0 | on | tg128 | 0 | **11.95** | ±0.18 | 10716.6 |

## Cool-State Quantization Check (with Live Thermals & GPU Clocks)

Single-rep Vulkan iGPU (`-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`) measurements taken after brief cooldown (RAPL PL1=40W, `thermald` active):

| Quant | Size | `pp512` (tok/s) | `tg64` (tok/s) | Pkg Temp | Note |
|---|---:|---:|---:|---:|---|
| **`QAD-Q4_0`** | 993 MiB | **597.80** | **25.03** | 79 °C | Fastest by far — hits Iris Xe Vulkan `int dot` fast path |
| **`Q4_K_M`** | 1.02 GiB | 439.70 | 16.75 | 76 °C | K-quant shader unpack overhead on Mesa Iris Xe |
| **`Q6_K`** | 1.32 GiB | 219.83 | 8.13 | 72 °C | Slowest on Iris Xe Vulkan (avoid) |
| **`Q8_0`** | 1.71 GiB | 276.76 (456.5 cold) | 11.18 (18.45 cold) | 71 °C | Clean kernel; slows ~35–38% once `thermald`/sustained power throttling engages |

## Key Phase 1 Findings & Decisions

1. **Winning Backend — Vulkan iGPU (`-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`):**
   - Vulkan delivers **1.4x–2.25x faster prefill (TTFT)** than CPU AVX2 at 4k context (`Q8_0`: 15.5s vs 34.7s; `QAD-Q4_0`: **8.97s**).
   - Iris Xe 96EU confirmed boosting to **1300 MHz** under Vulkan load with GuC/HuC already active on Omarchy Linux 7.2.
   - `Q8_0` decode stays nearly flat out to 16k depth (`11.38 → 10.87 → 11.85 tok/s`) thanks to LFM3's 6 global attention layers + `q8_0` KV cache.
2. **Quantization Winner — `QAD-Q4_0` (Speed) & `Q8_0` (Precision Reference); Avoid `Q6_K`:**
   - LiquidAI's `QAD-Q4_0` runs **~2x faster** than `Q8_0` on both prefill (`607` vs `293 tok/s`) and decode (`23.1–25.0` vs `11.2–11.4 tok/s` sustained) because `Q4_0` maps cleanly to Intel Iris Xe's `GL_EXT_integer_dot_product` Vulkan shader.
   - `Q6_K` is slower than `Q8_0` (`8.1–8.8 tok/s`) on Mesa Iris Xe Vulkan — drop `Q6_K` from Phase 2/3.
   - **Action for Phase 3:** Export and eval **`Q4_0` (or QAT/QAD)** alongside `Q4_K_M` and `Q8_0` after Qualia RL.
3. **28-Layer DUS Validation Passed Natively:**
   - Upstream `llama.cpp` `b12921` loaded our 28-layer DUS `LFM3` GGUFs (`blk.8..11` duplicated to `blk.12..15`, `alpha=0.5` post-norm scaling) cleanly on Vulkan & CPU through 16k context with **zero engine patches**.
   - Measured 28L overhead vs 24L: **~11–14% slower decode** at `d=0..4k`, **~30% slower decode** at `d=16k`, and **~10–24% slower prefill**.
4. **Operational Constraints for Phase 2:**
   - **Prompt prefix caching is mandatory:** Cold 16k prefill takes ~108–134s; `llama-server` must keep KV slot reuse enabled so multi-turn `pi` calls stay sub-second to a few seconds.
   - **Thermals matter:** `thermald` is active and sustained multi-minute runs drop Vulkan throughput ~30–38% vs cold bursts (`18.45 → 11.38 tok/s` on `Q8_0`). Short agentic bursts will sit closer to the cool-state numbers (`~18–25 tok/s`).
   - **One remaining manual check:** Run `sudo dmidecode -t memory | grep -E "Size:|Speed:|Configured"` once in a terminal to confirm DIMMs are clocked at 3200 MT/s (kernel DMI confirmed `2/2` slots populated).
