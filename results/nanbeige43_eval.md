# Nanbeige4.3-3B Pipeline Evaluation — Metabox Edge NL57AU-i7

Date: 2026-12-20  
Hardware: Metabox Edge NL57AU-i7 (Intel Core i7-1355U, 96EU Iris Xe, 32GB DDR4-3200, Omarchy Linux)  
Engine: Upstream `llama.cpp` (`b12921`, `engines/llama.cpp/build-vk`) — native `LLM_ARCH_NANBEIGE` looped transformer (`22` physical layers × `2` loops = `44` logical layers, shared weights, per-logical-layer KV slots), native XML `<function=...><parameter=...>` tool-call parser via `--jinja` (zero engine patches).

---

## 1. Phase 1 Throughput Summary (`llama-bench`)

Full raw table: `results/nanbeige43_bench.md` (`results/nanbeige43_llama_bench.jsonl`, 30 records, `FA=on`, `KV=q8_0/q8_0`).

| Model & Quant | Size | Backend | `pp512` (tok/s) | `pp4096` (tok/s) | `tg128 @ d=0` (tok/s) | `tg128 @ d=4096` (tok/s) |
|---|---:|---|---:|---:|---:|---:|
| **`LFM3-1.7B-QAD-Q4_0`** *(ref)* | 1.00 GiB | Vulkan iGPU (`-ngl 99`) | **607.34** | **456.61** | **23.05** | **13.65** |
| **`MiniCPM5-15B-A2.5B-Q4_0`** *(ref)* | 8.05 GiB | Vulkan iGPU (`-ngl 99`) | 174.61 | 68.89 | 10.05 | 7.73 |
| **`MiniCPM5-15B-A2.5B-Q4_K_M`** *(ref)* | 8.48 GiB | Vulkan iGPU (`-ngl 99`) | 113.93 | 62.51 | 11.44 | 7.84 |
| **`Nanbeige4.3-3B-Q4_K_M`** (QAD mixed) | 2.60 GiB | **Vulkan iGPU (`-ngl 99`)** | **109.83** | **40.38** | **6.79** | **4.06** |
| `Nanbeige4.3-3B-Q4_K_M` | 2.60 GiB | CPU AVX2 (`-ngl 0`, t=4) | 91.66 | — | 4.35 | — |
| `Nanbeige4.3-3B-Q6_K` (QAD + RL-QAT) | 3.47 GiB | Vulkan iGPU (`-ngl 99`) | 52.48 | 34.00 | 2.85 | 2.15 |
| `Nanbeige4.3-3B-Q6_K` | 3.47 GiB | CPU AVX2 (`-ngl 0`, t=4) | 56.45 | — | 3.89 | — |
| `Nanbeige4.3-3B-Q8_0` | 4.13 GiB | Vulkan iGPU (`-ngl 99`) | 86.31 | 35.80 | 3.28 | 3.01 |
| `Nanbeige4.3-3B-Q8_0` | 4.13 GiB | CPU AVX2 (`-ngl 0`, t=6) | 59.23 | — | 3.19 | — |

> **Why Nanbeige4.3-3B is bandwidth-limited on DDR4-3200:** Looping `22` physical layers `2×` (`44` logical layers) reads the entire dense weight stack **twice per generated token** (~`5.2 GiB` of weight traffic/token at `Q4_K_M`, ~`8.3 GiB`/token at `Q8_0`) and reads **44 logical layers of KV cache** per decode step. Under sustained multi-turn `llama-server` load (after ~60s thermal steady state), `Q4_K_M` Vulkan settles to **`4.0–4.3 tok/s` decode** and **`51–55 tok/s` turn-1 prefill** (`~17s` TTFT on a ~940-token prompt). `Q6_K` additionally hits the same missing Iris Xe Vulkan `Q6_K` fast path observed on LFM3 (`2.85 tok/s` Vulkan vs `3.89 tok/s` CPU AVX2 `t=4`).

---

## 2. Phase 2 Local 18-Task `pi` Agent Suite (Direct `:8080`, `thinking=off`, `timeout=120s`)

Apples-to-apples comparison against Phase 2 `LFM3-1.7B` and `MiniCPM5-15B-A2.5B` baselines (`runtime/start_server.sh`, `ctx=16384`, `Q8_0` KV, `temp=0.1`, `reasoning_tokens=0` verified across all runs):

| Model & Quant | Pass Rate | Avg Tool Calls | Total Tool Errs | Avg Out Tok | KV Cache Hit | Avg Wall / Task | Pass-Only Avg Wall | Hang Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `LFM3-1.7B-QAD-Q4_0` | 11/18 (61.1%) | 10.00 | 37 (2.06/t) | 967.1 | **91.4%** | **64.99s** | **30.33s** | 33.3% (6) |
| `LFM3-1.7B-Q8_0` | 12/18 (66.7%) | 7.50 | 34 (1.89/t) | 693.5 | 87.6% | 71.71s | 47.56s | 44.4% (8)\* |
| `MiniCPM5-15B-A2.5B-Q4_K_M` | 13/18 (72.2%) | 5.33 | 13 (0.72/t) | 527.6 | 77.1% | 90.13s | 78.64s | 50.0% (9)\* |
| **`MiniCPM5-15B-A2.5B-Q4_0`** | **16/18 (88.9%)** | 5.94 | 4 (0.22/t) | 535.6 | 80.7% | 85.12s | 80.75s | **33.3% (6)\*** |
| **`Nanbeige4.3-3B-Q4_K_M`** | 3/18 (16.7%) | **2.89** | **0 (0.00/t)** | **200.9** | 55.2% | 114.44s | 86.39s | 88.9% (16)\* |

*\*Note: `Nanbeige4.3-3B-Q4_K_M` had **zero** tool errors across all 52 tool calls (`30 read`, `18 bash`, `2 edit`, `2 write`), zero `<think>` leakage, and zero prose verbosity (`content=""` on tool turns). The 16/18 hang rate at `120s` is pure wall-clock starvation: at `4.1 tok/s` sustained decode + `~17s` turn-1 prefill + `~7s` per tool-result prefill, a normal 4-turn, ~600-token coding task requires `~190–220s`, cutting off almost every task mid-`edit`.*

---

## 3. Isolating Capability vs Wall-Clock Starvation (`timeout=240s` & `thinking=concise`)

To separate model capability from 120s hardware starvation and test concise thinking (`--thinking concise --reasoning-budget 128`, `pi --thinking low`), we compared `thinking=off` vs `thinking=concise (b=128)` at **`timeout=240s`** on a 7-task stratified set (`01`, `02`, `04` from the 120s passers + `06`, `08`, `10`, `17` from the 120s timeouts):

| Task | Category | `off @ 120s` | `off @ 240s` (probe) | `concise b=128 @ 240s` |
|---|---|---|---|---|
| `01_read_config_value` | `inspect` | **PASS** (3tc, 0err, 292tok, 77.2s) | — | **PASS** (3tc, 0err, 538tok, 198.6s) |
| `02_find_symbol_line` | `inspect` | **PASS** (2tc, 0err, 172tok, 61.9s) | — | **PASS** (3tc, 0err, 531tok, 158.5s) |
| `04_fix_off_by_one` | `bugfix` | **PASS** (4tc, 0err, 332tok, 120.1s) | — | HANG (4tc, 0err, 465tok, 240.1s) |
| `06_fix_json_merge` | `bugfix` | HANG (2tc, 0err, 78tok, 120.0s) | **PASS** (5tc, 0err, 605tok, 240.1s) | HANG (4tc, 1err, 773tok, 240.1s) |
| `08_fix_csv_totals` | `bugfix` | HANG (3tc, 0err, 321tok, 120.1s) | HANG (5tc, 0err, 552tok, 240.0s) | HANG (3tc, 0err, 313tok, 240.1s) |
| `10_add_cli_flag` | `refactor` | HANG (3tc, 0err, 169tok, 120.1s) | **PASS** (6tc, 0err, 570tok, 240.1s) | HANG (4tc, 1err, 377tok, 240.1s) |
| `17_fix_interval_merger` | `debug` | HANG (2tc, 0err, 77tok, 120.0s) | **PASS** (4tc, 0err, 724tok, 240.0s) | HANG (3tc, 1err, 346tok, 240.1s) |

### Summary of Findings
1. **The model itself is genuinely strong and extraordinarily clean at tool use:** When un-starved at `240s` (`thinking=off`), **3/4 (75%)** of the hung tasks flipped to **PASS** — including `17_fix_interval_merger`, a hard `debug` task that both `LFM3-1.7B` models and `MiniCPM5-15B-A2.5B-Q4_K_M` failed — with **0 tool errors across all 72 tool calls** (`52` in the 18-task run + `20` in the 240s probe).
2. **Looped 2×3B is a poor hardware match for DDR4-3200 / Iris Xe:** Even at `Q4_K_M` (`2.60 GiB`), the 2× loop makes every token read `~5.2 GiB` of weights + `44` logical KV layers. Sustained decode (`4.1 tok/s`) is **2.5× slower than `MiniCPM5-15B-A2.5B-Q4_0`** (`10.05 tok/s` bench / `~8–10 tok/s` sustained) and **~4–5× slower than `LFM3-1.7B-QAD-Q4_0`**. Even simple 2-tool `inspect` tasks take `62–77s` (vs `5–8s` on LFM3 and `16–18s` on MiniCPM5).
3. **`thinking=concise (b=128)` makes the latency bottleneck fatal locally:** Adding up to `128` reasoning tokens per turn inflated simple tasks by **2.6×** (`01`: `77.2s → 198.6s`, `02`: `61.9s → 158.5s`) and caused all 5 code-editing tasks (`04`, `06`, `08`, `10`, `17`) to time out even at `240s` (`2/7` vs `6/7` effective with `thinking=off`).
4. **Hardware recommendation:**
   - **On this Metabox (DDR4-3200 / Iris Xe):** Keep **`LFM3-1.7B-QAD-Q4_0`** for fast `<25s` loops and **`MiniCPM5-15B-A2.5B-Q4_0`** (`88.9%` at `120s`, `10+ tok/s`) as the high-accuracy local model. A sparse MoE (`2.5B` active params, 1 pass) beats a dense looped `3B × 2` (`~6B` effective weight reads/token) by ~2.5× on DDR4-3200.
   - **Where `Nanbeige4.3-3B` shines:** Higher-bandwidth hardware (discrete GPU with ≥200 GB/s VRAM or Apple Silicon M-series Pro/Max unified memory), where `Q6_K` or `Q4_K_M` can sustain `35–80+ tok/s` and take full advantage of its ultra-clean zero-error tool calling and strong reasoning/coding ability (`Q4_K_M` + `DFlash2` speculative decoding is also worth revisiting on higher-bandwidth silicon).
