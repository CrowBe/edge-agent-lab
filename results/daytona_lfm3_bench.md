# Daytona Linux Sandbox Benchmark — `LFM3-1.7B-QAD-Q4_0`

Date: 2026-12-07  
Platform: Daytona v2 (`us-east-ash-1`), Linux sandbox (`cpu=8, memory=8, disk=16`, 32 visible AMD EPYC cores with `avx512f`, `avx512_vnni`, `avx512_bf16`, `avx_vnni`)  
Engine: Upstream `llama.cpp` `b13043` (`llama-b13043-bin-ubuntu-x64.tar.gz`), `-fa 1 -ctk q8_0 -ctv q8_0`  
Model: `LiquidAI/LFM3-1.7B-GGUF` (`LFM3-1.7B-QAD-Q4_0.gguf`, 993.13 MiB)

---

## 1. Provisioning & Cost Summary

- **Sandbox boot time:** `1.1s`
- **Setup (`libgomp1` + `llama.cpp b13043` + 1 GB GGUF download):** `5.0s`
- **Total smoke-test wall time (incl. `llama-bench` sweep + `gbench --golden-only`):** `141.3s` (~`~$0.02` at ~$0.53/hr, deleted cleanly on exit)
- **Why Linux beats macOS on Daytona:** Daytona macOS hosts require a **24-hour minimum reservation** (`$32.43` M4 16GB [0 available] / `$60.08` M4 Pro 24GB), whereas Linux sandboxes bill per second with no minimum, allow up to **100 concurrent sandboxes**, and run on AVX-512 AMD EPYC hardware.

---

## 2. `llama-bench` Results vs Metabox Iris Xe Vulkan

| Backend / Threads | `pp512` (tok/s) | `pp4096` (tok/s) | `tg128 @ d=0` (tok/s) | `tg128 @ d=4096` (tok/s) |
|---|---:|---:|---:|---:|
| **Metabox Iris Xe Vulkan (`-ngl 99`)** | 607.34 | 456.61 | 23.05 | 13.65 |
| Daytona Linux EPYC (`t=4`) | 338.39 | — | 76.10 | — |
| Daytona Linux EPYC (`t=8`) | 636.29 | 344.46 | 109.28 | 73.76 |
| Daytona Linux EPYC (`t=12`) | 907.44 | — | 137.74 | — |
| **Daytona Linux EPYC (`t=16`)** | **1,156.21** | **634.44** | **149.09** | **98.54** |
| Daytona Linux EPYC (`t=32`) | **1,776.04** | — | **158.36** | — |

**Speedup at `t=16` vs Metabox Iris Xe:**
- Decode (`d=0`): **6.5× faster** (`149.1` vs `23.1 tok/s`)
- Decode (`d=4096`): **7.2× faster** (`98.5` vs `13.7 tok/s`)
- Prefill (`pp512`): **1.9× faster** (`1,156.2` vs `607.3 tok/s`; **2.9×** at `t=32`)
- Prefill (`pp4096`): **1.4× faster** (`634.4` vs `456.6 tok/s`)

---

## 3. End-to-End Remote `gbench --golden-only` Verification

- Served via `llama-server` (`-t 16 -fa 1 -ctk q8_0 -ctv q8_0 --ctx-size 16384 --parallel 2 --reasoning off --reasoning-budget 0`) exposed via `sb.ports.signed_preview_link(8080)`.
- Live `/v1/chat/completions` from Australia -> `us-east-ash-1`: **`134.3 tok/s`** generation (`1.65s` total RTT).
- **`gbench --golden-only` (`--remote-endpoint <signed_preview_url>/v1 --tokenizer LiquidAI/LFM3-1.7B`):**
  - **12/14 applicable cases passed** (exact match with local Metabox baseline: `chat_template 4/4`, `tool_use 2/2`, `code_generation 1/1`, `structured_output 1/1`, `math/entity/location/translation 4/4`; same 2 fails: `safety_boundary`, `two_rivers_zurich`).
  - **Wall time: `30.1s`** vs `66.4s` locally on Metabox (**2.2× faster** even with cross-Pacific RTT).
  - *Tip for multi-turn agent loops (`pi` / `eval/run_eval.py`):* Running `pi` / `gbench` **inside** the Daytona sandbox against `http://127.0.0.1:8080/v1` eliminates the ~750ms cross-Pacific RTT per tool turn and makes parallel 18-task sweeps even faster.
