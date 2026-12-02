# Edge Agent Lab — Execution Plan

Generic, repeatable pipeline for benchmarking, tuning, and deploying ultra-low-latency local agentic coding stacks on constrained edge hardware (starting with **Metabox Edge NL57AU-i7**: Intel Core i7-1355U, 96EU Iris Xe, 32GB DDR4-3200, Omarchy Linux).

**Initial Target Experiment:** `LiquidAI/LFM3-1.7B` (24L baseline & 28L Depth-Up-Scaled) + `pi` harness + `Cortheon` proxy.

---

## 1. System Architecture

Three runtime/training layers:
1. **Local Inference Engine (`llama.cpp`, b11960+):** Serves quantized GGUF models over unified DDR4-3200 memory using Vulkan iGPU or CPU AVX2 (chosen empirically in Phase 1), quantized KV cache (`Q8_0`), and deterministic agent sampling.
2. **Runtime Guardrail & Harness (`pi` + `Cortheon`):** Runs `pi` (`read`, `bash`, `edit`, `write`) both directly against `:8080` and through `Cortheon` (`:18652`) for death-spiral backtracking (`B=3`) and DPO/SFT rescue trace logging.
3. **Cloud Training (`Qualia` — 50 GPU-Hours):** Runs gated experiments: vanilla 24L vs 28L Depth-Up-Scaled (DUS, duplicating layers 8–11 → 12–15 with `alpha=0.5` absorbed into standard linear weights — zero custom engine/vLLM patches), SFT warmup on curated `pi` traces (reusing `harness-tuning` schemas/sources), and `AsyncGRPOTrainer` RL inside unmodified `pi`.

---

## 2. Repository Layout

```text
edge-agent-lab/
├── PLAN.md                     # This execution plan
├── AGENTS.md                   # Repo guardrails and experiment discipline
├── README.md                   # Quickstart and current status
├── scripts/
│   ├── 01_hw_audit.sh          # RAM channels/MT/s, RAPL PL1/PL2, i915 GuC/HuC, Vulkan check
│   ├── 02_build_engine.sh      # Build upstream llama.cpp (Vulkan + CPU; optional OpenVINO)
│   └── 03_bench_baseline.sh    # llama-bench sweep across quants, backends, threads, and 24L vs 28L
├── runtime/
│   ├── start_server.sh         # llama-server :8080 (ctx 16k, Q8 KV, explicit thinking toggle)
│   └── start_cortheon.sh       # Cortheon proxy :18652 (verified against upstream CLI)
├── eval/
│   ├── tasks/                  # 15–20 deterministic local pi repo tasks
│   └── run_eval.py             # Direct (:8080) vs Cortheon (:18652) eval + metrics
├── qualia/
│   ├── make_dus_lfm3.py        # Standard 28L DUS HF builder (layers 8–11 duped, alpha=0.5 absorbed)
│   ├── train_sft_pi.py         # Stage A: 24L vs 28L & zero-think vs concise-think ablation
│   ├── train_grpo_pi.py        # Stage B: TRL AsyncGRPOTrainer inside unmodified pi
│   └── export_gguf.sh          # Merge LoRA -> BF16 -> Q8_0 / Q6_K / Q4_K_M + eval
├── engines/                    # Local engine checkouts/builds (gitignored)
├── models/                     # Downloaded/exported GGUF weights (gitignored)
└── results/                    # Raw benchmark JSON/CSV + markdown delta reports
```

---

## 3. Phased Execution Plan

### Phase 1: Hardware, Firmware & Engine Baseline
**Goal:** Verify full dual-channel DDR4-3200 bandwidth and thermal/power headroom, build `llama.cpp` (b11960+ with Vulkan), and establish exact prefill (TTFT) and decode (`tok/s`) baselines across quantizations (`Q4_K_M`, `Q6_K`, `Q8_0`, plus `QAD-Q4_0` if helpful) and shapes (**24L standard** vs **28L DUS**).

* **Task 1.1 — Silicon & Firmware Audit (`scripts/01_hw_audit.sh`)**
  * Verify 2 × 16GB DDR4 dual-channel @ 3200 MT/s (`dmidecode -t memory`).
  * Verify `powerprofilesctl` (`performance`) and Intel RAPL PL1/PL2/Peak limits (40W/44W/55W).
  * Inspect `i915` GuC/HuC status (`enable_guc`, `dmesg`), Vulkan device capabilities (`vulkaninfo`), and Iris Xe boost clocks (`1300 MHz`, `intel_gpu_top` under load).
* **Task 1.2 — Build Optimized Inference Engine (`scripts/02_build_engine.sh`)**
  * Clone upstream `llama.cpp` (latest `b11960+` with native LFM3 tri-hybrid support).
  * Build Vulkan + CPU AVX2 release binary (`cmake -B build-vk -G Ninja -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release`).
  * *(Optional follow-up only if Vulkan underperforms)*: Evaluate OpenVINO/SYCL (note: `ggml-openvino` op fallbacks on `SSM_CONV` can hurt LFM3 performance).
* **Task 1.3 — Baseline Benchmark (`scripts/03_bench_baseline.sh`)**
  * Download `LiquidAI/LFM3-1.7B-GGUF` (`Q4_K_M`, `Q6_K`, `Q8_0`).
  * Run `llama-bench` across:
    * CPU-only (`-ngl 0`, sweeping `-t 4, 6, 8, 10` on 2P+8E cores)
    * Vulkan iGPU (`-ngl 99 -fa 1` with `f16` and `q8_0` KV cache where supported)
    * Prompt sizes `pp512`, `pp4096`, `pp16384` (where feasible) + decode `tg128` at depth `0` and `4096`.
  * Validate a real **28-layer DUS LFM3 GGUF** (duplicating layers 8–11 `[sliding_attention, conv, full_attention, conv]` → 12–15) in upstream `llama.cpp` and benchmark 24L vs 28L decode/prefill head-to-head.
  * **Acceptance Criteria:** Record exact TTFT (ms) and decode (`tok/s`) across backends, quants, and 24L vs 28L in `results/phase1_baseline.md`; lock in the winning backend and shortlist quantizations.

### Phase 2: Runtime Guardrails (`llama-server` + `Cortheon` + `pi` Eval)
**Goal:** Wire up the deterministic local agent loop, verify direct vs proxied behavior, and establish un-tuned task baselines.

* **Task 2.1 — Deterministic `llama-server` (`runtime/start_server.sh`)**
  * Serve on `:8080` with `--ctx-size 16384`, `-fa 1 -ctk q8_0 -ctv q8_0`, `temperature=0.1`, `top_k=50`, `repeat_penalty=1.1`, `n_predict=2048` (avoiding 1024-token truncation of valid `edit`/`write` calls).
  * Explicitly configure thinking toggle (`--reasoning-budget 0` / `enable_thinking=false` vs short-think mode) because `LFM3-1.7B` enables `<think>` by default.
* **Task 2.2 — Cortheon Proxy (`runtime/start_cortheon.sh`)**
  * Install `ashhart/Cortheon` and verify exact CLI flags/config schema against upstream before writing config.
  * Point `:18652` -> `:8080`, enable `bwrap` sandbox and trajectory/DPO logging.
* **Task 2.3 — Local Eval Harness (`eval/run_eval.py`)**
  * Build 15–20 fast, deterministic local repo tasks (`read`, `bash`, `edit`, `write`) run via `pi` non-interactive JSON mode, paired with `gbench` (`--golden-only`, `gorilla_apibench`, `t_eval`).
  * Run **both** `pi -> :8080` (direct) and `pi -> :18652` (Cortheon) to isolate raw model accuracy vs Cortheon overhead/rescue lift.
  * Track: Pass Rate (%), Avg Tool Calls, Avg Output Tokens, Wall-Clock Time/Task, and Hang/Rescue Rate (%).

### Phase 3: Qualia 50 GPU-Hour Fine-Tuning & DUS Experiment
**Goal:** Run gated SFT + RL adaptation for `pi` tool schemas without breaking vLLM or upstream `llama.cpp` compatibility.

* **Task 3.1 — Standard 28-Layer DUS Builder (`qualia/make_dus_lfm3.py`)**
  * Create a vanilla 28-layer `LFM3` HF checkpoint duplicating layers 8–11 (`[sliding_attention, conv, full_attention, conv]`) into 12–15, absorbing `alpha=0.5` damping into the duplicated block's projection weights (no custom `ReEntryBridge` tensors).
* **Task 3.2 — Gated Qualia Sweep (`qualia/train_sft_pi.py`, `qualia/train_grpo_pi.py`)**
  * Reuse curated native `pi` v3 traces and schemas from `harness-tuning` (`configs/harnesses/pi.yaml`) plus Cortheon rescue traces.
  * **Gate 1 — Stage A SFT (~6–8 GPU-h):** Compare **24L vanilla vs 28L DUS** and **zero-think vs concise-think** on `pi` eval before committing RL compute.
  * **Gate 2 — Stage B AsyncGRPO (~22–28 GPU-h):** Run TRL `AsyncGRPOTrainer` against unmodified `pi` + vLLM with balanced reward shaping (`+1.0` verified pass, mild penalty `-0.02` per redundant tool call/excess turn, explicit penalty for malformed tool JSON — avoiding harsh token penalties that induce premature exit).
* **Task 3.3 — Merge, Quantize & Multi-Quant Eval (`qualia/export_gguf.sh`)**
  * Merge LoRA → BF16 → GGUF (`Q8_0`, `Q6_K`, `Q4_K_M`), evaluate all three on `eval/run_eval.py` before downloading.

### Phase 4: Local Deployment & Closed-Loop Iteration
**Goal:** Deploy the Pareto-optimal GGUF onto the Metabox, verify real-world gains, and establish incremental refresh loops.

* **Task 4.1 — Swap In Tuned GGUF & Re-Benchmark**
  * Run identical `eval/run_eval.py` + `gbench` suite against Phase 2 baseline (Pass Rate, Wall-Clock Time/Task, Rescue Rate).
* **Task 4.2 — Continuous Distillation Loop**
  * Periodically export Cortheon rescue traces for incremental SFT/DPO refresh or new base model permutations.
