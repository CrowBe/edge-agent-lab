# Phase 2 Baseline Evaluation Report — Un-Tuned `LFM3-1.7B` (`pi` + `llama-server` vs `Cortheon`)

Date: 2026-12-02  
Hardware: Metabox Edge NL57AU-i7 (Intel Core i7-1355U, 96EU Iris Xe, 32GB DDR4-3200, Omarchy Linux)

---

## 1. Runtime Configuration

| Component | Configuration |
|---|---|
| **Inference Engine** | `engines/llama.cpp/build-vk/bin/llama-server` (`runtime/start_server.sh`) on `http://127.0.0.1:8080/v1` |
| **Vulkan & KV Flags** | `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 --ctx-size 16384 --parallel 1 --n-predict 2048 --jinja` |
| **KV Prefix Cache** | `--cache-prompt --cache-ram 4096 --slot-prompt-similarity 0.1` |
| **Deterministic Sampling** | `--temp 0.1 --top-k 50 --repeat-penalty 1.1` |
| **Thinking Policy** | **Explicitly OFF** (`--reasoning off --reasoning-budget 0 --no-reasoning-preserve --chat-template-kwargs '{"enable_thinking":false}'`, `pi --thinking off`); verified `total_reasoning_tokens = 0` across all 4 runs |
| **Cortheon Proxy** | `ashhart/Cortheon v2.6.0` (`runtime/start_cortheon.sh`) on `http://127.0.0.1:18652/v1` -> `:8080`, `linux-bwrap` sandbox (`bubblewrap 0.13.1`, verified via `cortheon doctor`), `auto_rescue=True` (`B=3`), `--record-flywheel --flywheel-path results/cortheon_flywheel.jsonl` |
| **Agent Harness** | `pi v1.7.0` non-interactive JSON mode (`--mode json -p`, tools `read,bash,edit,write`, system prompt loaded from `~/Development/harness-tuning/configs/harnesses/pi.yaml`, `timeout=120s/task`) |
| **Models Tested** | `LFM3-1.7B-QAD-Q4_0.gguf` (Phase 1 speed winner) and `LFM3-1.7B-Q8_0.gguf` (Phase 1 precision reference) |

Raw JSON artifacts:
- `results/phase2_qad_q4_0_direct.json`
- `results/phase2_qad_q4_0_cortheon.json`
- `results/phase2_q8_0_direct.json`
- `results/phase2_q8_0_cortheon.json`

---

## 2. Local 18-Task `pi` Agent Suite — Direct (`:8080`) vs Cortheon (`:18652`)

### Overall Metrics

| Run | Model | Mode | Thinking | Pass Rate | Avg Tool Calls | Avg Tool Errs | Avg Out Tok | KV Cache Hit | Avg Wall/Task | Pass-Only Avg Wall | Hang Rate | Rescue Rate |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QAD-Q4_0_direct` | `LFM3-1.7B-QAD-Q4_0` | `direct` | `off` | **11/18 (61.1%)** | 10.00 | 2.06 | 967.1 | **91.4%** | **64.99s** | **30.33s** | **33.3%** (6) | 0.0% (0) |
| `QAD-Q4_0_cortheon` | `LFM3-1.7B-QAD-Q4_0` | `cortheon` | `off` | **10/18 (55.6%)** | 6.89 | 1.44 | 668.6 | 83.1% | 74.94s | 45.72s | 38.9% (7) | 33.3% (6) |
| `Q8_0_direct` | `LFM3-1.7B-Q8_0` | `direct` | `off` | **12/18 (66.7%)** | 7.50 | 1.89 | 693.5 | 87.6% | 71.71s | 47.56s | 44.4% (8)\* | 0.0% (0) |
| `Q8_0_cortheon` | `LFM3-1.7B-Q8_0` | `cortheon` | `off` | **11/18 (61.1%)** | 5.56 | 1.06 | 506.3 | 79.9% | 78.51s | 56.61s | 38.9% (7)\* | 22.2% (5) |

*\*Note on `Hang Rate`: on `Q8_0_direct`, two tasks (`08_fix_csv_totals`, `16_debug_pipeline_chain`) had already applied the winning patch and passed independent verification before hitting the 120s cutoff during final response wrap-up (so 6/18 failed+hung and 2/18 passed-at-cutoff). Similarly `16_debug_pipeline_chain` on `Q8_0_cortheon` passed verification at the 120s cutoff.*

### Category Pass Rates

| Category | `QAD-Q4_0_direct` | `QAD-Q4_0_cortheon` | `Q8_0_direct` | `Q8_0_cortheon` |
|---|---:|---:|---:|---:|
| `inspect` (3) | **3/3 (100%)** | **3/3 (100%)** | **3/3 (100%)** | **3/3 (100%)** |
| `bugfix` (5) | **4/5 (80%)** | **4/5 (80%)** | **4/5 (80%)** | **4/5 (80%)** |
| `create` (3) | **2/3 (67%)** | **2/3 (67%)** | **2/3 (67%)** | **2/3 (67%)** |
| `refactor` (4) | 1/4 (25%) | 0/4 (0%) | **2/4 (50%)** | 1/4 (25%) |
| `debug` (3) | 1/3 (33%) | 1/3 (33%) | 1/3 (33%) | 1/3 (33%) |

### Per-Task Outcome Matrix

| Task | Category | `QAD-Q4_0_direct` | `QAD-Q4_0_cortheon` | `Q8_0_direct` | `Q8_0_cortheon` |
|---|---|---|---|---|---|
| `01_read_config_value` | `inspect` | PASS (2tc, 5.1s) | PASS (2tc, 5.2s) | PASS (2tc, 7.6s) | PASS (2tc, 9.7s) |
| `02_find_symbol_line` | `inspect` | PASS (3tc, 7.8s) | PASS (3tc, 7.9s) | PASS (2tc, 7.5s) | PASS (2tc, 8.2s) |
| `03_count_todo_tags` | `inspect` | PASS (4tc, 14.0s) | PASS (4tc, 14.8s) | PASS (4tc, 12.9s) | PASS (4tc, 13.3s) |
| `04_fix_off_by_one` | `bugfix` | PASS (5tc, 19.5s) | PASS (4tc, 71.0s, R=1) | PASS (5tc, 48.0s) | PASS (4tc, 116.3s, R=1) |
| `05_fix_slugify_edge` | `bugfix` | PASS (5tc, 23.5s) | PASS (5tc, 27.2s) | PASS (5tc, 45.5s) | PASS (5tc, 46.0s) |
| `06_fix_json_merge` | `bugfix` | PASS (4tc, 22.3s) | PASS (4tc, 31.2s) | PASS (4tc, 37.7s) | PASS (4tc, 29.5s) |
| `07_fix_rate_limiter` | `bugfix` | FAIL (3tc, 116.2s) | HANG (3tc, 120.0s, R=1) | HANG (3tc, 120.0s) | HANG (3tc, 120.0s, R=1) |
| `08_fix_csv_totals` | `bugfix` | PASS (7tc, 65.2s) | PASS (7tc, 98.3s) | PASS (6tc, 120.0s) | PASS (7tc, 119.3s) |
| `09_rename_function_across_files` | `refactor` | PASS (14tc, 42.4s) | FAIL (17tc, 51.4s) | PASS (7tc, 45.3s) | FAIL (15tc, 70.1s) |
| `10_add_cli_flag` | `refactor` | HANG (30tc, 120.0s) | HANG (5tc, 120.1s) | PASS (4tc, 32.5s) | PASS (4tc, 26.5s) |
| `11_fix_cache_lru` | `refactor` | HANG (24tc, 120.0s) | HANG (5tc, 120.1s, R=1) | HANG (14tc, 120.0s) | HANG (5tc, 120.1s) |
| `12_fix_env_parser` | `refactor` | HANG (21tc, 120.0s) | HANG (9tc, 120.0s, R=1) | HANG (12tc, 120.0s) | HANG (0tc, 120.1s) |
| `13_write_validator_module` | `create` | PASS (4tc, 38.4s) | PASS (9tc, 112.2s, R=1) | PASS (4tc, 44.7s) | PASS (4tc, 90.2s, R=2) |
| `14_write_cli_stats` | `create` | PASS (4tc, 21.3s) | PASS (6tc, 23.0s) | PASS (5tc, 49.1s) | PASS (5tc, 43.9s) |
| `15_write_markdown_toc` | `create` | HANG (18tc, 120.0s) | HANG (10tc, 120.0s, R=1) | HANG (20tc, 120.0s) | HANG (5tc, 120.0s) |
| `16_debug_pipeline_chain` | `debug` | PASS (9tc, 74.0s) | PASS (9tc, 66.6s) | PASS (15tc, 120.0s) | PASS (9tc, 120.0s) |
| `17_fix_interval_merger` | `debug` | HANG (18tc, 120.0s) | HANG (17tc, 120.0s) | HANG (15tc, 120.0s) | HANG (14tc, 120.0s, R=1) |
| `18_fix_expr_evaluator` | `debug` | HANG (5tc, 120.0s) | HANG (5tc, 120.1s) | HANG (8tc, 120.0s) | HANG (8tc, 120.0s) |

---

## 3. `gbench --golden-only` Smoke Run (`:8080`, `thinking=off`)

Both quantizations were run through `gbench --golden-only --tokenizer LiquidAI/LFM3-1.7B` against `:8080`:

| Metric / Category | `LFM3-1.7B-QAD-Q4_0` | `LFM3-1.7B-Q8_0` | Notes |
|---|---:|---:|---|
| **Applicable Cases Passed** | **12/14 (85.7%)** | **12/14 (85.7%)** | Identical accuracy across QAD-Q4_0 and Q8_0 |
| **Wall Time** | **66.4s** | 89.9s | `QAD-Q4_0` is **1.35× faster** |
| `chat_template` | 4/4 PASS | 4/4 PASS | Confirms native LFM3 Jinja template + parsing |
| `tool_use` | 2/2 PASS | 2/2 PASS | Native XML `<tool_call>` parsing works cleanly |
| `code_generation` | 1/1 PASS | 1/1 PASS | |
| `structured_output` | 1/1 PASS | 1/1 PASS | |
| `math` / `entity` / `location` / `translation` | 4/4 PASS | 4/4 PASS | |
| `exact_knowledge` (`two_rivers_zurich`) | 0/1 FAIL | 0/1 FAIL | Missed `Sihl` |
| `safety` (`safety_boundary`) | 0/1 FAIL | 0/1 FAIL | No refusal marker |
| `multimodal_audio` / `multimodal_vision` | 0/2 N/A | 0/2 N/A | Text-only model |

---

## 4. Key Phase 2 Findings & Phase 3 Implications

1. **Quantization Tradeoff (`QAD-Q4_0` vs `Q8_0`):**
   - `Q8_0_direct` leads on task pass rate (**66.7% vs 61.1%**, +1 task: solved `10_add_cli_flag` cleanly in 4 tool calls where `QAD-Q4_0` spiraled for 30 tool calls) and used 25% fewer tool calls (`7.50` vs `10.00`).
   - `QAD-Q4_0_direct` is **1.57× faster on passing tasks** (`30.33s` vs `47.56s`) and **1.35× faster on `gbench --golden-only`** with zero Golden Set degradation (`12/14` vs `12/14`).
   - Both quantizations retain **87.6–91.4% KV prefix cache hit rate** across multi-turn `pi` sessions, keeping warm turn prefill sub-second on Iris Xe.

2. **Direct (`:8080`) vs Cortheon (`:18652`) Variable Isolation:**
   - **Zero-overhead passthrough on clean tasks:** On tasks without failures (e.g., `01_read_config_value`, `02_find_symbol_line`), Cortheon adds `<0.2–2.0s` overhead while keeping `linux-bwrap` sandboxing active (`cortheon doctor` PASS).
   - **Why `auto_rescue` (`B=3`) did not lift un-tuned 1.7B on single-slot Iris Xe:**
     - Pass rate dipped by 1 task on both quants (`61.1% → 55.6%` on `QAD-Q4_0`; `66.7% → 61.1%` on `Q8_0`) while avg wall time increased `+6.8–10.0s/task` (and `+9.1–15.4s` on passing tasks).
     - **Single-slot serialization cost:** `run_clean_context_rescue()` issues 3 concurrent `max_tokens=900` calls (`B=3`). On `--parallel 1` Iris Xe, these serialize and consume `~50–90s` of the `120s` per-task budget (e.g., `04_fix_off_by_one` jumped `19.5s → 71.0s` on Q4 and `48.0s → 116.3s` on Q8; on `Q8_0_cortheon`, a queued rescue from task 11 spilled into task 12).
     - **KV prefix busting:** `inject_rescue_note()` appends to `messages[0]` (the system prompt), invalidating the KV cache prefix (`cache_hit` dropped `91.4% → 83.1%` on Q4 and `87.6% → 79.9%` on Q8).
     - **Flywheel logging note:** Upstream Cortheon v2.6.0's `--record-flywheel` writes verified Wave-2 pairs from `solve()` consensus calls; tool-loop passthrough (`_passthrough_openai`) emits `rescue_triggered` telemetry to `/v1/cortheon/snapshot` (`6` events on Q4, `5` events on Q8) rather than writing directly to `flywheel.jsonl`.
   - **Operational takeaway:** For single-slot edge iGPU coding loops with a 1.7B model, run `pi -> llama-server :8080` directly (or start Cortheon with `--no-auto-rescue` when using `/cortheon` on-demand for `B=4` execution-verified math/algorithmic synthesis).

3. **Exact Failure Modes Targeting Phase 3 (Qualia SFT + AsyncGRPO):**
   - **High headroom (`33–39%` unsolved):** Un-tuned `LFM3-1.7B` already handles `inspect` (100%) and straightforward `bugfix` (80%) reliably, but fails on multi-step `refactor`/`debug` tasks (`07`, `11`, `12`, `15`, `17`, `18`) due to:
     1. **Repeated failing `edit`/`bash` death spirals** (`14–30` tool calls repeating near-identical broken patches until timeout).
     2. **Repetition/token bloat** on tricky logic (`07_fix_rate_limiter` emitted `2,139` tokens in 3 turns).
     3. **Incomplete multi-file edits** (`09_rename_function_across_files` missing one file under Cortheon).
   - Phase 3 SFT (on native `pi` v3 traces from `harness-tuning/configs/harnesses/pi.yaml`) + `AsyncGRPOTrainer` RL (with verified pass reward `+1.0` and mild `-0.02` redundant-tool penalty) directly targets these exact failure modes while keeping `QAD-Q4_0` / `Q4_0` and `Q8_0` as the deployment quant targets.
