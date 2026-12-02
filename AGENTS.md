# Edge Agent Lab — Agent Instructions

This repository is a model-agnostic workbench for benchmarking, tuning, and deploying local low-latency coding agents (`llama.cpp` + `pi` + `Cortheon` + cloud SFT/RL via Qualia) on constrained edge machines.

## Operating Guardrails
1. **Model & Engine Compatibility First:** Never introduce custom PyTorch modules (such as inter-layer bridge MLPs) into a training pipeline unless both `vLLM` (rollouts) and upstream `llama.cpp` (`convert_hf_to_gguf.py` + graph builder) can load the exported weights natively.
2. **Isolate Variables in Benchmarks:**
   - Always benchmark `pi -> llama-server` directly before adding `Cortheon` in front.
   - Always test a vanilla baseline architecture alongside any Depth-Up-Scaled (DUS) or looped variant before spending RL compute.
   - Always benchmark multiple quantizations (`Q4_K_M`, `Q6_K`, `Q8_0`) for both throughput and task pass rate.
3. **Explicit Thinking Control:** Models with default `<think>` modes (such as `LFM3-1.7B`) must explicitly pass `--reasoning-budget 0` / `enable_thinking=false` (or a recorded concise budget) in every benchmark and eval run so results are reproducible.
4. **Keep Large Artifacts Out of Git:** Never commit `engines/`, `models/`, `*.gguf`, `*.safetensors`, or `.env`. Keep `results/` lightweight (markdown tables, CSV/JSON summaries).
5. **Reuse Existing Assets:** Canonical `pi` v3 tool schemas and curated `harness-hub` trace manifests live in `~/Development/harness-tuning/configs/harnesses/pi.yaml`.
