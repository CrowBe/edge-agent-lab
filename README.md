> **Moved:** This repository has been consolidated into **[CrowBe/applied-ai](https://github.com/CrowBe/applied-ai)** (`experiments/edge-agent-lab/`, `evals/daytona/`, and `results/edge-agent-lab/`). Live benchmarks: [evals.smartlikeacrow.com](https://evals.smartlikeacrow.com).

# Edge Agent Lab

Workbench for building, benchmarking, and tuning ultra-low-latency local agentic coding stacks on edge hardware (starting with Metabox Edge NL57AU-i7 / Intel Core i7-1355U / 96EU Iris Xe / 32GB DDR4-3200 / Omarchy Linux).

See [PLAN.md](./PLAN.md) for the phased execution blueprint and [AGENTS.md](./AGENTS.md) for repository guardrails.

The experimental GRPO runner is **disabled for training**: its prototype scores
independent pi rollouts rather than the completions being optimized. Its dry run
lists the RFT task candidates; two near-duplicates of held-out tasks are excluded,
and the rest still need semantic overlap and verifier review before collection.
Do not run agent-generated shell commands on a shared host without isolation.
