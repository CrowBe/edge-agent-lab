#!/usr/bin/env python3
"""Experimental Gate 2 GRPO utilities for LiquidAI/LFM3-1.7B and `pi`.

Training is disabled: the prototype scores a separate pi rollout instead of
the completion being optimized. It must not be used for on-policy GRPO until
the sampled trajectories, rewards, and policy updates are correctly connected.
The task selection and reward utilities remain available for preparation.

- `+1.00`: independent workspace verifier passes
- `-0.02`: per redundant tool call (repeated identical call or tool error), capped at `-0.30`
- `-0.15`: malformed `<tool_call>` / tool JSON syntax
- `-0.10`: thinking-budget violation (non-empty `<think>` in `off` mode, or `> max_think_chars` in `concise` mode)
- `-0.20`: rollout timeout / hang

No harsh total-token penalties are applied so the policy never learns premature exit.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.process_guard import DEFAULT_PI_MEMORY_MB, run_guarded
from eval.run_eval import parse_pi_jsonl, resolve_pi_system_prompt, write_pi_agent_config
from eval.tasks.suite import EvalTask, setup_task_workspace, verify_task_workspace
from qualia.rft_tasks import RFT_TASKS
from qualia.train_sft_pi import LFM3_LORA_TARGET_MODULES

THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
HELD_OUT_NEAR_DUPLICATES = frozenset({
    "rft_25_rename_symbol_3files",
    "rft_26_cli_reverse_unique",
})


@dataclass(frozen=True)
class RewardConfig:
    pass_reward: float = 1.0
    redundant_call_penalty: float = 0.02
    max_redundant_penalty: float = 0.30
    malformed_tool_penalty: float = 0.15
    think_violation_penalty: float = 0.10
    timeout_penalty: float = 0.20
    thinking_mode: str = "concise"
    max_think_chars: int = 1024


@dataclass(frozen=True)
class TrajectoryMetrics:
    passed: bool
    timed_out: bool
    tool_calls: int
    tool_errors: int
    duplicate_tool_calls: int
    malformed_tool_syntax: bool
    max_think_chars_observed: int
    any_nonempty_think: bool


@dataclass(frozen=True)
class RewardBreakdown:
    total: float
    pass_term: float
    redundant_penalty: float
    malformed_penalty: float
    think_penalty: float
    timeout_penalty: float


def inspect_assistant_text(raw_text: str) -> tuple[bool, int, bool]:
    """Return `(malformed_tool_syntax, max_think_chars, any_nonempty_think)`."""
    text = raw_text or ""
    open_tc = text.count("<tool_call>")
    close_tc = text.count("</tool_call>")
    open_fn = text.count("<function=")
    close_fn = text.count("</function>")
    malformed = (open_tc != close_tc) or (open_fn != close_fn)

    max_len = 0
    any_nonempty = False
    for match in THINK_BLOCK_RE.finditer(text):
        inner = match.group(1).strip()
        if inner:
            any_nonempty = True
            max_len = max(max_len, len(inner))

    # Also treat unclosed <think> tag as a malformed/runaway thinking violation
    if text.count("<think>") != text.count("</think>"):
        any_nonempty = True
        max_len = max(max_len, len(text))

    return malformed, max_len, any_nonempty


def count_duplicate_tool_calls_from_pi_jsonl(stdout_text: str) -> tuple[int, bool, int, bool]:
    """Scan `pi --mode json` event stream for duplicate tool calls, malformed syntax, and think lengths."""
    seen_calls: set[str] = set()
    duplicates = 0
    malformed = False
    max_think_chars = 0
    any_nonempty_think = False

    for line in (stdout_text or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") != "message_end":
            continue
        msg = ev.get("message") or {}
        if msg.get("role") != "assistant":
            continue
        for block in msg.get("content") or []:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "toolCall":
                name = str(block.get("name") or "")
                args = block.get("arguments")
                sig = f"{name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"
                if sig in seen_calls:
                    duplicates += 1
                else:
                    seen_calls.add(sig)
            elif btype == "thinking":
                thought = str(block.get("thinking") or block.get("text") or "").strip()
                if thought:
                    any_nonempty_think = True
                    max_think_chars = max(max_think_chars, len(thought))
            elif btype == "text":
                m_bad, m_len, m_nonempty = inspect_assistant_text(str(block.get("text") or ""))
                malformed = malformed or m_bad
                max_think_chars = max(max_think_chars, m_len)
                any_nonempty_think = any_nonempty_think or m_nonempty

    return duplicates, malformed, max_think_chars, any_nonempty_think


def compute_trajectory_reward(metrics: TrajectoryMetrics, cfg: RewardConfig) -> RewardBreakdown:
    """Compute balanced GRPO scalar reward from verified workspace + trajectory metrics."""
    pass_term = cfg.pass_reward if metrics.passed else 0.0
    redundant_events = max(0, metrics.duplicate_tool_calls) + max(0, metrics.tool_errors)
    redundant_pen = min(cfg.max_redundant_penalty, redundant_events * cfg.redundant_call_penalty)
    malformed_pen = cfg.malformed_tool_penalty if metrics.malformed_tool_syntax else 0.0

    think_violation = False
    if cfg.thinking_mode == "off" and metrics.any_nonempty_think:
        think_violation = True
    elif cfg.thinking_mode == "concise" and metrics.max_think_chars_observed > cfg.max_think_chars:
        think_violation = True
    think_pen = cfg.think_violation_penalty if think_violation else 0.0

    timeout_pen = cfg.timeout_penalty if metrics.timed_out else 0.0
    total = round(pass_term - redundant_pen - malformed_pen - think_pen - timeout_pen, 6)
    return RewardBreakdown(
        total=total,
        pass_term=round(pass_term, 6),
        redundant_penalty=round(redundant_pen, 6),
        malformed_penalty=round(malformed_pen, 6),
        think_penalty=round(think_pen, 6),
        timeout_penalty=round(timeout_pen, 6),
    )


def select_tasks(task_filters: list[str] | None) -> list[EvalTask]:
    eligible = [task for task in RFT_TASKS if task.task_id not in HELD_OUT_NEAR_DUPLICATES]
    if not task_filters:
        return eligible
    needles = [f.lower() for f in task_filters]
    selected = [
        t for t in eligible if any(n in t.task_id.lower() or n == t.category.lower() for n in needles)
    ]
    if not selected:
        raise ValueError(f"No tasks matched {task_filters}")
    return selected


def run_pi_rollout(
    task: EvalTask,
    *,
    endpoint: str,
    model_id: str,
    thinking_mode: str,
    system_prompt: str,
    ctx_size: int = 16384,
    max_tokens: int = 2048,
    timeout_s: float = 90.0,
    reward_cfg: RewardConfig | None = None,
) -> dict[str, Any]:
    """Execute one isolated multi-turn `pi` rollout against an OpenAI-compatible vLLM endpoint."""
    pi_bin = shutil.which("pi")
    if not pi_bin:
        raise RuntimeError("`pi` binary not found on PATH")

    pi_thinking = "off" if thinking_mode == "off" else "low"
    cfg = reward_cfg or RewardConfig(thinking_mode=thinking_mode)

    with tempfile.TemporaryDirectory(prefix=f"grpo_pi_{task.task_id}_") as td:
        root = Path(td)
        agent_dir = root / "agent"
        ws = root / "ws"
        agent_dir.mkdir(parents=True, exist_ok=True)
        ws.mkdir(parents=True, exist_ok=True)

        write_pi_agent_config(
            agent_dir=agent_dir,
            provider_name="grpo-vllm",
            endpoint=endpoint,
            model_id=model_id,
            context_window=ctx_size,
            max_tokens=max_tokens,
            reasoning=(thinking_mode != "off"),
        )
        setup_task_workspace(task, ws)

        cmd = [
            pi_bin,
            "--agent-dir", str(agent_dir),
            "--model", f"grpo-vllm/{model_id}",
            "--thinking", pi_thinking,
            "--system-prompt", system_prompt,
            "--no-session",
            "--no-extensions",
            "--no-mcp",
            "--no-skills",
            "--no-prompt-templates",
            "--no-themes",
            "--no-context-files",
            "--offline",
            "--tools", "read,bash,edit,write",
            "--mode", "json",
            "-p", task.prompt,
        ]
        with tempfile.TemporaryDirectory(prefix=f"grpo_tmp_{task.task_id}_") as task_tmp:
            proc = run_guarded(
                cmd,
                cwd=ws,
                timeout=timeout_s,
                env={**os.environ, "PI_OFFLINE": "1", "TMPDIR": task_tmp},
                label=f"grpo-{task.task_id}",
                memory_max_mb=DEFAULT_PI_MEMORY_MB,
                tasks_max=128,
                max_output_bytes=16 * 1024 * 1024,
            )
        timed_out = proc.timed_out
        stdout_text = proc.stdout

        parsed = parse_pi_jsonl(stdout_text)
        dups, malformed, max_think, any_think = count_duplicate_tool_calls_from_pi_jsonl(stdout_text)
        passed, verify_detail = verify_task_workspace(task, ws)

    metrics = TrajectoryMetrics(
        passed=passed,
        timed_out=timed_out,
        tool_calls=parsed["tool_calls"],
        tool_errors=parsed["tool_errors"],
        duplicate_tool_calls=dups,
        malformed_tool_syntax=malformed,
        max_think_chars_observed=max_think,
        any_nonempty_think=any_think,
    )
    breakdown = compute_trajectory_reward(metrics, cfg)
    return {
        "task_id": task.task_id,
        "passed": passed,
        "verify_detail": verify_detail,
        "metrics": asdict(metrics),
        "reward": asdict(breakdown),
    }


def run_grpo_training(args: argparse.Namespace) -> None:
    raise RuntimeError(
        "GRPO training is disabled: rewards currently come from independent pi rollouts, "
        "not the sampled completions being optimized. Implement and validate on-policy "
        "trajectory collection and policy synchronization before training."
    )


def _unsafe_grpo_prototype(args: argparse.Namespace) -> None:
    """Unusable prototype retained as reference; do not call for training."""
    raise RuntimeError("The GRPO prototype assigns rewards to unrelated completions and is disabled.")

    import torch
    import trl
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    trainer_cls = getattr(trl, "AsyncGRPOTrainer", None) or trl.GRPOTrainer
    config_cls = getattr(trl, "AsyncGRPOConfig", None) or trl.GRPOConfig
    print(f"[grpo] Using TRL trainer={trainer_cls.__name__} config={config_cls.__name__}", flush=True)

    tasks = select_tasks(args.tasks)
    system_prompt, prompt_source = resolve_pi_system_prompt(args.harness_yaml, None)
    task_by_id = {t.task_id: t for t in tasks}
    reward_cfg = RewardConfig(
        thinking_mode=args.thinking_mode,
        max_think_chars=args.max_think_chars,
        redundant_call_penalty=args.redundant_penalty,
    )

    rows = [
        {
            "task_id": t.task_id,
            "prompt": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": t.prompt},
            ],
        }
        for _ in range(args.dataset_repeats)
        for t in tasks
    ]
    dataset = Dataset.from_list(rows)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16_ok else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        trust_remote_code=True,
        attn_implementation="sdpa",
    )

    peft_config = None
    if args.finetune_mode == "lora":
        from peft import LoraConfig

        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(args.lora_target_modules),
        )

    def pi_verified_reward(completions: list[Any], task_id: list[str], **kwargs: Any) -> list[float]:
        scores: list[float] = []
        for comp, tid in zip(completions, task_id):
            text = comp if isinstance(comp, str) else json.dumps(comp, ensure_ascii=False)
            if args.vllm_endpoint:
                outcome = run_pi_rollout(
                    task_by_id[tid],
                    endpoint=args.vllm_endpoint,
                    model_id=args.vllm_model_id or args.model,
                    thinking_mode=args.thinking_mode,
                    system_prompt=system_prompt,
                    timeout_s=args.rollout_timeout,
                    reward_cfg=reward_cfg,
                )
                scores.append(float(outcome["reward"]["total"]))
            else:
                # Fallback syntax/thinking-discipline reward when running single-turn GRPO smoke checks
                malformed, max_th, any_th = inspect_assistant_text(text)
                metrics = TrajectoryMetrics(
                    passed=False,
                    timed_out=False,
                    tool_calls=text.count("<tool_call>"),
                    tool_errors=0,
                    duplicate_tool_calls=0,
                    malformed_tool_syntax=malformed,
                    max_think_chars_observed=max_th,
                    any_nonempty_think=any_th,
                )
                scores.append(compute_trajectory_reward(metrics, reward_cfg).total)
        return scores

    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "trainer": trainer_cls.__name__,
        "thinking_mode": args.thinking_mode,
        "finetune_mode": args.finetune_mode,
        "tasks": [t.task_id for t in tasks],
        "prompt_source": prompt_source,
        "reward_config": asdict(reward_cfg),
        "vllm_endpoint": args.vllm_endpoint,
    }
    (out_dir / "grpo_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    grpo_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir),
        "learning_rate": args.learning_rate,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "num_generations": args.num_generations,
        "max_completion_length": args.max_completion_length,
        "num_train_epochs": args.epochs,
        "bf16": bf16_ok,
        "logging_steps": 1,
        "save_steps": args.save_steps,
        "seed": args.seed,
        "report_to": "none",
    }
    if args.vllm_endpoint and "use_vllm" in getattr(config_cls, "__dataclass_fields__", {}):
        grpo_kwargs["use_vllm"] = True

    grpo_args = config_cls(**grpo_kwargs)
    trainer = trainer_cls(
        model=model,
        reward_funcs=[pi_verified_reward],
        args=grpo_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()

    final_dir = out_dir / ("adapter" if args.finetune_mode == "lora" else "final")
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"Saved GRPO checkpoint -> {final_dir}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Base model (local HF dir or HF repo ID)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for GRPO checkpoints")
    parser.add_argument("--thinking-mode", choices=["off", "concise"], default="concise")
    parser.add_argument("--max-think-chars", type=int, default=1024, help="Concise <think> budget (~256 tokens)")
    parser.add_argument("--redundant-penalty", type=float, default=0.02, help="Per redundant/failing tool call penalty")
    parser.add_argument("--finetune-mode", choices=["lora", "full"], default="lora")
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-target-modules", nargs="+", default=LFM3_LORA_TARGET_MODULES)
    parser.add_argument("--tasks", nargs="*", default=None, help="Optional subset of RFT task IDs or categories")
    parser.add_argument("--dataset-repeats", type=int, default=4, help="Number of passes over task bank per epoch")
    parser.add_argument("--harness-yaml", type=Path, default=None, help="Optional pi.yaml system prompt override")
    parser.add_argument("--vllm-endpoint", default=None, help="OpenAI-compatible vLLM endpoint for multi-turn pi rollouts")
    parser.add_argument("--vllm-model-id", default=None, help="Served model ID on vLLM endpoint")
    parser.add_argument("--rollout-timeout", type=float, default=90.0)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--max-completion-length", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--dry-run", action="store_true", help="Print resolved tasks & reward config without GPU")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tasks = select_tasks(args.tasks)
    reward_cfg = RewardConfig(
        thinking_mode=args.thinking_mode,
        max_think_chars=args.max_think_chars,
        redundant_call_penalty=args.redundant_penalty,
    )
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "training_available": False,
                    "model": args.model,
                    "output_dir": str(args.output_dir.expanduser().resolve()),
                    "thinking_mode": args.thinking_mode,
                    "finetune_mode": args.finetune_mode,
                    "task_count": len(tasks),
                    "tasks": [t.task_id for t in tasks],
                    "reward_config": asdict(reward_cfg),
                    "vllm_endpoint": args.vllm_endpoint,
                },
                indent=2,
            )
        )
        return 0
    run_grpo_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
