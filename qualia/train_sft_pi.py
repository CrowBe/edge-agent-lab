#!/usr/bin/env python3
"""Gate 1 SFT training script for LiquidAI/LFM3-1.7B (24L vanilla or 28L DUS) on `pi` traces.

Portable across Qualia, Colab A100/H100, and single/multi-GPU Linux nodes using
standard Hugging Face `transformers` + `peft` + `trl` (`SFTTrainer`).

Key LFM3-specific invariants enforced:
- Uses `trust_remote_code=True` so stock `Lfm3ForCausalLM` (24L or 28L DUS) loads natively.
- Targets all exact LFM3 linear projections when `--finetune-mode lora`:
  `q_proj, k_proj, v_proj, o_proj, gate_proj, in_proj, out_proj, w1, w2, w3`.
- Supports `--finetune-mode full` BF16 (1.7B weights are only ~3.4 GB, ideal for A100/H100).
- Enforces assistant-only loss masking (`assistant_only_loss=True`, matching LFM3's
  `{%- generation -%}...{%- endgeneration -%}` tags in `chat_template.jinja`) and
  explicit `preserve_thinking` / `enable_thinking` recording in `run_manifest.json`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

LFM3_LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "in_proj",
    "out_proj",
    "w1",
    "w2",
    "w3",
]


@dataclass(frozen=True)
class SFTConfigSpec:
    model: str
    train_jsonl: str
    val_jsonl: str | None
    output_dir: str
    thinking_mode: str
    finetune_mode: str
    max_seq_length: int
    epochs: float
    batch_size: int
    grad_accum: int
    learning_rate: float
    warmup_ratio: float
    weight_decay: float
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    lora_target_modules: tuple[str, ...]
    seed: int
    save_merged: bool
    packing: bool


def default_learning_rate(finetune_mode: str) -> float:
    return 1.5e-4 if finetune_mode == "lora" else 2.0e-5


def load_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        raw = raw.strip()
        if not raw:
            continue
        obj = json.loads(raw)
        if not isinstance(obj, dict) or not isinstance(obj.get("messages"), list):
            raise ValueError(f"{path}:{line_no}: expected JSON object with 'messages' list")
        rows.append(obj)
    if not rows:
        raise ValueError(f"{path}: dataset is empty")
    return rows


def validate_lfm3_dataset_rows(rows: list[dict[str, Any]], expected_thinking_mode: str) -> dict[str, Any]:
    """Validate LFM3 Jinja constraints (dict tool_call arguments, thinking mode alignment)."""
    total_assistant_turns = 0
    total_tool_calls = 0
    nonempty_think_turns = 0
    for idx, row in enumerate(rows, start=1):
        row_mode = row.get("thinking_mode")
        if row_mode and row_mode != expected_thinking_mode:
            raise ValueError(
                f"Row {idx} has thinking_mode={row_mode!r}, expected {expected_thinking_mode!r}. "
                "Do not mix thinking=off and thinking=concise datasets in one run."
            )
        for msg in row["messages"]:
            if msg.get("role") == "assistant":
                total_assistant_turns += 1
                if str(msg.get("reasoning_content") or "").strip():
                    nonempty_think_turns += 1
                for tc in msg.get("tool_calls") or []:
                    total_tool_calls += 1
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    args = fn.get("arguments")
                    if not isinstance(args, dict):
                        raise ValueError(
                            f"Row {idx}: tool_call arguments must be a dict for LFM3 chat_template.jinja, "
                            f"got {type(args).__name__}"
                        )
    if expected_thinking_mode == "off" and nonempty_think_turns > 0:
        raise ValueError(
            f"thinking_mode='off' dataset has {nonempty_think_turns} assistant turns with non-empty reasoning_content"
        )
    return {
        "rows": len(rows),
        "assistant_turns": total_assistant_turns,
        "tool_calls": total_tool_calls,
        "nonempty_think_turns": nonempty_think_turns,
    }


def build_spec(args: argparse.Namespace) -> SFTConfigSpec:
    lr = args.learning_rate if args.learning_rate is not None else default_learning_rate(args.finetune_mode)
    val_path = str(args.val_jsonl.expanduser().resolve()) if args.val_jsonl else None
    return SFTConfigSpec(
        model=args.model,
        train_jsonl=str(args.train_jsonl.expanduser().resolve()),
        val_jsonl=val_path,
        output_dir=str(args.output_dir.expanduser().resolve()),
        thinking_mode=args.thinking_mode,
        finetune_mode=args.finetune_mode,
        max_seq_length=args.max_seq_length,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        learning_rate=lr,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=tuple(args.lora_target_modules),
        seed=args.seed,
        save_merged=args.save_merged,
        packing=args.packing,
    )


def run_training(spec: SFTConfigSpec) -> None:
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    train_rows = load_jsonl_rows(Path(spec.train_jsonl))
    train_stats = validate_lfm3_dataset_rows(train_rows, spec.thinking_mode)
    val_rows = load_jsonl_rows(Path(spec.val_jsonl)) if spec.val_jsonl else None
    val_stats = validate_lfm3_dataset_rows(val_rows, spec.thinking_mode) if val_rows else None

    tokenizer = AutoTokenizer.from_pretrained(spec.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    preserve_thinking = spec.thinking_mode == "concise"
    enable_thinking = spec.thinking_mode == "concise"

    # Pre-verify LFM3 Jinja rendering + native {% generation %} token mask on sample 0
    sample = train_rows[0]
    encoded = tokenizer.apply_chat_template(
        sample["messages"],
        tools=sample.get("tools"),
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=True,
        add_generation_prompt=False,
        preserve_thinking=preserve_thinking,
        enable_thinking=enable_thinking,
    )
    mask = encoded.get("assistant_masks")
    if not mask or sum(mask) == 0 or sum(mask) == len(mask):
        raise RuntimeError(
            "LFM3 assistant_masks sanity check failed: expected partial assistant-only mask "
            f"(got sum={sum(mask) if mask else 0} / len={len(mask) if mask else 0})."
        )
    print(
        f"[mask-check] Sample 0 OK: {sum(mask)}/{len(mask)} tokens unmasked "
        f"({100.0 * sum(mask) / len(mask):.1f}%), thinking_mode={spec.thinking_mode}",
        flush=True,
    )

    def _to_trl_record(row: dict[str, Any]) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "messages": row["messages"],
            "chat_template_kwargs": {
                "preserve_thinking": preserve_thinking,
                "enable_thinking": enable_thinking,
            },
        }
        if row.get("tools"):
            rec["tools"] = row["tools"]
        return rec

    train_ds = Dataset.from_list([_to_trl_record(r) for r in train_rows])
    eval_ds = Dataset.from_list([_to_trl_record(r) for r in val_rows]) if val_rows else None

    bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16_ok else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        spec.model,
        torch_dtype=dtype,
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False

    peft_config = None
    if spec.finetune_mode == "lora":
        from peft import LoraConfig

        peft_config = LoraConfig(
            r=spec.lora_r,
            lora_alpha=spec.lora_alpha,
            lora_dropout=spec.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(spec.lora_target_modules),
        )

    out_dir = Path(spec.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "spec": asdict(spec),
        "train_stats": train_stats,
        "val_stats": val_stats,
        "torch_dtype": str(dtype),
        "preserve_thinking": preserve_thinking,
        "enable_thinking": enable_thinking,
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    sft_args = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=spec.epochs,
        per_device_train_batch_size=spec.batch_size,
        per_device_eval_batch_size=spec.batch_size,
        gradient_accumulation_steps=spec.grad_accum,
        learning_rate=spec.learning_rate,
        warmup_ratio=spec.warmup_ratio,
        weight_decay=spec.weight_decay,
        lr_scheduler_type="cosine",
        logging_steps=5,
        eval_strategy="steps" if eval_ds is not None else "no",
        eval_steps=50 if eval_ds is not None else None,
        save_strategy="epoch",
        save_total_limit=2,
        bf16=bf16_ok,
        fp16=not bf16_ok,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=spec.max_seq_length,
        assistant_only_loss=True,
        packing=spec.packing,
        seed=spec.seed,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()

    final_dir = out_dir / ("adapter" if spec.finetune_mode == "lora" else "final")
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"Saved trained checkpoint -> {final_dir}", flush=True)

    if spec.finetune_mode == "lora" and spec.save_merged:
        merged_dir = out_dir / "merged_bf16"
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(merged_dir))
        print(f"Saved merged BF16 HF checkpoint -> {merged_dir}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="LiquidAI/LFM3-1.7B", help="Base HF model ID or local 28L DUS directory")
    parser.add_argument("--train-jsonl", type=Path, required=True, help="Prepared pi train.jsonl")
    parser.add_argument("--val-jsonl", type=Path, default=None, help="Optional prepared pi val.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for checkpoints & manifest")
    parser.add_argument("--thinking-mode", choices=["off", "concise"], required=True, help="Explicit LFM3 thinking mode")
    parser.add_argument("--finetune-mode", choices=["lora", "full"], default="lora", help="LoRA or full-parameter BF16 SFT")
    parser.add_argument("--max-seq-length", type=int, default=8192)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=None, help="Default: 1.5e-4 (LoRA), 2e-5 (full)")
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-target-modules", nargs="+", default=LFM3_LORA_TARGET_MODULES)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--save-merged", action="store_true", help="Also merge LoRA weights into merged_bf16/")
    parser.add_argument("--packing", action="store_true", help="Enable sequence packing (off by default for clean masking)")
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset & print config without loading GPU")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    spec = build_spec(args)
    train_rows = load_jsonl_rows(Path(spec.train_jsonl))
    train_stats = validate_lfm3_dataset_rows(train_rows, spec.thinking_mode)
    val_stats = (
        validate_lfm3_dataset_rows(load_jsonl_rows(Path(spec.val_jsonl)), spec.thinking_mode)
        if spec.val_jsonl
        else None
    )
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "spec": asdict(spec),
                    "train_stats": train_stats,
                    "val_stats": val_stats,
                },
                indent=2,
            )
        )
        return 0
    run_training(spec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
