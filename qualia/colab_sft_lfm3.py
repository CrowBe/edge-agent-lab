#!/usr/bin/env python3
"""Self-contained Colab Gate 1 SFT & multi-quant GGUF export script for LiquidAI/LFM3-1.7B.

Designed to run directly via `colab run`:

  # 1. Free CPU preflight smoke test (0 GPU compute units):
  colab run --timeout 0 --env "HF_TOKEN=..." qualia/colab_sft_lfm3.py \\
      --smoke-only \\
      --dataset-repo CrowBe/lfm3-pi-sft-traces \\
      --thinking-mode concise \\
      --shape 24l \\
      --gguf-repo CrowBe/LFM3-1.7B-pi-gate1-GGUF

  # 2. Full A100 / L4 Gate 1 SFT + merge + BF16 -> Q8_0 / Q6_K / Q4_K_M / Q4_0 GGUF upload:
  colab run --gpu A100 --timeout 0 --env "HF_TOKEN=..." qualia/colab_sft_lfm3.py \\
      --dataset-repo CrowBe/lfm3-pi-sft-traces \\
      --thinking-mode concise \\
      --shape 24l \\
      --finetune-mode lora \\
      --gguf-repo CrowBe/LFM3-1.7B-pi-gate1-GGUF \\
      --run-name lfm3_24l_sft_concise_lora
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any

BASE_MODEL_ID = "LiquidAI/LFM3-1.7B"
LLAMA_TAG = "b13043"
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
REQUIRED_TEMPLATE_MARKERS = [
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<function=",
    "<parameter=",
    "<tool_response>",
    "</tool_response>",
]
LAYER_RE = re.compile(r"^(model\.layers\.)(\d+)(\..+)$")
DAMPED_NORM_SUFFIXES = (".post_operator_norm.weight", ".post_ffn_norm.weight")


def run_cmd(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"[cmd] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def ensure_dependencies(need_gguf: bool) -> None:
    """Install/upgrade required libraries cleanly on a fresh Colab VM."""
    pkgs = [
        "transformers>=5.12.1",
        "peft>=0.14.0",
        "accelerate>=1.3.0",
        "datasets>=3.2.0",
        "huggingface_hub>=0.28.0",
        "safetensors>=0.5.0",
        "sentencepiece",
        "protobuf",
    ]
    if need_gguf:
        pkgs.append("gguf>=0.19.0")

    need_install = False
    try:
        import transformers
        from packaging.version import Version

        if Version(transformers.__version__) < Version("5.12.1"):
            need_install = True
        import peft  # noqa: F401
        import datasets  # noqa: F401
        if need_gguf:
            import gguf  # noqa: F401
    except Exception:
        need_install = True

    if need_install:
        print(f"[setup] Installing packages: {', '.join(pkgs)}", flush=True)
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "--upgrade", *pkgs])
    else:
        import transformers

        print(f"[setup] Dependencies ready (transformers=={transformers.__version__})", flush=True)


def resolve_hf_token() -> str | None:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if token and token.strip():
        return token.strip()
    p = Path.home() / ".cache" / "huggingface" / "token"
    if p.is_file():
        val = p.read_text(encoding="utf-8").strip()
        if val:
            return val
    return None


def build_dus_hf_checkpoint(
    src_dir: Path,
    dst_dir: Path,
    *,
    loop_start: int = 8,
    loop_end: int = 12,
    alpha: float = 0.5,
) -> dict[str, Any]:
    """Build standard 28L DUS HF checkpoint in BF16 (exact parity with make_dus_lfm3.py)."""
    from safetensors.torch import load_file, save_file

    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") != "lfm3":
        raise ValueError(f"Expected lfm3 config, got {cfg.get('model_type')!r}")
    orig_layers = int(cfg["num_hidden_layers"])
    layer_types = list(cfg["layer_types"])
    if len(layer_types) != orig_layers:
        raise ValueError("layer_types length mismatch")

    mapping: list[tuple[int, bool]] = (
        [(i, False) for i in range(0, loop_start)]
        + [(i, True) for i in range(loop_start, loop_end)]
        + [(i, True) for i in range(loop_start, loop_end)]
        + [(i, False) for i in range(loop_end, orig_layers)]
    )
    by_src: dict[int, list[tuple[int, bool]]] = {i: [] for i in range(orig_layers)}
    for dst_idx, (src_idx, is_looped) in enumerate(mapping):
        by_src[src_idx].append((dst_idx, is_looped))

    new_cfg = dict(cfg)
    new_cfg["num_hidden_layers"] = len(mapping)
    new_cfg["layer_types"] = [layer_types[src_idx] for src_idx, _ in mapping]

    index_path = src_dir / "model.safetensors.index.json"
    if index_path.is_file():
        shard_files = sorted(set(json.loads(index_path.read_text(encoding="utf-8"))["weight_map"].values()))
        paths = [src_dir / s for s in shard_files]
    else:
        paths = [src_dir / "model.safetensors"]

    tensors = {}
    for p in paths:
        tensors.update(load_file(str(p)))

    new_tensors = {}
    damped = 0
    for name, tensor in tensors.items():
        m = LAYER_RE.match(name)
        if not m:
            new_tensors[name] = tensor.clone()
            continue
        prefix, raw_idx, suffix = m.group(1), int(m.group(2)), m.group(3)
        for dst_idx, is_looped in by_src[raw_idx]:
            dst_name = f"{prefix}{dst_idx}{suffix}"
            out = tensor.clone()
            if is_looped and alpha != 1.0 and suffix in DAMPED_NORM_SUFFIXES:
                orig_dtype = out.dtype
                out = (out.float() * float(alpha)).to(orig_dtype)
                damped += 1
            new_tensors[dst_name] = out

    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.name in ("config.json", "model.safetensors", "model.safetensors.index.json"):
            continue
        if item.is_file() and not item.name.endswith((".safetensors", ".bin", ".pt", ".gguf")):
            shutil.copy2(item, dst_dir / item.name)
    (dst_dir / "config.json").write_text(json.dumps(new_cfg, indent=2) + "\n", encoding="utf-8")
    save_file(new_tensors, str(dst_dir / "model.safetensors"), metadata={"format": "pt"})
    print(
        f"[dus] Built {orig_layers}L -> {len(mapping)}L DUS HF checkpoint at {dst_dir} "
        f"(damped={damped} sandwich-norm tensors, alpha={alpha})",
        flush=True,
    )
    return {"orig_layers": orig_layers, "new_layers": len(mapping), "damped_tensors": damped, "alpha": alpha}


def load_jsonl_from_hf(dataset_repo: str, thinking_mode: str, token: str | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from huggingface_hub import hf_hub_download

    train_path = Path(
        hf_hub_download(
            repo_id=dataset_repo,
            filename=f"{thinking_mode}/train.jsonl",
            repo_type="dataset",
            token=token,
        )
    )
    val_path = Path(
        hf_hub_download(
            repo_id=dataset_repo,
            filename=f"{thinking_mode}/val.jsonl",
            repo_type="dataset",
            token=token,
        )
    )
    train_rows = [json.loads(ln) for ln in train_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_rows = [json.loads(ln) for ln in val_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return train_rows, val_rows


def tokenize_and_mask_lfm3(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    *,
    thinking_mode: str,
    max_seq_length: int,
) -> tuple[list[dict[str, list[int]]], dict[str, Any]]:
    """Tokenize with LFM3's native `{% generation %}` mask and verify 0 leaked tool tokens."""
    preserve_thinking = thinking_mode == "concise"
    enable_thinking = thinking_mode == "concise"

    tokenized: list[dict[str, list[int]]] = []
    truncated_rows = 0
    dropped_zero_loss = 0
    total_tokens = 0
    unmasked_tokens = 0
    max_len_seen = 0

    for idx, row in enumerate(rows):
        encoded = tokenizer.apply_chat_template(
            row["messages"],
            tools=row.get("tools") or None,
            tokenize=True,
            return_dict=True,
            return_assistant_tokens_mask=True,
            add_generation_prompt=False,
            preserve_thinking=preserve_thinking,
            enable_thinking=enable_thinking,
        )
        input_ids: list[int] = list(encoded["input_ids"])
        mask: list[int] = list(encoded["assistant_masks"])
        if len(input_ids) != len(mask):
            raise RuntimeError(f"Row {idx}: input_ids len ({len(input_ids)}) != assistant_masks len ({len(mask)})")

        max_len_seen = max(max_len_seen, len(input_ids))
        if len(input_ids) > max_seq_length:
            truncated_rows += 1
            input_ids = input_ids[:max_seq_length]
            mask = mask[:max_seq_length]

        labels = [tok if m == 1 else -100 for tok, m in zip(input_ids, mask)]
        active = sum(1 for y in labels if y != -100)
        if active == 0:
            dropped_zero_loss += 1
            continue

        # Verify on first 5 rows that zero `<tool_response>` leaks into unmasked tokens
        if idx < 5:
            unmasked_text = tokenizer.decode([t for t, y in zip(input_ids, labels) if y != -100], skip_special_tokens=False)
            if "<tool_response>" in unmasked_text or "</tool_response>" in unmasked_text:
                raise RuntimeError(f"Row {idx}: <tool_response> leaked into unmasked assistant tokens!")
            if "<|im_start|>user\n" in unmasked_text or "<|im_start|>tool\n" in unmasked_text:
                raise RuntimeError(f"Row {idx}: non-assistant turn header leaked into unmasked tokens!")

        total_tokens += len(input_ids)
        unmasked_tokens += active
        tokenized.append(
            {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": labels,
            }
        )

    if not tokenized:
        raise RuntimeError("Zero valid tokenized examples produced!")

    stats = {
        "rows_in": len(rows),
        "rows_out": len(tokenized),
        "truncated_rows": truncated_rows,
        "dropped_zero_loss": dropped_zero_loss,
        "max_len_seen": max_len_seen,
        "avg_tokens": round(total_tokens / len(tokenized), 1),
        "unmasked_ratio_pct": round(100.0 * unmasked_tokens / max(1, total_tokens), 2),
    }
    return tokenized, stats


def export_multi_quant_ggufs(
    merged_hf_dir: Path,
    gguf_out_dir: Path,
    *,
    run_name: str,
    quants: list[str],
    llama_tag: str = LLAMA_TAG,
) -> list[Path]:
    """Convert merged BF16 HF dir -> BF16 GGUF -> quantized GGUFs using upstream llama.cpp."""
    work_llama = Path("/tmp/llama_cpp_export")
    repo_dir = work_llama / "src"
    bin_dir = work_llama / "bin"
    work_llama.mkdir(parents=True, exist_ok=True)

    if not (repo_dir / "convert_hf_to_gguf.py").is_file():
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
        run_cmd([
            "git", "clone", "--depth", "1", "--branch", llama_tag,
            "https://github.com/ggml-org/llama.cpp.git", str(repo_dir),
        ])

    quantize_bin = next(bin_dir.rglob("llama-quantize"), None) if bin_dir.exists() else None
    if quantize_bin is None:
        bin_dir.mkdir(parents=True, exist_ok=True)
        archive = work_llama / f"llama-{llama_tag}.tar.gz"
        url = f"https://github.com/ggml-org/llama.cpp/releases/download/{llama_tag}/llama-{llama_tag}-bin-ubuntu-x64.tar.gz"
        run_cmd(["curl", "-fLsS", "--retry", "3", "-o", str(archive), url])
        run_cmd(["tar", "-xf", str(archive), "-C", str(bin_dir)])
        archive.unlink(missing_ok=True)
        quantize_bin = next(bin_dir.rglob("llama-quantize"), None)
    if quantize_bin is None:
        raise RuntimeError("llama-quantize not found in upstream llama.cpp release archive")

    gguf_out_dir.mkdir(parents=True, exist_ok=True)
    bf16_gguf = gguf_out_dir / f"{run_name}-BF16.gguf"
    conv_env = dict(os.environ)
    gguf_py = str(repo_dir / "gguf-py")
    conv_env["PYTHONPATH"] = f"{gguf_py}:{conv_env.get('PYTHONPATH', '')}".rstrip(":")
    run_cmd([
        sys.executable,
        str(repo_dir / "convert_hf_to_gguf.py"),
        str(merged_hf_dir),
        "--outfile", str(bf16_gguf),
        "--outtype", "bf16",
    ], env=conv_env)

    q_env = dict(os.environ)
    lib_dir = str(quantize_bin.parent)
    q_env["LD_LIBRARY_PATH"] = f"{lib_dir}:{q_env.get('LD_LIBRARY_PATH', '')}".rstrip(":")

    exported: list[Path] = []
    for q in quants:
        q_path = gguf_out_dir / f"{run_name}-{q}.gguf"
        run_cmd([str(quantize_bin), str(bf16_gguf), str(q_path), q], env=q_env)
        exported.append(q_path)

    # Remove huge intermediate BF16 GGUF (~3.4 GB) to keep disk and upload clean
    bf16_gguf.unlink(missing_ok=True)
    return exported


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default=BASE_MODEL_ID)
    parser.add_argument("--dataset-repo", default="CrowBe/lfm3-pi-sft-traces")
    parser.add_argument("--thinking-mode", choices=["concise", "off"], default="concise")
    parser.add_argument("--shape", choices=["24l", "28l-dus"], default="24l")
    parser.add_argument("--dus-alpha", type=float, default=0.5)
    parser.add_argument("--finetune-mode", choices=["lora", "full"], default="lora")
    parser.add_argument("--run-name", default=None, help="Output artifact stem (default auto-generated)")
    parser.add_argument("--gguf-repo", required=True, help="Private HF model repo for exported GGUFs & summaries")
    parser.add_argument("--quants", nargs="+", default=["Q8_0", "Q6_K", "Q4_K_M", "Q4_0"])
    parser.add_argument("--max-seq-length", type=int, default=8192)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=None, help="Default: 1.5e-4 (lora) or 2e-5 (full)")
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--smoke-only", action="store_true", help="Zero-GPU CPU preflight verification only")
    parser.add_argument("--skip-gguf", action="store_true", help="Skip GGUF export & upload")
    parser.add_argument("--push-lora", action="store_true", help="Also upload PEFT LoRA adapter under adapters/<run_name>")
    return parser


def main() -> int:
    t0 = time.time()
    args = parse_args().parse_args()
    run_name = args.run_name or f"LFM3-1.7B-{args.shape}-pi-sft-{args.thinking_mode}-{args.finetune_mode}"
    lr = args.lr if args.lr is not None else (1.5e-4 if args.finetune_mode == "lora" else 2.0e-5)

    ensure_dependencies(need_gguf=not args.smoke_only and not args.skip_gguf)

    import torch
    from datasets import Dataset
    from huggingface_hub import HfApi, snapshot_download
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    token = resolve_hf_token()
    if not token:
        raise RuntimeError("HF_TOKEN is not set. Pass `--env HF_TOKEN=...` to `colab run`.")

    api = HfApi(token=token)
    who = api.whoami()
    print(f"[auth] HF user={who.get('name')} | run_name={run_name}", flush=True)

    # Verify AutoConfig + AutoTokenizer + chat_template markers
    cfg = AutoConfig.from_pretrained(args.base_model, trust_remote_code=True, token=token)
    if getattr(cfg, "model_type", None) != "lfm3":
        raise RuntimeError(f"Expected model_type='lfm3', got {getattr(cfg, 'model_type', None)!r}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    chat_tpl = tokenizer.chat_template or ""
    missing = [m for m in REQUIRED_TEMPLATE_MARKERS if m not in chat_tpl]
    if missing:
        raise RuntimeError(f"LFM3 chat_template missing required markers: {missing}")
    print(
        f"[config] {args.base_model} model_type={cfg.model_type} layers={cfg.num_hidden_layers} "
        f"vocab={cfg.vocab_size} | chat_template OK ({len(chat_tpl)} chars)",
        flush=True,
    )

    # Load & mask dataset
    train_raw, val_raw = load_jsonl_from_hf(args.dataset_repo, args.thinking_mode, token)
    train_tok, train_stats = tokenize_and_mask_lfm3(
        train_raw, tokenizer, thinking_mode=args.thinking_mode, max_seq_length=args.max_seq_length
    )
    val_tok, val_stats = tokenize_and_mask_lfm3(
        val_raw, tokenizer, thinking_mode=args.thinking_mode, max_seq_length=args.max_seq_length
    )
    print(f"[dataset:{args.thinking_mode}] train={train_stats}", flush=True)
    print(f"[dataset:{args.thinking_mode}] val={val_stats}", flush=True)

    # Ensure target HF repo exists (private)
    api.create_repo(repo_id=args.gguf_repo, repo_type="model", private=True, exist_ok=True)
    print(f"[hf] Verified private target repo: {args.gguf_repo}", flush=True)

    if args.smoke_only:
        print(
            f"[SMOKE PASS] All preflight checks passed in {time.time() - t0:.1f}s "
            f"(0 GPU compute units spent). Ready for GPU training!",
            flush=True,
        )
        return 0

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available. Re-run with `colab run --gpu A100` (or `--gpu L4`).")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    bf16_ok = torch.cuda.is_bf16_supported()
    print(f"[gpu] {gpu_name} ({vram_gib:.1f} GiB VRAM, bf16={bf16_ok})", flush=True)

    work_dir = Path(f"/tmp/{run_name}")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Download base snapshot once (also preserves custom .py & chat_template.jinja for DUS & merge)
    base_snapshot = Path(
        snapshot_download(
            repo_id=args.base_model,
            token=token,
            allow_patterns=["*.json", "*.py", "*.jinja", "*.safetensors", "LICENSE"],
        )
    )

    dus_info = None
    model_load_dir = base_snapshot
    if args.shape == "28l-dus":
        dus_dir = work_dir / "dus_28l_hf"
        dus_info = build_dus_hf_checkpoint(base_snapshot, dus_dir, loop_start=8, loop_end=12, alpha=args.dus_alpha)
        model_load_dir = dus_dir

    dtype = torch.bfloat16 if bf16_ok else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        str(model_load_dir),
        dtype=dtype,
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False

    if args.finetune_mode == "lora":
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(LFM3_LORA_TARGET_MODULES),
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()
    else:
        total_p = sum(p.numel() for p in model.parameters())
        train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[model] Full-param BF16 SFT: trainable={train_p:,} / {total_p:,}", flush=True)

    train_ds = Dataset.from_list(train_tok)
    val_ds = Dataset.from_list(val_tok)

    train_out = work_dir / "trainer_out"
    ta_fields = getattr(TrainingArguments, "__dataclass_fields__", {})
    warmup_kw = (
        {"warmup_ratio": args.warmup_ratio}
        if "warmup_ratio" in ta_fields
        else {"warmup_steps": args.warmup_ratio}
    )
    train_args = TrainingArguments(
        output_dir=str(train_out),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=lr,
        **warmup_kw,
        weight_decay=0.01,
        max_grad_norm=1.0,
        lr_scheduler_type="cosine",
        optim="adafactor" if args.finetune_mode == "full" else "adamw_torch",
        bf16=bf16_ok,
        fp16=not bf16_ok,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="no",
        seed=args.seed,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            padding=True,
            label_pad_token_id=-100,
        ),
    )

    t_train = time.time()
    pre_eval = trainer.evaluate()
    print(f"[eval:pre] {pre_eval}", flush=True)
    train_result = trainer.train()
    post_eval = trainer.evaluate()
    train_s = round(time.time() - t_train, 1)
    print(
        f"[train] Done in {train_s / 60:.2f} min | train_loss={train_result.training_loss:.4f} | "
        f"eval_loss: {pre_eval.get('eval_loss'):.4f} -> {post_eval.get('eval_loss'):.4f}",
        flush=True,
    )

    # Save / merge BF16 HF checkpoint
    merged_dir = work_dir / "merged_bf16"
    adapter_dir = work_dir / "adapter"
    if args.finetune_mode == "lora":
        if args.push_lora:
            model.save_pretrained(str(adapter_dir))
            tokenizer.save_pretrained(str(adapter_dir))
            # Fix PEFT local cache path in adapter_config.json & remove auto-generated README.md
            acfg_path = adapter_dir / "adapter_config.json"
            if acfg_path.is_file():
                acfg = json.loads(acfg_path.read_text(encoding="utf-8"))
                acfg["base_model_name_or_path"] = args.base_model
                acfg_path.write_text(json.dumps(acfg, indent=2) + "\n", encoding="utf-8")
            (adapter_dir / "README.md").unlink(missing_ok=True)
        merged = model.merge_and_unload()
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        del merged
    else:
        model.save_pretrained(str(merged_dir), safe_serialization=True)

    tokenizer.save_pretrained(str(merged_dir))
    # Preserve LFM3 custom code & chat_template.jinja for upstream convert_hf_to_gguf.py
    for fname in ("configuration_lfm3.py", "modeling_lfm3.py", "lfm3_conv.py", "chat_template.jinja"):
        src_f = base_snapshot / fname
        if src_f.is_file():
            shutil.copy2(src_f, merged_dir / fname)

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()

    exported_files: list[str] = []
    if not args.skip_gguf:
        gguf_dir = work_dir / "ggufs"
        paths = export_multi_quant_ggufs(
            merged_dir,
            gguf_dir,
            run_name=run_name,
            quants=args.quants,
        )
        for p in paths:
            size_mb = p.stat().st_size / (1024**2)
            print(f"[upload] Uploading {p.name} ({size_mb:.1f} MiB) -> {args.gguf_repo}", flush=True)
            api.upload_file(
                path_or_fileobj=str(p),
                path_in_repo=f"{run_name}/{p.name}",
                repo_id=args.gguf_repo,
                repo_type="model",
                commit_message=f"Add {run_name}/{p.name}",
            )
            exported_files.append(f"{run_name}/{p.name}")

    if args.finetune_mode == "lora" and args.push_lora and adapter_dir.is_dir():
        api.upload_folder(
            folder_path=str(adapter_dir),
            path_in_repo=f"adapters/{run_name}",
            repo_id=args.gguf_repo,
            repo_type="model",
            ignore_patterns=["README.md"],
            commit_message=f"Upload LoRA adapter for {run_name}",
        )

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "base_model": args.base_model,
        "shape": args.shape,
        "dus_info": dus_info,
        "thinking_mode": args.thinking_mode,
        "finetune_mode": args.finetune_mode,
        "gpu": gpu_name,
        "vram_gib": round(vram_gib, 1),
        "hyperparameters": {
            "max_seq_length": args.max_seq_length,
            "epochs": args.epochs,
            "max_steps": args.max_steps,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "lr": lr,
            "lora_r": args.lora_r if args.finetune_mode == "lora" else None,
            "lora_alpha": args.lora_alpha if args.finetune_mode == "lora" else None,
            "target_modules": LFM3_LORA_TARGET_MODULES if args.finetune_mode == "lora" else None,
            "seed": args.seed,
        },
        "train_stats": train_stats,
        "val_stats": val_stats,
        "metrics": {
            "pre_eval_loss": float(pre_eval.get("eval_loss", 0.0)),
            "train_loss": float(train_result.training_loss),
            "post_eval_loss": float(post_eval.get("eval_loss", 0.0)),
            "train_wall_s": train_s,
            "total_wall_s": round(time.time() - t0, 1),
        },
        "exported_ggufs": exported_files,
    }
    summary_path = work_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    api.upload_file(
        path_or_fileobj=str(summary_path),
        path_in_repo=f"{run_name}/training_summary.json",
        repo_id=args.gguf_repo,
        repo_type="model",
        commit_message=f"Add {run_name}/training_summary.json",
    )
    print(f"[DONE] {run_name} complete in {(time.time() - t0) / 60:.2f} min!\n{json.dumps(summary['metrics'], indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
