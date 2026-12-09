#!/usr/bin/env python3
"""Prepare and renderer-validate `pi` SFT datasets for Inkling 2 on Fireworks AI.

Reuses the canonical `pi` v3 tool schemas, system prompt, trace parser, and curated
`harness-hub` sources from `~/Development/harness-tuning/configs/harnesses/pi.yaml`
and `qualia/prepare_pi_dataset.py`.

Every emitted row is validated end-to-end through Fireworks's official
`Inkling2Renderer` (`inkling2` for `concise`, `inkling2_disable_thinking` for `off`)
and the `thinkingmachines/Inkling-2-Mini` tokenizer so exact token counts, sequence
length bounds, and assistant-only loss masks are verified before launching a run.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fireworks_lab import INKLING2_RENDERERS, INKLING2_VARIANTS
from qualia.prepare_pi_dataset import (
    DEFAULT_HARNESS_YAML,
    SLASH_ONLY_RE,
    _iter_jsonl_trajectories,
    discover_input_files,
    distill_concise_thinking,
    load_pi_harness_config,
    parse_pi_session_records,
    write_jsonl,
)

DEFAULT_HT_RAW_PI_DIR = Path.home() / "Development/harness-tuning/data/raw/pi"


@dataclass(frozen=True)
class InklingFilterStats:
    raw_files: int = 0
    raw_records: int = 0
    kept: int = 0
    dropped_malformed: int = 0
    dropped_error_stop: int = 0
    dropped_slash_only: int = 0
    dropped_short: int = 0
    dropped_render_error: int = 0
    dropped_no_trainable_tokens: int = 0
    dropped_too_long: int = 0
    dropped_duplicate: int = 0
    total_tokens: int = 0
    total_trainable_tokens: int = 0
    min_tokens: int = 0
    median_tokens: int = 0
    p95_tokens: int = 0
    max_tokens: int = 0


def format_for_inkling2_fireworks(
    messages: list[dict[str, Any]],
    *,
    system_prompt: str,
    tools: list[dict[str, Any]],
    thinking_mode: str,
    max_think_chars: int = 900,
) -> dict[str, Any]:
    """Build a Fireworks Training API SFT JSONL row compatible with `Inkling2Renderer`."""
    if thinking_mode not in ("off", "concise"):
        raise ValueError(f"thinking_mode must be 'off' or 'concise', got {thinking_mode!r}")

    formatted: list[dict[str, Any]] = [{"role": "system", "content": system_prompt.strip()}]
    call_counter = 0
    id_to_name: dict[str, str] = {}

    for msg in messages:
        role = msg["role"]
        if role == "assistant":
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": str(msg.get("content") or ""),
            }
            if thinking_mode == "concise":
                concise = distill_concise_thinking(str(msg.get("reasoning_content") or ""), max_think_chars)
                if concise:
                    entry["reasoning_content"] = concise

            raw_tcs = msg.get("tool_calls") or []
            if raw_tcs:
                normalized_tcs: list[dict[str, Any]] = []
                for tc in raw_tcs:
                    call_counter += 1
                    tc_id = str(tc.get("id") or f"call_{call_counter}")
                    fn = tc.get("function", {})
                    fn_name = str(fn.get("name") or "")
                    fn_args = fn.get("arguments")
                    if not isinstance(fn_args, dict):
                        fn_args = {}
                    id_to_name[tc_id] = fn_name
                    normalized_tcs.append(
                        {
                            "id": tc_id,
                            "type": "function",
                            "function": {
                                "name": fn_name,
                                "arguments": fn_args,
                            },
                        }
                    )
                entry["tool_calls"] = normalized_tcs
            formatted.append(entry)
        elif role == "tool":
            tool_entry: dict[str, Any] = {
                "role": "tool",
                "content": str(msg.get("content") or ""),
            }
            tc_id = str(msg.get("tool_call_id") or "")
            if tc_id:
                tool_entry["tool_call_id"] = tc_id
            tname = str(msg.get("name") or id_to_name.get(tc_id, "")).strip()
            if tname:
                tool_entry["name"] = tname
            formatted.append(tool_entry)
        elif role == "user":
            formatted.append({"role": "user", "content": str(msg.get("content") or "")})

    return {
        "tools": tools,
        "messages": formatted,
    }


def validate_row_with_inkling2_renderer(
    row: dict[str, Any],
    *,
    renderer: Any,
    max_seq_len: int,
) -> tuple[bool, str | None, int, int]:
    """Validate one JSONL row using Fireworks's real `render_messages_to_datums`.

    Returns `(ok, drop_reason, total_tokens, trainable_tokens)`.
    """
    from training.renderer import TrainOnWhat
    from training.utils import render_messages_to_datums

    try:
        rendered = render_messages_to_datums(
            row["messages"],
            renderer=renderer,
            train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES,
            tools=row.get("tools"),
            reduction="mean",
        )
    except Exception as exc:  # noqa: BLE001 - capture any renderer/dataset schema issue
        return False, f"render_error:{type(exc).__name__}:{exc}", 0, 0

    rendered_list = rendered if isinstance(rendered, list) else [rendered]
    if not rendered_list:
        return False, "no_trainable_tokens", 0, 0

    total_tokens = max(len(item.token_ids) for item in rendered_list)
    trainable_tokens = sum(
        sum(1 for w in item.token_weights if float(w) > 0.0)
        for item in rendered_list
    )
    if total_tokens > max_seq_len:
        return False, "too_long", total_tokens, trainable_tokens
    if total_tokens < 2 or trainable_tokens <= 0:
        return False, "no_trainable_tokens", total_tokens, trainable_tokens
    return True, None, total_tokens, trainable_tokens


def _percentile(sorted_vals: list[int], pct: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, int(round((len(sorted_vals) - 1) * pct))))
    return sorted_vals[idx]


def prepare_inkling2_mode(
    files: list[Path],
    harness_cfg: dict[str, Any],
    *,
    thinking_mode: str,
    tokenizer: Any,
    max_think_chars: int,
    max_seq_len: int,
    val_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], InklingFilterStats, list[str]]:
    from training.renderer import get_renderer

    renderer_name = INKLING2_RENDERERS[thinking_mode]
    renderer = get_renderer(renderer_name, tokenizer)

    ds_cfg = harness_cfg.get("dataset", {})
    system_prompt = str(harness_cfg.get("system_prompt") or "")
    tools = list(harness_cfg.get("tools") or [])
    drop_error_stops = {str(s).lower() for s in (ds_cfg.get("drop_error_stop_reasons") or ["error", "aborted"])}
    max_tool_chars = int(ds_cfg.get("max_tool_response_chars", 12000))
    min_turns = int(ds_cfg.get("min_turns", 2))

    raw_records = 0
    dropped_malformed = 0
    dropped_error_stop = 0
    dropped_slash_only = 0
    dropped_short = 0
    dropped_render_error = 0
    dropped_no_trainable = 0
    dropped_too_long = 0
    dropped_duplicate = 0
    render_error_samples: list[str] = []

    seen_hashes: set[str] = set()
    kept_examples: list[dict[str, Any]] = []
    token_lengths: list[int] = []
    trainable_counts: list[int] = []

    for fpath in files:
        for source_id, recs in _iter_jsonl_trajectories(fpath):
            raw_records += 1
            msgs, drop_reason = parse_pi_session_records(
                recs,
                source=source_id,
                drop_error_stop_reasons=drop_error_stops,
                max_tool_response_chars=max_tool_chars,
            )
            if drop_reason == "malformed":
                dropped_malformed += 1
                continue
            if drop_reason == "error_stop":
                dropped_error_stop += 1
                continue
            if len(msgs) < min_turns or not any(m["role"] == "assistant" for m in msgs):
                dropped_short += 1
                continue

            user_texts = [str(m.get("content") or "").strip() for m in msgs if m["role"] == "user"]
            if user_texts and all(SLASH_ONLY_RE.match(t) for t in user_texts):
                dropped_slash_only += 1
                continue

            row = format_for_inkling2_fireworks(
                msgs,
                system_prompt=system_prompt,
                tools=tools,
                thinking_mode=thinking_mode,
                max_think_chars=max_think_chars,
            )

            digest = hashlib.sha256(
                json.dumps(row["messages"], sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            if digest in seen_hashes:
                dropped_duplicate += 1
                continue

            ok, val_reason, tok_len, trainable_toks = validate_row_with_inkling2_renderer(
                row,
                renderer=renderer,
                max_seq_len=max_seq_len,
            )
            if not ok:
                if val_reason == "too_long":
                    dropped_too_long += 1
                elif val_reason == "no_trainable_tokens":
                    dropped_no_trainable += 1
                else:
                    dropped_render_error += 1
                    if len(render_error_samples) < 5:
                        render_error_samples.append(f"{source_id}: {val_reason}")
                continue

            seen_hashes.add(digest)
            kept_examples.append(row)
            token_lengths.append(tok_len)
            trainable_counts.append(trainable_toks)

    rng = random.Random(seed)
    rng.shuffle(kept_examples)
    n_val = 0 if len(kept_examples) <= 1 else max(1, int(round(len(kept_examples) * val_ratio)))
    val_examples = kept_examples[:n_val]
    train_examples = kept_examples[n_val:]

    sorted_lens = sorted(token_lengths)
    stats = InklingFilterStats(
        raw_files=len(files),
        raw_records=raw_records,
        kept=len(kept_examples),
        dropped_malformed=dropped_malformed,
        dropped_error_stop=dropped_error_stop,
        dropped_slash_only=dropped_slash_only,
        dropped_short=dropped_short,
        dropped_render_error=dropped_render_error,
        dropped_no_trainable_tokens=dropped_no_trainable,
        dropped_too_long=dropped_too_long,
        dropped_duplicate=dropped_duplicate,
        total_tokens=sum(token_lengths),
        total_trainable_tokens=sum(trainable_counts),
        min_tokens=sorted_lens[0] if sorted_lens else 0,
        median_tokens=int(statistics.median(sorted_lens)) if sorted_lens else 0,
        p95_tokens=_percentile(sorted_lens, 0.95),
        max_tokens=sorted_lens[-1] if sorted_lens else 0,
    )
    return train_examples, val_examples, stats, render_error_samples


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--harness-yaml",
        type=Path,
        default=DEFAULT_HARNESS_YAML,
        help="Path to canonical pi.yaml",
    )
    parser.add_argument(
        "--tokenizer-model",
        default=INKLING2_VARIANTS["mini"]["tokenizer_model"],
        help="Hugging Face tokenizer repo for Inkling 2 (default: thinkingmachines/Inkling-2-Mini)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "data/pi_inkling2",
        help="Output directory (creates <mode>/{train,val}.jsonl + dataset_summary.json)",
    )
    parser.add_argument(
        "--thinking-mode",
        choices=["off", "concise", "both"],
        default="both",
        help="Which Inkling 2 reasoning datasets to build (default: both)",
    )
    parser.add_argument("--max-think-chars", type=int, default=900, help="Max chars per reasoning block in concise mode")
    parser.add_argument("--max-seq-len", type=int, default=16384, help="Exact Inkling 2 token cap per training row")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=3407, help="Deterministic split seed")
    parser.add_argument("--inputs", type=Path, nargs="*", default=[], help="Additional trace files or directories")
    parser.add_argument("--cortheon-logs", type=Path, nargs="*", default=[], help="Cortheon rescue trajectory JSONL paths")
    parser.add_argument("--no-local-sessions", action="store_true", help="Skip ~/.pi/agent/sessions discovery")
    parser.add_argument("--no-harness-tuning-cache", action="store_true", help="Skip ~/Development/harness-tuning/data/raw/pi")
    parser.add_argument("--fetch-hf", action="store_true", help="Also fetch curated pi traces from HF harness-hub manifest")
    parser.add_argument("--hf-max-files", type=int, default=None, help="Optional cap on HF trace files downloaded")
    parser.add_argument(
        "--hf-cache-dir",
        type=Path,
        default=REPO_ROOT / ".cache/hf_pi_traces",
        help="Cache directory for downloaded HF traces",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    harness_cfg = load_pi_harness_config(args.harness_yaml)

    extra_inputs = list(args.inputs)
    if not args.no_harness_tuning_cache and DEFAULT_HT_RAW_PI_DIR.is_dir():
        extra_inputs.append(DEFAULT_HT_RAW_PI_DIR)

    files = discover_input_files(
        harness_cfg,
        extra_inputs=extra_inputs,
        cortheon_logs=args.cortheon_logs,
        include_local_sessions=not args.no_local_sessions,
        fetch_hf=args.fetch_hf,
        hf_max_files=args.hf_max_files,
        hf_cache_dir=args.hf_cache_dir,
    )
    if not files:
        print("ERROR: No input trace JSONL files discovered. Pass --inputs or --fetch-hf.", file=sys.stderr)
        return 1

    from training.utils.tokenizers import load_tokenizer

    print(f"[prepare_inkling2_dataset] Loading tokenizer: {args.tokenizer_model}", flush=True)
    tokenizer = load_tokenizer(args.tokenizer_model)

    modes = ["concise", "off"] if args.thinking_mode == "both" else [args.thinking_mode]
    out_root = args.out_dir.expanduser().resolve()
    summary: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "harness_yaml": str(args.harness_yaml.expanduser().resolve()),
        "tokenizer_model": args.tokenizer_model,
        "max_seq_len": args.max_seq_len,
        "input_files": len(files),
        "modes": {},
    }

    for mode in modes:
        train_rows, val_rows, stats, error_samples = prepare_inkling2_mode(
            files,
            harness_cfg,
            thinking_mode=mode,
            tokenizer=tokenizer,
            max_think_chars=args.max_think_chars,
            max_seq_len=args.max_seq_len,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
        mode_dir = out_root / mode
        write_jsonl(mode_dir / "train.jsonl", train_rows)
        write_jsonl(mode_dir / "val.jsonl", val_rows)
        summary["modes"][mode] = {
            "renderer_name": INKLING2_RENDERERS[mode],
            "train_examples": len(train_rows),
            "val_examples": len(val_rows),
            "stats": asdict(stats),
            "render_error_samples": error_samples,
        }
        trainable_pct = (
            100.0 * stats.total_trainable_tokens / max(1, stats.total_tokens)
        )
        print(
            f"[prepare_inkling2:{mode} ({INKLING2_RENDERERS[mode]})] "
            f"kept={stats.kept}/{stats.raw_records} (train={len(train_rows)}, val={len(val_rows)}) "
            f"tokens: total={stats.total_tokens:,}, trainable={stats.total_trainable_tokens:,} ({trainable_pct:.1f}%), "
            f"median={stats.median_tokens:,}, p95={stats.p95_tokens:,}, max={stats.max_tokens:,} -> {mode_dir}",
            flush=True,
        )

    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
