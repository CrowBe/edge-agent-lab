#!/usr/bin/env python3
"""Build a standard 28-layer Depth-Up-Scaled (DUS) Hugging Face checkpoint for LiquidAI/LFM3-1.7B.

Duplicates layers `[loop_start, loop_end)` (default 8..12:
`["sliding_attention", "conv", "full_attention", "conv"]`) immediately after
`loop_end - 1`, shifts layers `loop_end..orig-1` upward by `loop_end - loop_start`,
and absorbs `alpha` damping (default 0.5) directly into the standard sandwich-norm
weights (`post_operator_norm.weight` and `post_ffn_norm.weight`) of both passes.

Zero custom PyTorch modules are introduced: the resulting checkpoint uses stock
`Lfm3ForCausalLM` and loads natively in `transformers`, `vLLM`, and upstream
`llama.cpp/convert_hf_to_gguf.py`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
from typing import Any

import numpy as np

LAYER_RE = re.compile(r"^(model\.layers\.)(\d+)(\..+)$")
DAMPED_NORM_SUFFIXES = (".post_operator_norm.weight", ".post_ffn_norm.weight")
SKIP_COPY_NAMES = {"model.safetensors", "model.safetensors.index.json"}
SKIP_COPY_SUFFIXES = (".safetensors", ".bin", ".pt", ".gguf")


def target_layer_mapping(
    orig_layers: int,
    loop_start: int = 8,
    loop_end: int = 12,
) -> list[tuple[int, bool]]:
    """Return list of `(src_layer_idx, is_looped)` for each destination layer index."""
    if not (0 <= loop_start < loop_end <= orig_layers):
        raise ValueError(
            f"Invalid loop range [{loop_start}, {loop_end}) for orig_layers={orig_layers}"
        )
    mapping: list[tuple[int, bool]] = []
    for idx in range(0, loop_start):
        mapping.append((idx, False))
    for idx in range(loop_start, loop_end):
        mapping.append((idx, True))
    for idx in range(loop_start, loop_end):
        mapping.append((idx, True))
    for idx in range(loop_end, orig_layers):
        mapping.append((idx, False))
    return mapping


def build_dus_config(
    config: dict[str, Any],
    loop_start: int = 8,
    loop_end: int = 12,
) -> dict[str, Any]:
    """Return updated `Lfm3ForCausalLM` config dict with duplicated `layer_types`."""
    model_type = config.get("model_type")
    if model_type != "lfm3":
        raise ValueError(f"Expected model_type='lfm3', got {model_type!r}")

    orig_layers = int(config["num_hidden_layers"])
    layer_types = list(config.get("layer_types") or [])
    if len(layer_types) != orig_layers:
        raise ValueError(
            f"config.json layer_types length ({len(layer_types)}) != num_hidden_layers ({orig_layers})"
        )

    mapping = target_layer_mapping(orig_layers, loop_start, loop_end)
    new_cfg = dict(config)
    new_cfg["num_hidden_layers"] = len(mapping)
    new_cfg["layer_types"] = [layer_types[src_idx] for src_idx, _ in mapping]
    return new_cfg


def _src_to_dst_map(
    orig_layers: int,
    loop_start: int,
    loop_end: int,
) -> dict[int, list[tuple[int, bool]]]:
    by_src: dict[int, list[tuple[int, bool]]] = {i: [] for i in range(orig_layers)}
    for dst_idx, (src_idx, is_looped) in enumerate(
        target_layer_mapping(orig_layers, loop_start, loop_end)
    ):
        by_src[src_idx].append((dst_idx, is_looped))
    return by_src


def _load_safetensors_dir(src_dir: Path) -> tuple[dict[str, Any], str]:
    """Load all safetensors tensors using torch (preserves BF16) or numpy fallback."""
    index_path = src_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        shard_files = sorted(set(index_data.get("weight_map", {}).values()))
        paths = [src_dir / name for name in shard_files]
    else:
        single = src_dir / "model.safetensors"
        if not single.is_file():
            raise FileNotFoundError(
                f"Neither model.safetensors nor model.safetensors.index.json found in {src_dir}"
            )
        paths = [single]

    try:
        import torch  # noqa: F401
        from safetensors.torch import load_file as load_st

        backend = "torch"
    except ImportError:
        from safetensors.numpy import load_file as load_st

        backend = "numpy"

    tensors: dict[str, Any] = {}
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Missing safetensors shard: {p}")
        tensors.update(load_st(str(p)))
    return tensors, backend


def _clone_and_scale(tensor: Any, alpha: float, backend: str) -> Any:
    if backend == "torch":
        out = tensor.clone()
        if alpha != 1.0:
            orig_dtype = out.dtype
            out = (out.float() * float(alpha)).to(orig_dtype)
        return out
    out = np.array(tensor, copy=True)
    if alpha != 1.0:
        orig_dtype = out.dtype
        out = (out.astype(np.float32) * np.float32(alpha)).astype(orig_dtype)
    return out


def _save_safetensors(tensors: dict[str, Any], dst_file: Path, backend: str) -> None:
    metadata = {"format": "pt"}
    if backend == "torch":
        from safetensors.torch import save_file

        save_file(tensors, str(dst_file), metadata=metadata)
    else:
        from safetensors.numpy import save_file

        save_file(tensors, str(dst_file), metadata=metadata)


def resolve_source_dir(source: str, cache_dir: Path | None = None) -> Path:
    """Resolve a local HF checkpoint directory or download a Hugging Face repo snapshot."""
    local = Path(source).expanduser()
    if local.is_dir():
        return local.resolve()

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            f"Source {source!r} is not a local directory and huggingface_hub is not installed."
        ) from exc

    downloaded = snapshot_download(
        repo_id=source,
        cache_dir=str(cache_dir) if cache_dir else None,
        allow_patterns=[
            "*.json",
            "*.py",
            "*.jinja",
            "*.safetensors",
            "LICENSE",
            "README.md",
        ],
    )
    return Path(downloaded).resolve()


def make_dus_hf_checkpoint(
    src_dir: Path,
    dst_dir: Path,
    *,
    loop_start: int = 8,
    loop_end: int = 12,
    alpha: float = 0.5,
    source_label: str | None = None,
) -> dict[str, Any]:
    """Create a standard HF 28-layer DUS checkpoint directory from a 24-layer LFM3 checkpoint."""
    config_path = src_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"config.json not found in {src_dir}")

    orig_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    orig_layers = int(orig_cfg["num_hidden_layers"])
    new_cfg = build_dus_config(orig_cfg, loop_start=loop_start, loop_end=loop_end)
    new_layers = int(new_cfg["num_hidden_layers"])
    by_src = _src_to_dst_map(orig_layers, loop_start, loop_end)

    tensors, backend = _load_safetensors_dir(src_dir)
    new_tensors: dict[str, Any] = {}
    damped_tensors: list[str] = []

    for name, tensor in tensors.items():
        match = LAYER_RE.match(name)
        if not match:
            new_tensors[name] = _clone_and_scale(tensor, 1.0, backend)
            continue

        prefix, raw_idx, suffix = match.group(1), int(match.group(2)), match.group(3)
        if raw_idx not in by_src:
            raise ValueError(
                f"Tensor {name!r} references layer {raw_idx} outside 0..{orig_layers - 1}"
            )
        for dst_idx, is_looped in by_src[raw_idx]:
            dst_name = f"{prefix}{dst_idx}{suffix}"
            should_damp = is_looped and alpha != 1.0 and suffix in DAMPED_NORM_SUFFIXES
            scale = alpha if should_damp else 1.0
            new_tensors[dst_name] = _clone_and_scale(tensor, scale, backend)
            if should_damp:
                damped_tensors.append(dst_name)

    dst_dir.mkdir(parents=True, exist_ok=True)
    # Copy tokenizer, custom modeling_lfm3.py / configuration_lfm3.py / lfm3_conv.py,
    # chat_template.jinja, generation_config.json, etc.
    for item in src_dir.iterdir():
        if item.name in SKIP_COPY_NAMES or item.name == "config.json":
            continue
        if item.is_file() and item.suffix.lower() in SKIP_COPY_SUFFIXES:
            continue
        if item.is_file():
            shutil.copy2(item, dst_dir / item.name)

    (dst_dir / "config.json").write_text(
        json.dumps(new_cfg, indent=2) + "\n", encoding="utf-8"
    )
    _save_safetensors(new_tensors, dst_dir / "model.safetensors", backend)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": source_label or str(src_dir),
        "backend": backend,
        "orig_layers": orig_layers,
        "new_layers": new_layers,
        "loop_start": loop_start,
        "loop_end": loop_end,
        "alpha": alpha,
        "orig_tensor_count": len(tensors),
        "new_tensor_count": len(new_tensors),
        "damped_tensor_count": len(damped_tensors),
        "damped_tensors": sorted(damped_tensors),
        "layer_types": new_cfg["layer_types"],
    }
    (dst_dir / "dus_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        default="LiquidAI/LFM3-1.7B",
        help="Local HF checkpoint directory or Hugging Face repo ID (default: LiquidAI/LFM3-1.7B)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for the standard 28L DUS HF checkpoint",
    )
    parser.add_argument("--loop-start", type=int, default=8, help="First layer index to duplicate (inclusive)")
    parser.add_argument("--loop-end", type=int, default=12, help="End layer index to duplicate (exclusive)")
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Damping factor absorbed into post_operator_norm and post_ffn_norm of both passes (default: 0.5)",
    )
    parser.add_argument("--cache-dir", type=Path, default=None, help="Optional HF snapshot cache directory")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    src_dir = resolve_source_dir(args.source, cache_dir=args.cache_dir)
    manifest = make_dus_hf_checkpoint(
        src_dir,
        args.out_dir.expanduser().resolve(),
        loop_start=args.loop_start,
        loop_end=args.loop_end,
        alpha=args.alpha,
        source_label=args.source,
    )
    print(
        f"Built DUS HF checkpoint -> {args.out_dir} "
        f"({manifest['orig_layers']}L -> {manifest['new_layers']}L, "
        f"duped [{manifest['loop_start']}..{manifest['loop_end']}), "
        f"alpha={manifest['alpha']}, damped={manifest['damped_tensor_count']} norm tensors, "
        f"tensors={manifest['new_tensor_count']})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
