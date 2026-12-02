#!/usr/bin/env python3
"""
Construct a valid 28-layer Depth-Up-Scaled (DUS) LFM3 GGUF from a 24-layer LFM3 GGUF.

Duplicates layers [start, end) (default 8..12 -> [sliding_attention, conv, full_attention, conv])
immediately after index `end - 1` (producing layers 12..15), shifts original layers 12..23 -> 16..27,
optionally scales post_attention_norm and post_ffw_norm in both passes by `alpha` (default 0.5),
and updates GGUF metadata (`lfm3.block_count`, `lfm3.attention.head_count_kv`,
`lfm3.attention.sliding_window_pattern`) so upstream llama.cpp loads it natively with
isolated Conv1D + KV caches for all 28 layers.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
from gguf import GGUFReader, GGUFValueType, GGUFWriter, GGMLQuantizationType


BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


def extract_field_value(field):
    """Extract Python value(s) from a GGUFReader field preserving type."""
    vtype = field.types[0]
    if vtype == GGUFValueType.ARRAY:
        sub = field.types[1]
        if sub == GGUFValueType.STRING:
            return [bytes(field.parts[idx]).decode("utf-8") for idx in field.data]
        return [field.parts[idx].tolist()[0] for idx in field.data]
    if vtype == GGUFValueType.STRING:
        return bytes(field.parts[field.data[0]]).decode("utf-8")
    return field.parts[field.data[0]].tolist()[0]


def make_dus_gguf(
    src_path: Path,
    dst_path: Path,
    loop_start: int = 8,
    loop_end: int = 12,
    alpha: float = 0.5,
) -> None:
    reader = GGUFReader(str(src_path))
    arch = extract_field_value(reader.fields["general.architecture"])
    if arch != "lfm3":
        raise ValueError(f"Expected lfm3 architecture, got {arch!r}")

    orig_layers = int(extract_field_value(reader.fields[f"{arch}.block_count"]))
    added = loop_end - loop_start
    new_layers = orig_layers + added

    writer = GGUFWriter(str(dst_path), arch=arch, use_temp_file=False)

    # Copy all KV metadata, updating block_count and per-layer arrays
    skip_prefixes = ("GGUF.", "general.architecture")
    for key, field in reader.fields.items():
        if key.startswith(skip_prefixes):
            continue
        vtype = field.types[0]
        val = extract_field_value(field)

        if key == f"{arch}.block_count":
            val = new_layers
        elif key == "general.name":
            val = f"{val} DUS-{new_layers}L"
        elif vtype == GGUFValueType.ARRAY and len(val) == orig_layers and key.startswith(f"{arch}."):
            val = list(val[:loop_end]) + list(val[loop_start:loop_end]) + list(val[loop_end:])

        if vtype == GGUFValueType.ARRAY:
            sub = field.types[1]
            writer.add_array(key, val)
        else:
            writer.add_key_value(key, val, vtype)

    # Map original layer index -> list of target layer indices
    def target_indices(src_idx: int) -> list[tuple[int, bool]]:
        if src_idx < loop_start:
            return [(src_idx, False)]
        if src_idx < loop_end:
            return [(src_idx, True), (src_idx + added, True)]
        return [(src_idx + added, False)]

    norm_suffixes = ("post_attention_norm.weight", "post_ffw_norm.weight")

    for t in reader.tensors:
        m = BLK_RE.match(t.name)
        if not m:
            writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
            continue

        src_idx = int(m.group(1))
        suffix = m.group(2)
        for dst_idx, is_looped in target_indices(src_idx):
            dst_name = f"blk.{dst_idx}.{suffix}"
            arr = t.data
            if is_looped and alpha != 1.0 and suffix in norm_suffixes:
                if t.tensor_type == GGMLQuantizationType.F32:
                    arr = (arr.astype(np.float32) * np.float32(alpha)).astype(np.float32)
                elif t.tensor_type == GGMLQuantizationType.F16:
                    arr = (arr.astype(np.float32) * np.float32(alpha)).astype(np.float16)
            writer.add_tensor(dst_name, arr, raw_dtype=t.tensor_type)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=False)
    writer.close()

    print(f"Wrote {dst_path} ({orig_layers}L -> {new_layers}L, duplicated [{loop_start}..{loop_end}), alpha={alpha})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    parser.add_argument("--loop-start", type=int, default=8)
    parser.add_argument("--loop-end", type=int, default=12)
    parser.add_argument("--alpha", type=float, default=0.5)
    args = parser.parse_args()
    make_dus_gguf(args.src, args.dst, args.loop_start, args.loop_end, args.alpha)


if __name__ == "__main__":
    main()
