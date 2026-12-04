#!/usr/bin/env python3
"""Summarize MiniCPM5-15B-A2.5B llama-bench JSONL output into a markdown report."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def classify_quant(filename: str) -> str:
    name = Path(filename).name
    for q in ("Q4_K_M", "Q4_0", "Q5_K_M", "Q6_K", "Q8_0", "IQ4_XS", "Q3_K_M"):
        if q in name:
            return q
    return name


def classify_backend(row: dict) -> str:
    ngl = int(row.get("n_gpu_layers", 0))
    ncmoe = int(row.get("n_cpu_moe", 0))
    if ngl == 0:
        return "CPU AVX2"
    if ncmoe > 0:
        return f"Hybrid MoE (ncmoe={ncmoe})"
    return "Vulkan iGPU"


def main() -> None:
    jsonl_path = Path(sys.argv[1])
    out_md = Path(sys.argv[2])

    rows = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        rows.append(json.loads(line))

    lines = [
        "# MiniCPM5-15B-A2.5B Benchmark Report — Metabox Edge NL57AU-i7",
        "",
        f"Source: `{jsonl_path.name}` ({len(rows)} benchmark records)",
        "",
        "| Quant | Backend | Threads | KV (K/V) | FA | Test | Depth | Avg tok/s | StdDev | TTFT / Wall (ms) |",
        "|---|---|---:|---|---|---|---:|---:|---:|---:|",
    ]

    for r in rows:
        quant = classify_quant(r.get("model_filename", ""))
        backend = classify_backend(r)
        threads = r.get("n_threads", "")
        kv = f"{r.get('type_k', 'f16')}/{r.get('type_v', 'f16')}"
        fa = "on" if r.get("flash_attn") else "off"
        n_prompt = int(r.get("n_prompt", 0))
        n_gen = int(r.get("n_gen", 0))
        n_depth = int(r.get("n_depth", 0))
        test = (
            f"pp{n_prompt}"
            if n_prompt > 0 and n_gen == 0
            else (f"tg{n_gen}" if n_gen > 0 and n_prompt == 0 else f"pp{n_prompt}+tg{n_gen}")
        )
        avg_ts = float(r.get("avg_ts", 0.0))
        std_ts = float(r.get("stddev_ts", 0.0))
        avg_ns = float(r.get("avg_ns", 0.0))
        wall_ms = avg_ns / 1e6
        lines.append(
            f"| {quant} | {backend} | {threads} | {kv} | {fa} | {test} | {n_depth} | **{avg_ts:.2f}** | ±{std_ts:.2f} | {wall_ms:.1f} |"
        )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_md} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
