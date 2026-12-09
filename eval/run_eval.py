#!/usr/bin/env python3
"""Local deterministic `pi` evaluation harness + `gbench` smoke runner.

Runs 18 fast, self-contained local repository tasks via `pi` in non-interactive
JSON mode against either:
  - Direct `llama-server` (:8080)
  - `Cortheon` proxy (:18652)

Also supports an optional `gbench` smoke run (`--gbench-smoke`) reusing
conventions from ~/Development/harness-tuning/configs/harnesses/pi.yaml.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Optional
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.process_guard import (
    DEFAULT_GBENCH_MEMORY_MB,
    DEFAULT_PI_MEMORY_MB,
    run_guarded,
)
from eval.tasks.suite import EvalTask, TASKS, setup_task_workspace, verify_task_workspace

DEFAULT_HARNESS_YAML = Path.home() / "Development" / "harness-tuning" / "configs" / "harnesses" / "pi.yaml"
DEFAULT_SYSTEM_PROMPT = (
    "You are a coding assistant running inside pi, a coding agent harness. "
    "Help users inspect files, run commands, and modify code.\n\n"
    "Operating discipline:\n"
    "- Inspect before editing: read the exact target file or search with bash before modifying code.\n"
    "- Prefer targeted `edit` replacements over full-file `write` rewrites whenever modifying existing files.\n"
    "- Verify changes with focused test or lint commands via `bash`, then report concise results.\n"
    "- Keep tool calls minimal, deterministic, and non-redundant. Do not repeat identical failing commands."
)


def load_pi_system_prompt(yaml_path: Path = DEFAULT_HARNESS_YAML) -> tuple[str, str]:
    """Load canonical `pi` system prompt from harness-tuning pi.yaml if available."""
    if yaml_path.is_file():
        try:
            import yaml  # type: ignore

            data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("system_prompt"), str):
                return data["system_prompt"].strip(), str(yaml_path)
        except Exception:
            # Lightweight fallback parser without PyYAML dependency
            lines = yaml_path.read_text(encoding="utf-8").splitlines()
            capture = False
            buf: list[str] = []
            for ln in lines:
                if ln.startswith("system_prompt:"):
                    capture = True
                    continue
                if capture:
                    if ln and not ln.startswith("  "):
                        break
                    buf.append(ln[2:] if ln.startswith("  ") else ln)
            extracted = "\n".join(buf).strip()
            if extracted:
                return extracted, str(yaml_path)
    return DEFAULT_SYSTEM_PROMPT, "builtin"


def resolve_pi_system_prompt(
    harness_yaml: Optional[Path], system_prompt_file: Optional[Path]
) -> tuple[str, str]:
    if system_prompt_file is not None:
        path = system_prompt_file.expanduser()
        return path.read_text(encoding="utf-8"), str(path)
    if harness_yaml is not None:
        path = harness_yaml.expanduser()
        prompt, source = load_pi_system_prompt(path)
        if source == "builtin":
            raise ValueError(f"{path} must contain a string system_prompt")
        return prompt, source
    return load_pi_system_prompt()


def http_get_json(url: str, timeout: float = 5.0) -> Optional[dict[str, Any]]:
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def discover_model_id(endpoint: str, mode: str) -> str:
    """Resolve model ID from GET <endpoint>/models (or use 'cortheon' for Cortheon proxy)."""
    if mode == "cortheon":
        return "cortheon"
    data = http_get_json(f"{endpoint.rstrip('/')}/models")
    if isinstance(data, dict):
        items = data.get("data")
        if isinstance(items, list) and items and isinstance(items[0], dict) and items[0].get("id"):
            return str(items[0]["id"])
    raise RuntimeError(f"Could not discover served model ID from {endpoint}/models")


def cortheon_base_url(endpoint: str) -> str:
    base = endpoint.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    return base


def get_cortheon_snapshot(endpoint: str) -> Optional[dict[str, Any]]:
    return http_get_json(f"{cortheon_base_url(endpoint)}/v1/cortheon/snapshot")


def get_cortheon_health(endpoint: str) -> Optional[dict[str, Any]]:
    return http_get_json(f"{cortheon_base_url(endpoint)}/health")


def write_pi_agent_config(
    agent_dir: Path,
    *,
    provider_name: str,
    endpoint: str,
    model_id: str,
    context_window: int,
    max_tokens: int,
    reasoning: bool,
) -> None:
    """Create an isolated `pi` agent-dir with a single local OpenAI-compatible provider."""
    models_cfg = {
        "providers": {
            provider_name: {
                "baseUrl": endpoint.rstrip("/"),
                "api": "openai-completions",
                "apiKey": "local",
                "compat": {
                    "supportsStore": False,
                    "supportsDeveloperRole": False,
                    "supportsUsageInStreaming": True,
                    "maxTokensField": "max_tokens",
                },
                "models": [
                    {
                        "id": model_id,
                        "name": model_id,
                        "reasoning": reasoning,
                        "input": ["text"],
                        "contextWindow": context_window,
                        "maxTokens": max_tokens,
                        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                    }
                ],
            }
        }
    }
    agent_dir.mkdir(parents=True, exist_ok=True)
    (agent_dir / "models.json").write_text(json.dumps(models_cfg, indent=2) + "\n", encoding="utf-8")


@dataclass
class TaskResult:
    task_id: str
    category: str
    passed: bool
    verify_detail: str
    wall_s: float
    timed_out: bool
    exit_code: int
    turns: int
    tool_calls: int
    tool_errors: int
    tool_breakdown: dict[str, int] = field(default_factory=dict)
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    stop_reason: str = ""
    cortheon_rescues: int = 0
    final_response_preview: str = ""
    stderr_tail: str = ""


def parse_pi_jsonl(stdout_text: str) -> dict[str, Any]:
    """Extract turns, tool calls, token usage, and final response from `pi --mode json` output."""
    turns = 0
    tool_calls = 0
    tool_errors = 0
    tool_breakdown: Counter[str] = Counter()
    input_tokens = 0
    cached_tokens = 0
    output_tokens = 0
    reasoning_tokens = 0
    stop_reason = ""
    last_text = ""

    for raw_line in stdout_text.splitlines():
        line = raw_line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        ev_type = ev.get("type")
        if ev_type == "tool_execution_start":
            tool_calls += 1
            tname = str(ev.get("toolName") or "unknown")
            tool_breakdown[tname] += 1
        elif ev_type == "tool_execution_end":
            if ev.get("isError"):
                tool_errors += 1
        elif ev_type == "turn_end":
            turns += 1
            msg = ev.get("message")
            if isinstance(msg, dict):
                stop_reason = str(msg.get("stopReason") or stop_reason)
                usage = msg.get("usage")
                if isinstance(usage, dict):
                    input_tokens += int(usage.get("input", 0) or 0)
                    cached_tokens += int(usage.get("cacheRead", 0) or 0)
                    output_tokens += int(usage.get("output", 0) or 0)
                    reasoning_tokens += int(usage.get("reasoning", 0) or 0)
                content = msg.get("content")
                if isinstance(content, list):
                    texts = [
                        str(blk.get("text", ""))
                        for blk in content
                        if isinstance(blk, dict) and blk.get("type") == "text" and blk.get("text")
                    ]
                    if texts:
                        last_text = "\n".join(texts).strip()
        elif ev_type == "error":
            stop_reason = f"error:{ev.get('message', '')}"[:120]

    return {
        "turns": turns,
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
        "tool_breakdown": dict(tool_breakdown),
        "input_tokens": input_tokens,
        "cached_tokens": cached_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "stop_reason": stop_reason,
        "final_response_preview": last_text[:300],
    }


def run_single_task(
    task: EvalTask,
    *,
    pi_bin: str,
    agent_dir: Path,
    model_ref: str,
    thinking: str,
    system_prompt: str,
    timeout_s: float,
    endpoint: str,
    is_cortheon: bool,
) -> TaskResult:
    before_rescues = 0
    if is_cortheon:
        snap = get_cortheon_snapshot(endpoint)
        if isinstance(snap, dict):
            before_rescues = int(snap.get("counters", {}).get("rescues_triggered", 0) or 0)

    with (
        tempfile.TemporaryDirectory(prefix=f"pi_eval_{task.task_id}_") as td,
        tempfile.TemporaryDirectory(prefix=f"pi_tmp_{task.task_id}_") as task_tmp,
    ):
        ws = Path(td)
        setup_task_workspace(task, ws)

        cmd = [
            pi_bin,
            "--agent-dir",
            str(agent_dir),
            "--model",
            model_ref,
            "--thinking",
            thinking,
            "--system-prompt",
            system_prompt,
            "--no-session",
            "--no-extensions",
            "--no-mcp",
            "--no-skills",
            "--no-prompt-templates",
            "--no-themes",
            "--no-context-files",
            "--offline",
            "--tools",
            "read,bash,edit,write",
            "--mode",
            "json",
            "-p",
            task.prompt,
        ]

        t0 = time.perf_counter()
        proc = run_guarded(
            cmd,
            cwd=ws,
            timeout=timeout_s,
            env={**os.environ, "PI_OFFLINE": "1", "TMPDIR": task_tmp},
            label=f"pi-{task.task_id}",
            memory_max_mb=DEFAULT_PI_MEMORY_MB,
            tasks_max=128,
            max_output_bytes=16 * 1024 * 1024,
        )
        wall_s = time.perf_counter() - t0
        timed_out = proc.timed_out
        oom_killed = proc.oom_killed
        exit_code = -1 if timed_out else proc.returncode
        stdout_text = proc.stdout
        stderr_text = proc.stderr

        parsed = parse_pi_jsonl(stdout_text)
        passed, verify_detail = verify_task_workspace(task, ws)

    after_rescues = before_rescues
    if is_cortheon:
        snap = get_cortheon_snapshot(endpoint)
        if isinstance(snap, dict):
            after_rescues = int(snap.get("counters", {}).get("rescues_triggered", 0) or 0)

    return TaskResult(
        task_id=task.task_id,
        category=task.category,
        passed=passed,
        verify_detail=verify_detail,
        wall_s=round(wall_s, 3),
        timed_out=timed_out,
        exit_code=exit_code,
        turns=parsed["turns"],
        tool_calls=parsed["tool_calls"],
        tool_errors=parsed["tool_errors"],
        tool_breakdown=parsed["tool_breakdown"],
        input_tokens=parsed["input_tokens"],
        cached_tokens=parsed["cached_tokens"],
        output_tokens=parsed["output_tokens"],
        reasoning_tokens=parsed["reasoning_tokens"],
        stop_reason="timeout" if timed_out else ("oom_killed" if oom_killed else parsed["stop_reason"]),
        cortheon_rescues=max(0, after_rescues - before_rescues),
        final_response_preview=parsed["final_response_preview"],
        stderr_tail=stderr_text.strip()[-300:],
    )


def summarize_results(results: list[TaskResult]) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        return {}
    passed = sum(1 for r in results if r.passed)
    timed_out = sum(1 for r in results if r.timed_out)
    rescued_tasks = sum(1 for r in results if r.cortheon_rescues > 0)
    total_rescues = sum(r.cortheon_rescues for r in results)
    walls = [r.wall_s for r in results]
    out_toks = [r.output_tokens for r in results]
    in_toks = [r.input_tokens for r in results]
    cache_toks = [r.cached_tokens for r in results]
    reason_toks = [r.reasoning_tokens for r in results]
    tcalls = [r.tool_calls for r in results]
    terrors = [r.tool_errors for r in results]
    turns = [r.turns for r in results]

    by_cat: dict[str, dict[str, Any]] = {}
    for cat in sorted({r.category for r in results}):
        sub = [r for r in results if r.category == cat]
        sub_pass = sum(1 for r in sub if r.passed)
        by_cat[cat] = {
            "passed": sub_pass,
            "total": len(sub),
            "pass_rate_pct": round(100.0 * sub_pass / len(sub), 1),
            "avg_wall_s": round(statistics.mean(r.wall_s for r in sub), 2),
        }

    tool_totals: Counter[str] = Counter()
    for r in results:
        tool_totals.update(r.tool_breakdown)

    total_prompt_equiv = sum(in_toks) + sum(cache_toks)
    cache_hit_pct = round(100.0 * sum(cache_toks) / total_prompt_equiv, 1) if total_prompt_equiv > 0 else 0.0

    return {
        "tasks_total": n,
        "tasks_passed": passed,
        "pass_rate_pct": round(100.0 * passed / n, 1),
        "avg_tool_calls": round(statistics.mean(tcalls), 2),
        "avg_tool_errors": round(statistics.mean(terrors), 2),
        "avg_turns": round(statistics.mean(turns), 2),
        "avg_output_tokens": round(statistics.mean(out_toks), 1),
        "avg_input_tokens": round(statistics.mean(in_toks), 1),
        "avg_cached_tokens": round(statistics.mean(cache_toks), 1),
        "cache_hit_pct": cache_hit_pct,
        "total_reasoning_tokens": sum(reason_toks),
        "avg_wall_s": round(statistics.mean(walls), 2),
        "median_wall_s": round(statistics.median(walls), 2),
        "total_wall_s": round(sum(walls), 2),
        "hang_count": timed_out,
        "hang_rate_pct": round(100.0 * timed_out / n, 1),
        "rescued_tasks": rescued_tasks,
        "rescue_rate_pct": round(100.0 * rescued_tasks / n, 1),
        "total_rescues_triggered": total_rescues,
        "tool_totals": dict(tool_totals),
        "by_category": by_cat,
    }


def run_gbench_smoke(
    *,
    endpoint: str,
    model_id: str,
    tokenizer: Optional[str],
    results_dir: Path,
    golden_tasks: Optional[list[str]],
    eval_suites: Optional[list[str]],
    eval_limit: Optional[int],
    thinking: bool,
    max_output_tokens: int,
    golden: bool = True,
) -> dict[str, Any]:
    gbench_bin = shutil.which("gbench")
    if not gbench_bin:
        return {"skipped": True, "reason": "gbench not found on PATH"}

    results_dir.mkdir(parents=True, exist_ok=True)
    steps: list[dict[str, Any]] = []

    base_cmd = [
        gbench_bin,
        "--models",
        model_id,
        "--remote-endpoint",
        endpoint.rstrip("/"),
    ]
    if tokenizer:
        base_cmd.extend(["--tokenizer", tokenizer])

    # 1. Golden Set smoke test
    if golden:
        golden_dir = results_dir / "golden_set"
        g_cmd = base_cmd + ["--results-dir", str(golden_dir), "--golden-only"]
        if thinking:
            g_cmd.append("--eval-thinking")
        if golden_tasks:
            g_cmd.extend(["--golden-tasks", *golden_tasks])
        steps.append({"name": "golden_set", "cmd": g_cmd, "dir": golden_dir})

    # 2. Optional additional gbench suites (e.g. gorilla_apibench, t_eval)
    for suite in (eval_suites or []):
        s_dir = results_dir / f"eval_{suite}"
        s_cmd = base_cmd + [
            "--results-dir",
            str(s_dir),
            "--evals-only",
            "--evals",
            suite,
            "--max-output-tokens",
            str(max_output_tokens),
        ]
        if thinking:
            s_cmd.append("--eval-thinking")
        if eval_limit is not None:
            s_cmd.extend(["--eval-limit", str(eval_limit)])
        steps.append({"name": suite, "cmd": s_cmd, "dir": s_dir})

    outputs: dict[str, Any] = {}
    for step in steps:
        print(f"\n[gbench:{step['name']}] Running: {' '.join(step['cmd'])}", flush=True)
        t0 = time.perf_counter()
        proc = run_guarded(
            step["cmd"],
            timeout=1800,
            label=f"gbench-{step['name']}",
            memory_max_mb=DEFAULT_GBENCH_MEMORY_MB,
            tasks_max=128,
            max_output_bytes=16 * 1024 * 1024,
        )
        dt = round(time.perf_counter() - t0, 2)
        parsed_files: dict[str, Any] = {}
        if step["dir"].exists():
            for jf in sorted(step["dir"].rglob("*.json")):
                try:
                    parsed_files[str(jf.relative_to(step["dir"]))] = json.loads(jf.read_text(encoding="utf-8"))
                except Exception:
                    pass
        outputs[step["name"]] = {
            "cmd": step["cmd"],
            "exit_code": proc.returncode,
            "wall_s": dt,
            "stdout_tail": (proc.stdout or "")[-2500:],
            "stderr_tail": (proc.stderr or "")[-1200:],
            "artifacts": list(parsed_files.keys()),
            "json_summaries": parsed_files,
        }
        print(f"[gbench:{step['name']}] exit={proc.returncode} wall={dt}s artifacts={len(parsed_files)}", flush=True)
    return outputs


def format_task_outcome(task: dict[str, Any]) -> str:
    status = "PASS" if task["passed"] else ("HANG" if task["timed_out"] else "FAIL")
    rescues = task.get("cortheon_rescues", 0)
    extra = f" R={rescues}" if rescues > 0 else ""
    return f"{status} ({task['tool_calls']}tc, {task['wall_s']:.1f}s{extra})"


def render_markdown_report(runs: list[dict[str, Any]]) -> str:
    lines: list[str] = [
        "# Phase 2 Baseline Evaluation Report",
        "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "",
        "## Summary Comparison",
        "",
        "| Run | Model | Mode | Thinking | Pass Rate | Avg Tool Calls | Avg Out Tok | Cache Hit | Avg Wall/Task | Hang Rate | Rescue Rate |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in runs:
        m = run["meta"]
        s = run["summary"]
        if not s:
            lines.append(
                f"| `{m['label']}` | `{m['served_model']}` | `{m['mode']}` | `{m['thinking']}` "
                "| — | — | — | — | — | — | — |"
            )
            continue
        lines.append(
            f"| `{m['label']}` | `{m['served_model']}` | `{m['mode']}` | `{m['thinking']}` "
            f"| **{s['tasks_passed']}/{s['tasks_total']} ({s['pass_rate_pct']:.1f}%)** "
            f"| {s['avg_tool_calls']:.2f} | {s['avg_output_tokens']:.1f} "
            f"| {s['cache_hit_pct']:.1f}% | {s['avg_wall_s']:.2f}s "
            f"| {s['hang_rate_pct']:.1f}% | {s['rescue_rate_pct']:.1f}% ({s['total_rescues_triggered']}) |"
        )

    lines.extend(["", "## Category Pass Rates", ""])
    cats = sorted({cat for r in runs for cat in r["summary"].get("by_category", {})})
    header = "| Category | " + " | ".join(f"`{r['meta']['label']}`" for r in runs) + " |"
    sep = "|---|" + "|".join("---:" for _ in runs) + "|"
    lines.extend([header, sep])
    for cat in cats:
        cells = []
        for r in runs:
            c = r["summary"].get("by_category", {}).get(cat, {})
            cells.append(f"{c.get('passed', 0)}/{c.get('total', 0)} ({c.get('pass_rate_pct', 0.0):.0f}%)")
        lines.append(f"| `{cat}` | " + " | ".join(cells) + " |")

    lines.extend(["", "## Per-Task Outcome Matrix", ""])
    t_header = "| Task | Category | " + " | ".join(f"`{r['meta']['label']}`" for r in runs) + " |"
    t_sep = "|---|---|" + "|".join("---" for _ in runs) + "|"
    lines.extend([t_header, t_sep])
    task_ids = [t["task_id"] for t in runs[0]["results"]]
    for tid in task_ids:
        cat = next((t["category"] for t in runs[0]["results"] if t["task_id"] == tid), "")
        cells = []
        for r in runs:
            tr = next((x for x in r["results"] if x["task_id"] == tid), None)
            if tr is None:
                cells.append("—")
            else:
                cells.append(format_task_outcome(tr))
        lines.append(f"| `{tid}` | `{cat}` | " + " | ".join(cells) + " |")

    return "\n".join(lines) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Edge Agent Lab Phase 2 local pi eval + gbench smoke runner")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible endpoint URL")
    parser.add_argument("--mode", choices=["direct", "cortheon"], default="direct", help="Execution path label")
    parser.add_argument("--model", default=None, help="Model ID to request (auto-discovered if omitted)")
    parser.add_argument("--label", default=None, help="Run label for reports (default: <model>_<mode>)")
    parser.add_argument("--thinking", default="off", choices=["off", "minimal", "low", "medium", "high"], help="Explicit pi --thinking setting")
    parser.add_argument("--harness-yaml", type=Path, help=f"Read system_prompt from this harness YAML (default: {DEFAULT_HARNESS_YAML})")
    parser.add_argument("--system-prompt-file", type=Path, help="Read a plain-text system prompt, overriding --harness-yaml")
    parser.add_argument("--skip-pi", action="store_true", help="Skip the pi tasks")
    parser.add_argument("--ctx-size", type=int, default=16384, help="Model context window declared to pi")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Max output tokens declared to pi")
    parser.add_argument("--timeout", type=float, default=90.0, help="Per-task wall-clock timeout in seconds")
    parser.add_argument("--tasks", nargs="*", default=None, help="Optional subset of task IDs or substrings to run")
    parser.add_argument("--list-tasks", action="store_true", help="Print available tasks and exit")
    parser.add_argument("--out-json", default=None, help="Path to write full JSON results")
    parser.add_argument("--out-md", default=None, help="Path to write Markdown summary")
    parser.add_argument("--compare", nargs="+", default=None, help="Combine multiple saved run JSON files into a comparison Markdown report")
    # Optional gbench smoke integration
    parser.add_argument("--gbench-smoke", action="store_true", help="Also run gbench --golden-only smoke check")
    parser.add_argument("--no-gbench-golden", action="store_true", help="Omit the Golden Set when running --gbench-smoke with extra suites")
    parser.add_argument("--gbench-golden-tasks", nargs="*", default=None, help="Optional subset of gbench golden tasks")
    parser.add_argument("--gbench-evals", nargs="*", default=None, help="Optional extra gbench eval suites (e.g. gorilla_apibench)")
    parser.add_argument("--gbench-limit", type=int, default=None, help="Optional --eval-limit for gbench eval suites")
    parser.add_argument("--gbench-tokenizer", default="LiquidAI/LFM3-1.7B", help="HF tokenizer ID or local path for gbench")
    parser.add_argument("--gbench-dir", default=None, help="Directory for gbench raw output")
    args = parser.parse_args(argv)

    if args.list_tasks:
        for t in TASKS:
            print(f"{t.task_id:34s} [{t.category:8s}] {t.description}")
        return 0

    if args.compare:
        runs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.compare]
        md = render_markdown_report(runs)
        if args.out_md:
            Path(args.out_md).write_text(md, encoding="utf-8")
            print(f"Wrote comparison report -> {args.out_md}")
        else:
            print(md)
        return 0

    pi_bin = shutil.which("pi")
    if not args.skip_pi and not pi_bin:
        print("ERROR: `pi` CLI not found on PATH.", file=sys.stderr)
        return 1

    selected_tasks = TASKS
    if args.skip_pi:
        selected_tasks = []
    elif args.tasks:
        needles = [x.lower() for x in args.tasks]
        selected_tasks = [t for t in TASKS if any(n in t.task_id.lower() or n == t.category.lower() for n in needles)]
        if not selected_tasks:
            print(f"ERROR: No tasks matched {args.tasks}", file=sys.stderr)
            return 1

    req_model_id = args.model or discover_model_id(args.endpoint, args.mode)
    is_cortheon = args.mode == "cortheon"
    served_model = req_model_id
    cortheon_info = None
    if is_cortheon:
        cortheon_info = get_cortheon_health(args.endpoint)
        if not isinstance(cortheon_info, dict) or cortheon_info.get("status") != "ok":
            print(f"ERROR: Cortheon proxy at {args.endpoint} is not healthy (/health check failed).", file=sys.stderr)
            return 1
        if cortheon_info.get("upstream_model"):
            served_model = str(cortheon_info["upstream_model"])
    else:
        if http_get_json(f"{args.endpoint.rstrip('/')}/models") is None:
            print(f"ERROR: Upstream OpenAI server at {args.endpoint} is unreachable.", file=sys.stderr)
            return 1

    label = args.label or f"{served_model}_{args.mode}"
    try:
        system_prompt, prompt_source = resolve_pi_system_prompt(args.harness_yaml, args.system_prompt_file)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"==> Phase 2 Eval Run: {label}\n"
        f"    Endpoint      : {args.endpoint} (mode={args.mode})\n"
        f"    Request Model : {req_model_id} (upstream={served_model})\n"
        f"    Thinking      : {args.thinking}\n"
        f"    System Prompt : {prompt_source}\n"
        f"    Tasks         : {len(selected_tasks)} (timeout={args.timeout:.0f}s/task)",
        flush=True,
    )
    if cortheon_info:
        print(
            f"    Cortheon      : v{cortheon_info.get('version')} | sandbox={cortheon_info.get('sandbox_backend')} "
            f"| auto_rescue={cortheon_info.get('auto_rescue')} | flywheel={cortheon_info.get('record_flywheel')}",
            flush=True,
        )

    results: list[TaskResult] = []
    if not args.skip_pi:
        with tempfile.TemporaryDirectory(prefix="pi_agent_cfg_") as cfg_dir:
            agent_dir = Path(cfg_dir)
            provider_name = f"edge-{args.mode}"
            write_pi_agent_config(
                agent_dir,
                provider_name=provider_name,
                endpoint=args.endpoint,
                model_id=req_model_id,
                context_window=args.ctx_size,
                max_tokens=args.max_tokens,
                reasoning=(args.thinking != "off"),
            )
            model_ref = f"{provider_name}/{req_model_id}"

            for idx, task in enumerate(selected_tasks, start=1):
                res = run_single_task(
                    task,
                    pi_bin=pi_bin,
                    agent_dir=agent_dir,
                    model_ref=model_ref,
                    thinking=args.thinking,
                    system_prompt=system_prompt,
                    timeout_s=args.timeout,
                    endpoint=args.endpoint,
                    is_cortheon=is_cortheon,
                )
                results.append(res)
                tag = "PASS" if res.passed else ("HANG" if res.timed_out else "FAIL")
                rescue_note = f" rescues={res.cortheon_rescues}" if is_cortheon else ""
                print(
                    f"  [{idx:02d}/{len(selected_tasks):02d}] {tag:4s} {task.task_id:34s} "
                    f"turns={res.turns} tools={res.tool_calls}(err={res.tool_errors}) "
                    f"out={res.output_tokens}tok cache={res.cached_tokens} "
                    f"wall={res.wall_s:.2f}s{rescue_note} | {res.verify_detail[:80]}",
                    flush=True,
                )

    summary = summarize_results(results)
    if summary:
        print(
            f"\n==> Summary [{label}]: "
            f"Pass={summary['tasks_passed']}/{summary['tasks_total']} ({summary['pass_rate_pct']:.1f}%) | "
            f"AvgTools={summary['avg_tool_calls']:.2f} | AvgOutTok={summary['avg_output_tokens']:.1f} | "
            f"CacheHit={summary['cache_hit_pct']:.1f}% | AvgWall={summary['avg_wall_s']:.2f}s | "
            f"Hang={summary['hang_rate_pct']:.1f}% | Rescue={summary['rescue_rate_pct']:.1f}% ({summary['total_rescues_triggered']})",
            flush=True,
        )

    gbench_out: Optional[dict[str, Any]] = None
    if args.gbench_smoke:
        gb_dir = Path(args.gbench_dir) if args.gbench_dir else (REPO_ROOT / "results" / f"gbench_{label}")
        gbench_out = run_gbench_smoke(
            endpoint=args.endpoint,
            model_id=req_model_id,
            tokenizer=args.gbench_tokenizer,
            results_dir=gb_dir,
            golden_tasks=args.gbench_golden_tasks,
            eval_suites=args.gbench_evals,
            eval_limit=args.gbench_limit,
            thinking=(args.thinking != "off"),
            max_output_tokens=args.max_tokens,
            golden=not args.no_gbench_golden,
        )

    payload = {
        "meta": {
            "label": label,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "endpoint": args.endpoint,
            "mode": args.mode,
            "request_model": req_model_id,
            "served_model": served_model,
            "thinking": args.thinking,
            "ctx_size": args.ctx_size,
            "max_tokens": args.max_tokens,
            "timeout_s": args.timeout,
            "system_prompt_source": prompt_source,
            "cortheon_health": cortheon_info,
        },
        "summary": summary,
        "results": [asdict(r) for r in results],
        "gbench": gbench_out,
    }

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON results -> {out_path}", flush=True)

    if args.out_md:
        md = render_markdown_report([payload])
        md_path = Path(args.out_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md, encoding="utf-8")
        print(f"Wrote Markdown report -> {md_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
