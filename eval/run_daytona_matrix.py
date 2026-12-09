#!/usr/bin/env python3
"""Run independent LFM3 llama-server evaluations in Daytona Linux sandboxes.

Custom JSON or YAML configurations contain a list of targets, optionally under
a "targets" key. Local model and prompt paths are relative to the config file.
The ctx_size field sets the per-slot context (total server context = ctx_size * 2).
Run with --dry-run to see the resolved matrix and commands without Daytona.
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from threading import Event, Lock
import time
from typing import Any
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import httpx
from daytona import Daytona, DaytonaNotFoundError
from daytona.v2 import DISABLED, Resources
from daytona.v2.errors import SandboxCreateConnectionError, SandboxCreateRequestTimeoutError

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.process_guard import (
    DEFAULT_WORKER_MEMORY_MB,
    read_file_tail,
    terminate_guarded_process,
    wrap_systemd_scope,
)
from eval.run_eval import REPO_ROOT, TASKS, format_task_outcome, resolve_pi_system_prompt

EVAL_PYTHON = REPO_ROOT / ".venv/bin/python"
EVAL_SCRIPT = REPO_ROOT / "eval/run_eval.py"
DUS_SCRIPT = REPO_ROOT / "scripts/03b_make_dus28_gguf.py"
HF_BASE = "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main"
DEFAULT_LLAMA_TAG = "b13043"
SANDBOX_PREFIX = "lfm3-eval-"
REMOTE_DIR = "/tmp/lfm3-eval"
SERVER_LOG = f"{REMOTE_DIR}/server.log"
PREVIEW_PORT = 8080
PREVIEW_TTL = 3600
SERVER_PARALLEL = 2
READY_TIMEOUT = 120
MAX_WORKERS = 8
REDACTED_ENDPOINT = "<signed Daytona preview>/v1"
SAFE_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}")
THINKING_DEFAULTS = {"off": (0, "off"), "concise": (256, "low"), "on": (-1, "medium")}
PI_LEVELS = {"off": {"off"}, "concise": {"minimal", "low", "medium", "high"}, "on": {"medium", "high"}}
MODEL_PRESETS = {
    f"lfm3-{shape}-{quant.lower()}": (f"LFM3-1.7B-{quant}.gguf", shape == "28l-dus")
    for shape in ("24l", "28l-dus")
    for quant in ("QAD-Q4_0", "Q4_K_M", "Q8_0")
}
BASELINE = [
    {"label": "lfm3_24l_qad_q4_0_off", "model": "lfm3-24l-qad-q4_0"},
    {"label": "lfm3_24l_qad_q4_0_concise", "model": "lfm3-24l-qad-q4_0", "thinking": "concise"},
    {"label": "lfm3_24l_q8_0_off", "model": "lfm3-24l-q8_0"},
    {"label": "lfm3_28l_dus_qad_q4_0_off", "model": "lfm3-28l-dus-qad-q4_0"},
]


@dataclass(frozen=True)
class Target:
    label: str
    model: str
    thinking: str = "off"
    reasoning_budget: int | None = None
    pi_thinking: str | None = None
    harness_yaml: str | None = None
    system_prompt_file: str | None = None
    tokenizer: str = "LiquidAI/LFM3-1.7B"
    threads: int = 16
    cpu: float = 8
    memory: float = 8
    disk: float = 16
    ctx_size: int = 16384
    max_tokens: int = 2048
    timeout: float = 90.0
    gbench_evals: tuple[str, ...] = ()
    gbench_limit: int | None = None


@dataclass(frozen=True)
class ModelSource:
    filename: str
    url: str | None = None
    local_path: Path | None = None
    dus: bool = False

    @property
    def input_path(self) -> str:
        return f"{REMOTE_DIR}/{self.filename}"

    @property
    def model_path(self) -> str:
        if self.dus:
            return self.input_path.replace("LFM3-1.7B-", "LFM3-1.7B-DUS28L-")
        return self.input_path


def resolve_model(model: str) -> ModelSource:
    if model in MODEL_PRESETS:
        filename, dus = MODEL_PRESETS[model]
        return ModelSource(filename, url=f"{HF_BASE}/{filename}", dus=dus)
    if "://" in model:
        url = urlsplit(model)
        if url.scheme != "https" or not url.hostname or not url.path.lower().endswith(".gguf"):
            raise ValueError("model URL must be HTTPS and point to a .gguf file")
        return ModelSource("model.gguf", url=model)
    path = Path(model).expanduser()
    if path.suffix.lower() != ".gguf" or not path.is_file():
        raise ValueError(f"unknown model preset or missing GGUF file: {path}")
    return ModelSource("model.gguf", local_path=path)


def thinking_settings(thinking: str, budget: int | None, pi_level: str | None) -> tuple[int, str]:
    if not isinstance(thinking, str) or thinking not in THINKING_DEFAULTS:
        raise ValueError("thinking must be off, concise, or on")
    default_budget, default_pi_level = THINKING_DEFAULTS[thinking]
    budget = default_budget if budget is None else budget
    pi_level = default_pi_level if pi_level is None else pi_level
    if (
        type(budget) is not int
        or (thinking == "off" and budget != 0)
        or (thinking == "concise" and budget < 1)
        or (thinking == "on" and budget != -1 and budget < 1)
    ):
        raise ValueError(f"invalid reasoning_budget for thinking={thinking}")
    if not isinstance(pi_level, str) or pi_level not in PI_LEVELS[thinking]:
        levels = ", ".join(sorted(PI_LEVELS[thinking]))
        raise ValueError(f"pi_thinking for thinking={thinking} must be one of {levels}")
    return budget, pi_level


def suite_names(names: Any) -> tuple[str, ...]:
    if not isinstance(names, (list, tuple)) or any(
        not isinstance(name, str) or not SAFE_NAME.fullmatch(name) or name == "golden_set"
        for name in names
    ):
        raise ValueError("gbench_evals must be a list of suite names")
    return tuple(dict.fromkeys(names))


def parse_target(data: Any, base_dir: Path) -> Target:
    if not isinstance(data, dict):
        raise ValueError("each target must be a mapping")
    unknown = data.keys() - {field.name for field in fields(Target)}
    if unknown:
        raise ValueError(f"unknown target fields: {', '.join(sorted(map(str, unknown)))}")
    try:
        target = Target(**data)
    except TypeError as exc:
        raise ValueError(str(exc)) from exc
    if (
        not isinstance(target.label, str)
        or not SAFE_NAME.fullmatch(target.label)
        or target.label.casefold() == "matrix_summary"
    ):
        raise ValueError("label must be a unique file-safe name other than matrix_summary")
    if not isinstance(target.model, str) or not target.model.strip():
        raise ValueError("model must be a preset, HTTPS GGUF URL, or local GGUF path")
    model = target.model
    if model not in MODEL_PRESETS and "://" not in model:
        model = str((base_dir / Path(model).expanduser()).resolve())
    resolve_model(model)

    budget, pi_level = thinking_settings(target.thinking, target.reasoning_budget, target.pi_thinking)
    for key in ("threads", "ctx_size", "max_tokens", "gbench_limit"):
        value = getattr(target, key)
        if key == "gbench_limit" and value is None:
            continue
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if target.max_tokens >= target.ctx_size:
        raise ValueError("max_tokens must be less than the per-slot context (ctx_size)")
    for key in ("cpu", "memory", "disk", "timeout"):
        value = getattr(target, key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be a positive finite number")
    if not isinstance(target.tokenizer, str) or not target.tokenizer.strip():
        raise ValueError("tokenizer must be a non-empty string")
    tokenizer = target.tokenizer
    tokenizer_path = base_dir / Path(tokenizer).expanduser()
    if tokenizer_path.exists() or tokenizer.startswith((".", "/", "~/")):
        tokenizer = str(tokenizer_path.resolve())

    prompt_paths = {}
    for key in ("harness_yaml", "system_prompt_file"):
        value = getattr(target, key)
        if value is not None:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} must be a file path")
            path = (base_dir / Path(value).expanduser()).resolve()
            if not path.is_file():
                raise ValueError(f"{key} file does not exist: {path}")
            prompt_paths[key] = str(path)

    return replace(
        target,
        model=model,
        reasoning_budget=budget,
        pi_thinking=pi_level,
        tokenizer=tokenizer,
        gbench_evals=suite_names(target.gbench_evals),
        **prompt_paths,
    )


def load_targets(config: Path | None) -> list[Target]:
    if config is None:
        data = BASELINE
        base_dir = REPO_ROOT
    else:
        config = config.expanduser().resolve()
        base_dir = config.parent
        content = config.read_text(encoding="utf-8")
        if config.suffix.lower() == ".json":
            data = json.loads(content)
        elif config.suffix.lower() in {".yaml", ".yml"}:
            import yaml

            class MatrixLoader(yaml.SafeLoader):
                # on/off are mode names. Keep YAML's true/false booleans.
                yaml_implicit_resolvers = {
                    key: [(tag, pattern) for tag, pattern in rules if tag != "tag:yaml.org,2002:bool"]
                    for key, rules in yaml.SafeLoader.yaml_implicit_resolvers.items()
                }

            MatrixLoader.add_implicit_resolver(
                "tag:yaml.org,2002:bool", re.compile(r"^(true|false)$", re.IGNORECASE), "tTfF"
            )
            try:
                data = yaml.load(content, Loader=MatrixLoader)
            except yaml.YAMLError as exc:
                raise ValueError(f"invalid YAML in {config}: {exc}") from exc
        else:
            raise ValueError("config must have a .json, .yaml, or .yml suffix")
    if isinstance(data, dict) and data.keys() == {"targets"}:
        data = data["targets"]
    if not isinstance(data, list) or not data:
        raise ValueError("config must be a non-empty target list or a mapping with a targets key")
    targets = []
    labels = set()
    for index, row in enumerate(data, start=1):
        try:
            target = parse_target(row, base_dir)
        except ValueError as exc:
            raise ValueError(f"target {index}: {exc}") from exc
        label = target.label.casefold()
        if label in labels:
            raise ValueError(f"duplicate target label: {target.label}")
        labels.add(label)
        targets.append(target)
    return targets


def server_command(target: Target, binary: str, model_path: str) -> list[str]:
    budget, _ = thinking_settings(target.thinking, target.reasoning_budget, target.pi_thinking)
    enabled = target.thinking != "off"
    argv = [
        binary, "-m", model_path, "--alias", target.label,
        "--host", "0.0.0.0", "--port", str(PREVIEW_PORT),
        "-ngl", "0", "-t", str(target.threads), "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0",
        "--ctx-size", str(target.ctx_size * SERVER_PARALLEL), "--parallel", str(SERVER_PARALLEL),
        "--n-predict", str(target.max_tokens), "--temp", "0.1", "--top-k", "50",
        "--repeat-penalty", "1.1", "--jinja", "--cache-prompt", "--cache-ram", "4096",
        "--slot-prompt-similarity", "0.1", "--metrics", "--slots",
        "--reasoning", "on" if enabled else "off", "--reasoning-budget", str(budget),
    ]
    if not enabled:
        argv.append("--no-reasoning-preserve")
    argv.extend(["--chat-template-kwargs", json.dumps({"enable_thinking": enabled}, separators=(",", ":"))])
    return argv


def eval_command(target: Target, args: argparse.Namespace, endpoint: str, work_dir: Path) -> list[str]:
    _, pi_level = thinking_settings(target.thinking, target.reasoning_budget, target.pi_thinking)
    argv = [
        str(EVAL_PYTHON), str(EVAL_SCRIPT), "--mode", "direct", "--endpoint", endpoint,
        "--model", target.label, "--label", target.label, "--thinking", pi_level,
        "--ctx-size", str(target.ctx_size),
        "--max-tokens", str(target.max_tokens), "--timeout", str(target.timeout),
        "--out-json", str(work_dir / "eval.json"),
    ]
    if args.tasks:
        argv.extend(["--tasks", *args.tasks])
    if args.skip_pi:
        argv.append("--skip-pi")
    if target.harness_yaml:
        argv.extend(["--harness-yaml", target.harness_yaml])
    if target.system_prompt_file:
        argv.extend(["--system-prompt-file", target.system_prompt_file])
    if args.gbench_golden or target.gbench_evals:
        argv.extend([
            "--gbench-smoke", "--gbench-dir", str(work_dir / "gbench"),
            "--gbench-tokenizer", target.tokenizer,
        ])
        if not args.gbench_golden:
            argv.append("--no-gbench-golden")
        if target.gbench_evals:
            argv.extend(["--gbench-evals", *target.gbench_evals])
        if target.gbench_limit is not None:
            argv.extend(["--gbench-limit", str(target.gbench_limit)])
    return argv


def estimate_cost(cpu: float, memory: float, wall_s: float) -> float:
    return (cpu * 0.0504 + memory * 0.0162) * wall_s / 3600


def public_url(url: str) -> str:
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc.rsplit("@", 1)[-1], parts.path, "", ""))


def redact(value: Any, secrets: list[str]) -> Any:
    if isinstance(value, str):
        for secret in secrets:
            if secret:
                value = value.replace(secret, "[redacted]")
        return value
    if isinstance(value, dict):
        return {redact(key, secrets): redact(item, secrets) for key, item in value.items()}
    if isinstance(value, list):
        return [redact(item, secrets) for item in value]
    if isinstance(value, tuple):
        return tuple(redact(item, secrets) for item in value)
    return value


class Interrupted(Exception):
    pass


def check_interrupt(stop: Event) -> None:
    if stop.is_set():
        raise Interrupted("evaluation interrupted")


def download_command(url: str, path: str) -> str:
    argv = ["curl", "-fLsS", "--retry", "3", "--connect-timeout", "15"]
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if hf_token and urlsplit(url).hostname == "huggingface.co":
        argv.extend(["-H", f"Authorization: Bearer {hf_token}"])
    argv.extend(["-o", path, "--", url])
    return shlex.join(argv)


def run_remote(sandbox: Any, command: str, timeout: float) -> str:
    result = sandbox.process.run(command, execution_timeout=timeout, timeout=timeout + 10)
    if result.exit_code != 0:
        detail = (result.stderr or result.stdout or "").strip()[-2000:]
        raise RuntimeError(f"sandbox command exited {result.exit_code}\n{detail}")
    return result.stdout or ""


def setup_engine(sandbox: Any, release_url: str, model: ModelSource) -> str:
    archive = f"{REMOTE_DIR}/llama.tar.gz"
    unpack = f"{REMOTE_DIR}/llama"
    packages = "libgomp1 python3-venv" if model.dus else "libgomp1"
    return run_remote(
        sandbox,
        f"mkdir -p {unpack}"
        f" && apt-get update -qq >&2 && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq {packages} >&2"
        f" && {download_command(release_url, archive)} && tar -xf {archive} -C {unpack}"
        f" && rm -f {archive} && find {unpack} -type f -name llama-server -print -quit",
        300,
    ).strip()


def acquire_model(sandbox: Any, model: ModelSource, stop: Event) -> None:
    if model.url is not None:
        run_remote(sandbox, download_command(model.url, model.input_path), 600)
    else:
        sandbox.fs.upload_file(model.local_path, model.input_path, cancel=stop)

    check_interrupt(stop)
    if model.dus:
        converter = f"{REMOTE_DIR}/{DUS_SCRIPT.name}"
        sandbox.fs.upload_file(DUS_SCRIPT, converter, cancel=stop)
        python = f"{REMOTE_DIR}/venv/bin/python"
        run_remote(
            sandbox,
            f"python3 -m venv {REMOTE_DIR}/venv"
            f" && {python} -m pip install -q gguf==0.19.0 numpy"
            f" && {shlex.join([python, converter, model.input_path, model.model_path])}",
            600,
        )


def wait_for_server(sandbox: Any, stop: Event) -> None:
    deadline = time.monotonic() + READY_TIMEOUT
    command = f"curl -fsS --max-time 3 -o /dev/null http://127.0.0.1:{PREVIEW_PORT}/health"
    while time.monotonic() < deadline:
        check_interrupt(stop)
        probe = sandbox.process.run(command, execution_timeout=5, timeout=10)
        if probe.exit_code == 0:
            return
        stop.wait(1)
    logs = run_remote(sandbox, f"tail -n 30 {SERVER_LOG}", 5)
    raise TimeoutError(f"llama-server health check did not pass within {READY_TIMEOUT}s\n{logs[-2500:]}")


def verify_preview(endpoint: str, model_id: str, stop: Event) -> None:
    deadline = time.monotonic() + 30
    detail = "no response"
    while time.monotonic() < deadline:
        check_interrupt(stop)
        try:
            response = httpx.get(f"{endpoint}/models", timeout=5)
            response.raise_for_status()
            data = response.json()
            if isinstance(data, dict) and any(
                isinstance(item, dict) and item.get("id") == model_id for item in data.get("data") or []
            ):
                return
            detail = "model alias missing from response"
        except (httpx.HTTPError, ValueError) as exc:
            detail = str(exc)
        stop.wait(1)
    raise RuntimeError(f"signed preview /v1/models verification failed: {detail}")


def run_local_eval(
    argv: list[str], work_dir: Path, stop: Event, deadline: float, secrets: list[str]
) -> dict[str, Any]:
    env = {key: value for key, value in os.environ.items() if key != "DAYTONA_API_KEY"}
    effective_argv, unit_name = wrap_systemd_scope(
        argv,
        label="worker",
        memory_max_mb=DEFAULT_WORKER_MEMORY_MB,
        tasks_max=256,
        env=env,
    )
    log = work_dir / "eval.log"
    with log.open("w", encoding="utf-8") as output:
        with subprocess.Popen(
            effective_argv, cwd=work_dir, env=env, stdin=subprocess.DEVNULL,
            stdout=output, stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as process:
            try:
                while process.poll() is None:
                    check_interrupt(stop)
                    if time.monotonic() >= deadline:
                        raise TimeoutError("evaluation exceeded the signed preview lifetime")
                    stop.wait(0.25)
            finally:
                # Always sweep the entire process group and systemd scope, even
                # when run_eval.py already exited, so orphaned grandchildren
                # cannot outlive the worker and leak memory.
                terminate_guarded_process(process, unit_name, grace_s=2.0)
            if process.returncode:
                tail = redact(read_file_tail(log, 65536), secrets)[-2400:]
                raise RuntimeError(f"run_eval.py exited {process.returncode}\n{tail}")
    return json.loads((work_dir / "eval.json").read_text(encoding="utf-8"))


def compact_gbench(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Keep gBench headlines and diagnostics, leaving sample traces in temporary storage."""
    if not raw or raw.get("skipped") is True:
        return raw or {}
    output = {}
    score_keys = (
        "status", "passed_cases", "applicable_tasks", "error_cases", "accuracy_percent",
        "accuracy", "correct_answers", "total_questions", "pass_rate", "score", "pass@1", "error",
        "harness_errors", "failure_kind", "accuracy_withheld_reason",
    )
    for suite, step in raw.items():
        records = []
        for path, data in step["json_summaries"].items():
            if not isinstance(data, dict):
                continue
            if PurePosixPath(path).name == "summary.json":
                records.extend(data.get("models", []))
                records.extend(data.get("failures", []))
                legacy_golden = data.get("golden_set") or data.get("golden")
                if suite == "golden_set" and isinstance(legacy_golden, dict):
                    records.append({
                        **legacy_golden,
                        "passed_cases": legacy_golden.get("passed"),
                        "applicable_tasks": legacy_golden.get("total"),
                    })
        if not records:
            records = [
                data for path, data in step["json_summaries"].items()
                if PurePosixPath(path).name.startswith("eval_") and isinstance(data, dict)
            ]
        output[suite] = {
            "exit_code": step["exit_code"],
            "wall_s": step["wall_s"],
            "scores": [
                {key: record[key] for key in score_keys if key in record}
                for record in records if isinstance(record, dict)
            ],
        }
        if step["exit_code"] or not records:
            output[suite]["stderr_tail"] = step["stderr_tail"]
            output[suite]["stdout_tail"] = step["stdout_tail"]
    return output


def gbench_diagnostics(gbench: dict[str, Any], requested: list[str]) -> list[str]:
    if not requested:
        return []
    if gbench.get("skipped") is True:
        return [gbench["reason"]]
    errors = []
    for suite in requested:
        step = gbench.get(suite)
        if not step:
            errors.append(f"gBench {suite} returned no results")
            continue
        if gbench_harness_failed(step, suite):
            message = f"gBench {suite} exited {step['exit_code']}"
            for score in step["scores"]:
                details = score.get("harness_errors") or []
                detail = score.get("error") or (details[0] if details else None)
                if detail:
                    message += f" ({str(detail)[-400:]})"
                    break
            errors.append(message)
        elif not step["scores"]:
            errors.append(f"gBench {suite} did not produce a score")
    return errors


def gbench_harness_failed(step: dict[str, Any], suite: str) -> bool:
    exit_code = step["exit_code"]
    model_failure = (
        suite == "golden_set" and exit_code == 1
        and any(score.get("status") == "failed" for score in step["scores"])
    )
    return exit_code != 0 and not model_failure


def create_sandbox(v2: Any, name: str, target: Target) -> Any:
    kwargs = {
        "name": name,
        "resources": Resources(cpu=target.cpu, memory=target.memory, disk=target.disk),
        "lifecycle_policy": {
            "timeout_seconds": PREVIEW_TTL,
            "on_timeout": "delete",
            "idle_expiry_seconds": DISABLED,
        },
        "idempotency_key": name,
        "wait_seconds": 90,
        "create_timeout_seconds": 90,
    }
    ambiguous = (SandboxCreateRequestTimeoutError, SandboxCreateConnectionError)
    try:
        return v2.create(**kwargs)
    except ambiguous:
        # Reuse the key to recover the original sandbox after a lost response.
        try:
            return v2.create(**kwargs)
        except Exception:
            matches = v2.find_by_name(name)
            if matches:
                return matches[0]
            raise


def delete_sandbox(delete: Any) -> None:
    for attempt in range(2):
        try:
            delete()
            return
        except DaytonaNotFoundError:
            return
        except Exception:
            if attempt == 1:
                raise


class SandboxLease:
    """Share deletion between worker finalization and the interrupt path."""

    def __init__(self, sandbox: Any) -> None:
        self.sandbox = sandbox
        self.lock = Lock()
        self.deleted_at: float | None = None

    def release(self) -> None:
        with self.lock:
            if self.deleted_at is None:
                delete_sandbox(self.sandbox.delete)
                self.deleted_at = time.monotonic()


def run_target(
    v2: Any, target: Target, args: argparse.Namespace, stop: Event,
    active: dict[str, SandboxLease], active_lock: Any,
) -> dict[str, Any]:
    name = f"{SANDBOX_PREFIX}{uuid4().hex[:12]}-{re.sub(r'[^a-z0-9-]', '-', target.label.lower())[:36]}"
    target_data = asdict(target)
    secrets = [os.environ.get("DAYTONA_API_KEY", ""), os.environ.get("HF_TOKEN", "")]
    for key, url in (("model", target.model), ("release", args.llama_url)):
        if "://" in url and url != public_url(url):
            secrets.append(url)
            if key == "model":
                target_data["model"] = public_url(url)
    payload: dict[str, Any] = {
        "target": target_data,
        "status": "ok",
        "diagnostics": [],
        "sandbox": {"name": name, "timings_s": {}},
        "summary": {},
        "results": [],
        "gbench": {},
    }
    sandbox_info = payload["sandbox"]
    timings = sandbox_info["timings_s"]
    stage = "provision"
    stage_started = started = time.monotonic()
    lease = None

    def advance(next_stage: str) -> None:
        nonlocal stage, stage_started
        timings[stage] = round(time.monotonic() - stage_started, 3)
        stage, stage_started = next_stage, time.monotonic()
        check_interrupt(stop)

    try:
        check_interrupt(stop)
        model = resolve_model(target.model)
        sandbox = create_sandbox(v2, name, target)
        lease = SandboxLease(sandbox)
        with active_lock:
            active[name] = lease
        sandbox_info["id"] = sandbox.id
        if sandbox.state != "started":
            raise RuntimeError(f"sandbox did not start (state={sandbox.state})")

        advance("engine_setup")
        binary = setup_engine(sandbox, args.llama_url, model)
        if not binary.startswith(f"{REMOTE_DIR}/llama/") or not binary.endswith("/llama-server"):
            raise RuntimeError("llama-server binary not found in release archive")

        advance("model_setup")
        acquire_model(sandbox, model, stop)

        advance("server_ready")
        command = shlex.join(server_command(target, binary, model.model_path))
        lib_dir = shlex.quote(str(PurePosixPath(binary).parent))
        sandbox.process.start(f"LD_LIBRARY_PATH={lib_dir} exec {command} > {SERVER_LOG} 2>&1")
        wait_for_server(sandbox, stop)
        link = sandbox.ports.signed_preview_link(PREVIEW_PORT, expires_in_seconds=PREVIEW_TTL)
        preview_url = link.url.rstrip("/")
        secrets.extend([preview_url, link.token])
        endpoint = f"{preview_url}/v1"
        deadline = time.monotonic() + PREVIEW_TTL
        verify_preview(endpoint, target.label, stop)

        advance("eval")
        with tempfile.TemporaryDirectory(prefix="daytona_eval_") as temp:
            work_dir = Path(temp)
            evaluator = run_local_eval(eval_command(target, args, endpoint, work_dir), work_dir, stop, deadline, secrets)
        payload.update(evaluator)
        payload["meta"]["endpoint"] = REDACTED_ENDPOINT
        payload["gbench"] = compact_gbench(evaluator["gbench"])
        requested = (["golden_set"] if args.gbench_golden else []) + list(target.gbench_evals)
        errors = gbench_diagnostics(payload["gbench"], requested)
        if errors:
            payload["status"] = "failed"
            payload["diagnostics"].extend(errors)
    except Exception as exc:
        interrupted = stop.is_set()
        payload["status"] = "interrupted" if interrupted else "failed"
        message = "evaluation interrupted" if interrupted else f"{type(exc).__name__}: {exc}"
        payload["diagnostics"].append(f"{stage}: {message}")
    finally:
        timings[stage] = round(time.monotonic() - stage_started, 3)
        if lease is not None:
            cleanup_started = time.monotonic()
            try:
                lease.release()
            except Exception as exc:
                if payload["status"] == "ok":
                    payload["status"] = "failed"
                payload["diagnostics"].append(f"cleanup {name}: {exc}")
            finally:
                with active_lock:
                    active.pop(name, None)
            timings["cleanup"] = round(time.monotonic() - cleanup_started, 3)
            sandbox_info["deleted"] = lease.deleted_at is not None
        elapsed = ((lease.deleted_at if lease else None) or time.monotonic()) - started
        sandbox_info["wall_s"] = round(elapsed, 3)
        sandbox_info["estimated_cost_usd"] = round(estimate_cost(target.cpu, target.memory, elapsed), 6) if lease else None
    return redact(payload, secrets)


def table(headers: list[str], rows: list[list[str]]) -> list[str]:
    def markdown_row(cells: list[str]) -> str:
        return "| " + " | ".join(cell.replace("|", r"\|").replace("\n", " ") for cell in cells) + " |"

    return [markdown_row(headers), markdown_row(["---"] * len(headers)), *(markdown_row(row) for row in rows)]


def display(value: Any, pattern: str) -> str:
    return pattern.format(value) if value is not None else "—"


def gbench_cell(run: dict[str, Any], suite: str) -> str:
    gbench = run.get("gbench") or {}
    if gbench.get("skipped") is True:
        return "Skipped"
    step = gbench.get(suite)
    if not step:
        return "—"
    if gbench_harness_failed(step, suite):
        return "Error"
    values = []
    for score in step["scores"]:
        if suite == "golden_set":
            passed, applicable = score.get("passed_cases"), score.get("applicable_tasks")
            accuracy = score.get("accuracy_percent")
            if passed is not None and applicable:
                accuracy = 100.0 * passed / applicable if accuracy is None else accuracy
                values.append(f"{passed}/{applicable} ({accuracy:.1f}%)")
                continue
        for field, fmt in (
            ("accuracy_percent", "{:.2f}%"), ("accuracy", "{:.2f}%"),
            ("pass_rate", "{}"), ("score", "{}"), ("pass@1", "{}"),
        ):
            metric = score.get(field)
            if isinstance(metric, (int, float)) and not isinstance(metric, bool):
                values.append(fmt.format(metric))
                break
    return ", ".join(values) or ("Error" if step["exit_code"] else "—")


def render_report(matrix: dict[str, Any], runs: list[dict[str, Any]]) -> str:
    extras = sorted({suite for run in runs for suite in run["target"]["gbench_evals"]})
    headers = [
        "Target", "Model / Shape", "Thinking / Pi", "Pi Pass Rate", "Avg Tool Calls",
        "Tool Errors", "Avg Out Tok", "Reasoning Tok", "KV Cache Hit %", "Avg Wall/Task",
        "Hang Rate", "gBench Golden Set", *[f"gBench {suite}" for suite in extras],
        "Sandbox Wall Time", "Est. Cost",
    ]
    rows = []
    categories = sorted({cat for run in runs for cat in run["summary"].get("by_category", {})})
    tasks = {}
    by_target = []
    labels = [f"`{run['target']['label']}`" for run in runs]
    for label, run in zip(labels, runs):
        target, summary, sandbox = run["target"], run["summary"], run["sandbox"]
        model = target["model"]
        cell = f"`{model}`" if model in MODEL_PRESETS else f"`{PurePosixPath(model).name}`"
        thinking = f"{target['thinking']} ({target['reasoning_budget']}) / {target['pi_thinking']}"
        rows.append([
            label, cell, thinking,
            f"{summary['tasks_passed']}/{summary['tasks_total']} ({summary['pass_rate_pct']:.1f}%)" if summary else "—",
            display(summary.get("avg_tool_calls"), "{:.2f}"),
            str(sum(task["tool_errors"] for task in run["results"])) if summary else "—",
            display(summary.get("avg_output_tokens"), "{:.1f}"),
            display(summary.get("total_reasoning_tokens"), "{}"),
            display(summary.get("cache_hit_pct"), "{:.1f}%"),
            display(summary.get("avg_wall_s"), "{:.2f}s"),
            display(summary.get("hang_rate_pct"), "{:.1f}%"),
            gbench_cell(run, "golden_set"), *[gbench_cell(run, suite) for suite in extras],
            display(sandbox.get("wall_s"), "{:.2f}s"),
            display(sandbox.get("estimated_cost_usd"), "${:.4f}"),
        ])
        by_target.append({task["task_id"]: task for task in run["results"]})
        for task in run["results"]:
            tasks.setdefault(task["task_id"], task["category"])

    category_rows = []
    for category in categories:
        row = [f"`{category}`"]
        for run in runs:
            result = run["summary"].get("by_category", {}).get(category)
            row.append(f"{result['passed']}/{result['total']} ({result['pass_rate_pct']:.1f}%)" if result else "—")
        category_rows.append(row)

    task_rows = [
        [
            f"`{task_id}`", f"`{category}`",
            *[format_task_outcome(results[task_id]) if task_id in results else "—" for results in by_target],
        ]
        for task_id, category in tasks.items()
    ]
    lines = [
        "# Daytona LFM3 Evaluation Matrix", "",
        f"Generated {matrix['timestamp_utc']}. "
        f"Matrix wall time {matrix['wall_s']:.2f}s, estimated total ${matrix['estimated_cost_usd']:.4f}.",
        "", "## Overall Comparison", "", *table(headers, rows),
        "", "## Category Pass Rates", "", *table(["Category", *labels], category_rows),
        "", "## Per-Task Outcome Matrix", "", *table(["Task", "Category", *labels], task_rows),
    ]
    failures = [run for run in runs if run["diagnostics"]]
    if failures:
        lines.extend(["", "## Target Diagnostics"])
        for run in failures:
            lines.extend(["", f"### {run['target']['label']} ({run['status']})", ""])
            for diagnostic in run["diagnostics"]:
                lines.append("- " + " ".join(diagnostic.splitlines()))
    return "\n".join(lines) + "\n"


def cleanup_stale(v2: Any, stop: Event) -> int:
    matches = []
    cursor = None
    while not stop.is_set():
        page = v2.list(cursor=cursor) if cursor else v2.list()
        matches.extend(item for item in page.items if (item.name or "").startswith(SANDBOX_PREFIX))
        cursor = page.next_cursor
        if not cursor:
            break
    failures = 0
    for item in matches:
        if stop.is_set():
            break
        try:
            delete_sandbox(lambda: v2.delete(item.id))
            print(f"Deleted {item.name} ({item.id})", flush=True)
        except Exception as exc:
            message = redact(str(exc), [os.environ.get("DAYTONA_API_KEY", "")])
            print(f"Could not delete {item.name} ({item.id}): {message}", file=sys.stderr, flush=True)
            failures += 1
    print(f"Matched {len(matches)} sandboxes, with {failures} cleanup failures.", flush=True)
    return int(failures > 0)


def run_matrix(v2: Any, targets: list[Target], args: argparse.Namespace, stop: Event) -> list[dict[str, Any]]:
    active: dict[str, SandboxLease] = {}
    active_lock = Lock()
    completed = {}
    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futures = {pool.submit(run_target, v2, target, args, stop, active, active_lock): target for target in targets}
        pending = set(futures)
        cleanup_requested = False
        while pending:
            if stop.is_set() and not cleanup_requested:
                cleanup_requested = True
                with active_lock:
                    leases = list(active.values())
                if leases:
                    print("Interrupted. Deleting active Daytona sandboxes.", file=sys.stderr, flush=True)
                    with ThreadPoolExecutor(max_workers=len(leases)) as cleanup_pool:
                        deletions = [cleanup_pool.submit(lease.release) for lease in leases]
                        # Each worker's finally block confirms deletion and retries failures.
                        wait(deletions)
            done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
            for future in done:
                target = futures[future]
                result = future.result()
                completed[target.label] = result
                print(f"[{target.label}] {result['status']}", flush=True)
    return [completed[target.label] for target in targets]


def write_results(
    args: argparse.Namespace, runs: list[dict[str, Any]], started_at: datetime, wall_s: float,
) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for run in runs:
        path = args.out_dir / f"{run['target']['label']}.json"
        path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
        summaries.append({
            "file": path.name,
            **{key: value for key, value in run.items() if key != "results"},
        })
    total_cost = sum(run["sandbox"]["estimated_cost_usd"] or 0 for run in runs)
    matrix = {
        "timestamp_utc": started_at.isoformat(),
        "wall_s": round(wall_s, 3),
        "estimated_cost_usd": round(total_cost, 6),
        "llama_url": public_url(args.llama_url),
        "max_workers": args.max_workers,
        "tasks": args.tasks,
        "skip_pi": args.skip_pi,
        "gbench_golden": args.gbench_golden,
        "targets": summaries,
    }
    (args.out_dir / "matrix_summary.json").write_text(json.dumps(matrix, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "report.md").write_text(render_report(matrix, runs), encoding="utf-8")
    print(f"Wrote {len(runs)} target summaries, matrix_summary.json and report.md to {args.out_dir}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--preset", choices=["lfm3-baseline"], default="lfm3-baseline")
    source.add_argument("--config", type=Path, help="Matrix JSON or YAML with a target list")
    parser.add_argument("--max-workers", type=int, help="Concurrent targets (default: min(target count, 8))")
    parser.add_argument("--tasks", nargs="*", help="Task IDs, substrings, or categories forwarded to run_eval.py")
    parser.add_argument("--skip-pi", action="store_true", help="Skip pi tasks")
    parser.add_argument(
        "--gbench-golden", action=argparse.BooleanOptionalAction, default=True,
        help="Run the gBench Golden Set (enabled by default)",
    )
    parser.add_argument("--gbench-evals", nargs="*", help="Override extra gBench suites on every target")
    parser.add_argument("--gbench-limit", type=int, help="Override per-suite gBench sample limit on every target")
    parser.add_argument("--out-dir", type=Path, help="Output directory (default: results/daytona_lfm3_<UTC timestamp>)")
    parser.add_argument("--llama-tag", default=os.getenv("LLAMA_CPP_TAG", DEFAULT_LLAMA_TAG), help="Upstream llama.cpp release tag")
    parser.add_argument("--llama-url", default=os.getenv("LLAMA_CPP_URL"), help="Override the upstream Linux tarball URL")
    parser.add_argument("--dry-run", action="store_true", help="Print the plans without contacting Daytona")
    parser.add_argument(
        "--cleanup-stale", action="store_true",
        help=f"Delete all sandboxes with the {SANDBOX_PREFIX} prefix, then exit",
    )
    return parser


def validate_plan(args: argparse.Namespace, targets: list[Target]) -> None:
    if args.tasks and not args.skip_pi:
        needles = [value.lower() for value in args.tasks]
        if not any(needle in task.task_id.lower() or needle == task.category.lower() for task in TASKS for needle in needles):
            raise ValueError(f"no tasks matched {args.tasks}")
    for target in targets:
        # Check explicit overrides before incurring sandbox costs.
        if target.harness_yaml or target.system_prompt_file:
            harness = Path(target.harness_yaml) if target.harness_yaml else None
            prompt = Path(target.system_prompt_file) if target.system_prompt_file else None
            resolve_pi_system_prompt(harness, prompt)


def print_dry_run(args: argparse.Namespace, targets: list[Target]) -> None:
    print(f"Dry run: {len(targets)} targets, {args.max_workers} parallel workers")
    print(f"llama.cpp archive: {public_url(args.llama_url)}")
    print(f"Output directory: {args.out_dir}")
    for target in targets:
        model = resolve_model(target.model)
        source = public_url(model.url) if model.url else str(model.local_path)
        print(f"\n[{target.label}] {target.cpu} requested CPU cores, {target.memory} GiB memory, {target.disk} GiB disk")
        print(f"  Model: {source}" + (" (build DUS-28L in sandbox)" if model.dus else ""))
        binary = f"{REMOTE_DIR}/llama/<release directory>/llama-server"
        print(f"  Server: {shlex.join(server_command(target, binary, model.model_path))}")
        print(f"  Eval: {shlex.join(eval_command(target, args, REDACTED_ENDPOINT, Path('<temporary directory>')))}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    api_key = os.environ.get("DAYTONA_API_KEY", "")
    started_at = datetime.now(timezone.utc)
    if args.cleanup_stale and args.dry_run:
        print(f"Dry run: would delete all sandboxes with the {SANDBOX_PREFIX} prefix.")
        return 0
    try:
        if not args.cleanup_stale:
            targets = load_targets(args.config)
            if args.gbench_evals is not None:
                targets = [replace(target, gbench_evals=suite_names(args.gbench_evals)) for target in targets]
            if args.gbench_limit is not None:
                if args.gbench_limit < 1:
                    raise ValueError("--gbench-limit must be positive")
                targets = [replace(target, gbench_limit=args.gbench_limit) for target in targets]
            workers = args.max_workers if args.max_workers is not None else MAX_WORKERS
            if workers < 1:
                raise ValueError("--max-workers must be positive")
            args.max_workers = min(workers, len(targets))
            if not re.fullmatch(r"b[0-9]+", args.llama_tag) and not args.llama_url:
                raise ValueError("--llama-tag must be an upstream build tag such as b13043")
            if not args.llama_url:
                tag = args.llama_tag
                args.llama_url = f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/llama-{tag}-bin-ubuntu-x64.tar.gz"
            release = urlsplit(args.llama_url)
            if release.scheme not in {"http", "https"} or not release.hostname:
                raise ValueError("--llama-url must be a valid HTTP(S) URL")
            if args.out_dir is None:
                stamp = started_at.strftime("%Y%m%dT%H%M%SZ")
                args.out_dir = REPO_ROOT / "results" / f"daytona_lfm3_{stamp}"
            args.out_dir = args.out_dir.expanduser().resolve()
            validate_plan(args, targets)
            if args.dry_run:
                # The key is irrelevant to an offline plan, including when absent.
                print_dry_run(args, targets)
                return 0
            if not EVAL_PYTHON.is_file():
                raise ValueError(f"evaluator Python not found: {EVAL_PYTHON}")
            if not args.skip_pi and not shutil.which("pi"):
                raise ValueError("pi not found on PATH")
            if (args.gbench_golden or any(target.gbench_evals for target in targets)) and not shutil.which("gbench"):
                raise ValueError("gbench not found on PATH")
        if not api_key.strip():
            raise ValueError("set DAYTONA_API_KEY before making Daytona API calls")
        if not args.cleanup_stale:
            args.out_dir.mkdir(parents=True, exist_ok=True)
    except (ValueError, OSError) as exc:
        parser.error(redact(str(exc), [api_key]))

    stop = Event()
    interrupt = None

    def on_signal(signum: int, _frame: Any) -> None:
        nonlocal interrupt
        if interrupt is None:
            interrupt = signum
            stop.set()

    handlers = {signum: signal.signal(signum, on_signal) for signum in (signal.SIGINT, signal.SIGTERM)}
    try:
        with Daytona() as client:
            if args.cleanup_stale:
                status = cleanup_stale(client.v2, stop)
            else:
                print(f"Running {len(targets)} targets with {args.max_workers} parallel workers.", flush=True)
                started = time.monotonic()
                runs = run_matrix(client.v2, targets, args, stop)
                write_results(args, runs, started_at, time.monotonic() - started)
                status = int(any(run["status"] != "ok" for run in runs))
    except Exception as exc:
        print(f"ERROR: {redact(str(exc), [api_key])}", file=sys.stderr)
        status = 1
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
    return 128 + interrupt if interrupt is not None else status


if __name__ == "__main__":
    raise SystemExit(main())
