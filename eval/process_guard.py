"""Subprocess isolation, cgroup memory caps, and orphan-proof cleanup for local evals.

Protects the host (and any parent IDE/agent cgroup) from runaway code generated
by evaluated models:
- Runs each child inside a dedicated transient systemd user scope under
  ``app-edge_eval.slice`` with ``MemoryMax``, ``MemorySwapMax=0``, ``TasksMax``,
  ``OOMPolicy=kill``, and ``CollectMode=inactive-or-failed`` when available.
- Applies an aggregate ``MemoryMax`` + ``MemorySwapMax=0`` cap to
  ``app-edge_eval.slice`` itself so parallel workers cannot push the host into
  swap or trigger a host-wide ``systemd-oomd`` kill.
- Always starts a new session (``start_new_session=True``) and tears down both
  the POSIX process group (``os.killpg``) and the transient systemd scope
  (``systemctl --user stop``) in ``finally:``, even after the child exits—so
  orphaned or ``setsid``-detached grandchildren cannot survive.
- Caps captured stdout/stderr in memory so infinite print loops cannot OOM the
  parent evaluator process.
- Falls back to ``RLIMIT_AS`` / ``RLIMIT_FSIZE`` + ``killpg`` when user systemd
  scopes are unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import threading
import time
from typing import Callable, Mapping, Sequence
from uuid import uuid4

EVAL_SLICE = "app-edge_eval.slice"
DEFAULT_SLICE_MEMORY_MAX = os.environ.get("EDGE_EVAL_SLICE_MEMORY_MAX", "50%")
DEFAULT_VERIFY_MEMORY_MB = int(os.environ.get("EDGE_EVAL_VERIFY_MEMORY_MB", "1024"))
DEFAULT_PI_MEMORY_MB = int(os.environ.get("EDGE_EVAL_PI_MEMORY_MB", "1536"))
DEFAULT_GBENCH_MEMORY_MB = int(os.environ.get("EDGE_EVAL_GBENCH_MEMORY_MB", "4096"))
DEFAULT_WORKER_MEMORY_MB = int(os.environ.get("EDGE_EVAL_WORKER_MEMORY_MB", "4096"))
DEFAULT_FSIZE_MB = 64
_TAIL_BYTES = 64 * 1024


@dataclass(frozen=True)
class GuardedResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    oom_killed: bool
    stdout_truncated: bool
    stderr_truncated: bool
    unit_name: str | None = None


def _systemd_disabled() -> bool:
    return os.environ.get("EDGE_EVAL_DISABLE_SYSTEMD_SCOPE", "").strip().lower() in {
        "1", "true", "yes", "on",
    }


@functools.lru_cache(maxsize=1)
def _probe_systemd_scope() -> bool:
    """Return True if ``systemd-run --user --scope`` can enforce cgroup memory limits."""
    if os.name != "posix" or not shutil.which("systemd-run") or not shutil.which("systemctl"):
        return False
    if not os.environ.get("XDG_RUNTIME_DIR"):
        return False
    unit = f"edge-eval-probe-{uuid4().hex[:10]}.scope"
    try:
        probe = subprocess.run(
            [
                "systemd-run", "--user", "--scope", "--quiet",
                f"--slice={EVAL_SLICE}",
                f"--unit={unit}",
                "--property=MemoryMax=64M",
                "--property=MemorySwapMax=0",
                "--property=CollectMode=inactive-or-failed",
                "--", "true",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return probe.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def systemd_scope_available(env: Mapping[str, str] | None = None) -> bool:
    if _systemd_disabled():
        return False
    if env is not None and not env.get("XDG_RUNTIME_DIR"):
        return False
    return _probe_systemd_scope()


@functools.lru_cache(maxsize=1)
def configure_eval_slice(memory_max: str = DEFAULT_SLICE_MEMORY_MAX) -> bool:
    """Apply a runtime MemoryMax + zero-swap cap to ``app-edge_eval.slice``."""
    if not systemd_scope_available():
        return False
    try:
        res = subprocess.run(
            [
                "systemctl", "--user", "set-property", "--runtime", EVAL_SLICE,
                f"MemoryMax={memory_max}",
                "MemorySwapMax=0",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def make_unit_name(label: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in label.lower())[:24].strip("-_") or "task"
    return f"edge-eval-{safe}-{uuid4().hex[:10]}.scope"


def wrap_systemd_scope(
    argv: Sequence[str],
    *,
    label: str = "task",
    memory_max_mb: int | None = None,
    swap_max_mb: int = 0,
    tasks_max: int | None = 128,
    env: Mapping[str, str] | None = None,
) -> tuple[list[str], str | None]:
    """Wrap *argv* in a transient systemd user scope if available.

    Returns ``(effective_argv, unit_name)`` where ``unit_name`` is ``None`` when
    falling back to plain POSIX process-group isolation.
    """
    if not systemd_scope_available(env):
        return list(argv), None
    configure_eval_slice()
    unit_name = make_unit_name(label)
    wrapped = [
        "systemd-run", "--user", "--scope", "--quiet",
        f"--slice={EVAL_SLICE}",
        f"--unit={unit_name}",
        "--property=OOMPolicy=kill",
        "--property=CollectMode=inactive-or-failed",
    ]
    if memory_max_mb is not None and memory_max_mb > 0:
        wrapped.append(f"--property=MemoryMax={int(memory_max_mb)}M")
    if swap_max_mb <= 0:
        wrapped.append("--property=MemorySwapMax=0")
    else:
        wrapped.append(f"--property=MemorySwapMax={int(swap_max_mb)}M")
    if tasks_max is not None and tasks_max > 0:
        wrapped.append(f"--property=TasksMax={int(tasks_max)}")
    wrapped.append("--")
    wrapped.extend(argv)
    return wrapped, unit_name


def _make_rlimit_preexec(
    *,
    rlimit_as_mb: int | None = None,
    rlimit_fsize_mb: int | None = None,
) -> Callable[[], None] | None:
    if os.name != "posix" or (rlimit_as_mb is None and rlimit_fsize_mb is None):
        return None

    def _apply() -> None:
        if rlimit_as_mb is not None and rlimit_as_mb > 0:
            target = int(rlimit_as_mb) * 1024 * 1024
            try:
                _, hard = resource.getrlimit(resource.RLIMIT_AS)
                if hard != resource.RLIM_INFINITY:
                    target = min(target, hard)
                resource.setrlimit(resource.RLIMIT_AS, (target, target))
            except (OSError, ValueError):
                pass
        if rlimit_fsize_mb is not None and rlimit_fsize_mb > 0:
            target = int(rlimit_fsize_mb) * 1024 * 1024
            try:
                _, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
                if hard != resource.RLIM_INFINITY:
                    target = min(target, hard)
                resource.setrlimit(resource.RLIMIT_FSIZE, (target, target))
            except (OSError, ValueError):
                pass

    return _apply


def terminate_guarded_process(
    proc: subprocess.Popen[bytes] | subprocess.Popen[str],
    unit_name: str | None = None,
    *,
    grace_s: float = 1.5,
) -> None:
    """Terminate *proc*, its entire POSIX process group, and its systemd scope.

    Safe to call even if *proc* has already exited: still sweeps the process
    group and stops the transient systemd scope so orphaned or detached
    grandchildren cannot survive.
    """
    still_running = proc.poll() is None
    if os.name == "posix":
        if still_running:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    proc.terminate()
                except OSError:
                    pass
            try:
                proc.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                pass
        # Always sweep the process group with SIGKILL in case children outlived
        # the group leader after a normal exit or unhandled exception.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    elif still_running:
        try:
            proc.kill()
        except OSError:
            pass

    if unit_name and shutil.which("systemctl"):
        try:
            subprocess.run(
                ["systemctl", "--user", "stop", unit_name],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            pass

    if proc.poll() is None:
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass


def _read_stream_bounded(stream, max_bytes: int, result_slot: list) -> None:
    """Drain *stream* while capping in-memory storage to ``max_bytes`` + tail."""
    head = bytearray()
    tail = bytearray()
    truncated = False
    try:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            if not truncated:
                remaining = max_bytes - len(head)
                if len(chunk) <= remaining:
                    head.extend(chunk)
                else:
                    if remaining > 0:
                        head.extend(chunk[:remaining])
                    truncated = True
                    tail.extend(chunk[remaining:])
                    if len(tail) > _TAIL_BYTES:
                        del tail[:-_TAIL_BYTES]
            else:
                tail.extend(chunk)
                if len(tail) > _TAIL_BYTES:
                    del tail[:-_TAIL_BYTES]
    except OSError:
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass
    if truncated:
        marker = b"\n...[output truncated]...\n"
        data = bytes(head) + marker + bytes(tail)
    else:
        data = bytes(head)
    result_slot.append((data.decode("utf-8", "replace"), truncated))


def read_file_tail(path: Path, max_bytes: int = 65536) -> str:
    """Read at most the last *max_bytes* bytes of a file without loading all of it."""
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - max_bytes))
            return fh.read().decode("utf-8", "replace")
    except OSError:
        return ""


def run_guarded(
    cmd: str | Sequence[str],
    *,
    shell: bool = False,
    cwd: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float | None = None,
    label: str = "task",
    memory_max_mb: int | None = None,
    swap_max_mb: int = 0,
    tasks_max: int | None = 128,
    rlimit_as_mb: int | None = None,
    rlimit_fsize_mb: int | None = None,
    max_output_bytes: int = 16 * 1024 * 1024,
) -> GuardedResult:
    """Run a command inside a memory-capped, orphan-proof scope with bounded output."""
    if shell:
        if not isinstance(cmd, str):
            raise TypeError("cmd must be a string when shell=True")
        argv: list[str] = ["/bin/sh", "-c", cmd]
    else:
        argv = [str(part) for part in cmd]

    effective_argv, unit_name = wrap_systemd_scope(
        argv,
        label=label,
        memory_max_mb=memory_max_mb,
        swap_max_mb=swap_max_mb,
        tasks_max=tasks_max,
        env=env,
    )
    # Apply RLIMIT_AS only when systemd cgroups are unavailable (so we never
    # constrain systemd-run itself or break V8/Node virtual address reservations).
    preexec = _make_rlimit_preexec(
        rlimit_as_mb=rlimit_as_mb if unit_name is None else None,
        rlimit_fsize_mb=rlimit_fsize_mb,
    )

    proc = subprocess.Popen(
        effective_argv,
        cwd=str(cwd) if cwd is not None else None,
        env=dict(env) if env is not None else None,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        preexec_fn=preexec,
    )

    stdout_slot: list[tuple[str, bool]] = []
    stderr_slot: list[tuple[str, bool]] = []
    t_out = threading.Thread(
        target=_read_stream_bounded, args=(proc.stdout, max_output_bytes, stdout_slot), daemon=True,
    )
    t_err = threading.Thread(
        target=_read_stream_bounded, args=(proc.stderr, max_output_bytes, stderr_slot), daemon=True,
    )
    t_out.start()
    t_err.start()

    timed_out = False
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        terminate_guarded_process(proc, unit_name)
        t_out.join(timeout=3.0)
        t_err.join(timeout=3.0)

    stdout_text, stdout_trunc = stdout_slot[0] if stdout_slot else ("", False)
    stderr_text, stderr_trunc = stderr_slot[0] if stderr_slot else ("", False)
    returncode = proc.returncode if proc.returncode is not None else -signal.SIGKILL
    # Under systemd MemoryMax + OOMPolicy=kill, kernel OOM kills with SIGKILL (-9 / 137).
    oom_killed = (not timed_out) and (
        returncode in (-signal.SIGKILL, 128 + signal.SIGKILL)
        or (unit_name is None and rlimit_as_mb is not None and "MemoryError" in stderr_text)
    )
    return GuardedResult(
        returncode=returncode,
        stdout=stdout_text,
        stderr=stderr_text,
        timed_out=timed_out,
        oom_killed=oom_killed,
        stdout_truncated=stdout_trunc,
        stderr_truncated=stderr_trunc,
        unit_name=unit_name,
    )
