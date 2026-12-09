"""Regression tests for eval/process_guard.py and OOM/orphan isolation."""

from __future__ import annotations

import os
from pathlib import Path
import signal
import sys
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import patch

from eval import process_guard as guard
from eval import run_daytona_matrix as matrix
from eval.tasks.suite import EvalTask, verify_task_workspace


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_dead(pid: int, timeout_s: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.05)
    return not _pid_alive(pid)


class ProcessGuardTests(unittest.TestCase):
    def test_timeout_kills_shell_grandchild_in_fallback_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "gc.pid"
            cmd = (
                f"{sys.executable} -c \""
                f"import os, pathlib, time; "
                f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
                f"time.sleep(60)\""
            )
            with patch.dict(os.environ, {"EDGE_EVAL_DISABLE_SYSTEMD_SCOPE": "1"}):
                res = guard.run_guarded(cmd, shell=True, timeout=0.4, label="timeout-gc")
            self.assertTrue(res.timed_out)
            self.assertIsNone(res.unit_name)
            self.assertTrue(pid_file.is_file())
            gc_pid = int(pid_file.read_text().strip())
            self.assertTrue(_wait_dead(gc_pid), f"grandchild {gc_pid} survived timeout")

    @unittest.skipUnless(guard.systemd_scope_available(), "systemd user scopes unavailable")
    def test_systemd_scope_kills_detached_grandchild_after_normal_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "detached.pid"
            script = (
                "import pathlib, subprocess, sys, time; "
                f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True); "
                f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid)); "
                "time.sleep(0.1)"
            )
            res = guard.run_guarded(
                [sys.executable, "-c", script],
                timeout=5.0,
                label="detached-gc",
                memory_max_mb=128,
            )
            self.assertFalse(res.timed_out)
            self.assertEqual(res.returncode, 0)
            self.assertIsNotNone(res.unit_name)
            gc_pid = int(pid_file.read_text().strip())
            self.assertTrue(_wait_dead(gc_pid), f"detached grandchild {gc_pid} survived scope teardown")

    @unittest.skipUnless(guard.systemd_scope_available(), "systemd user scopes unavailable")
    def test_systemd_scope_enforces_memory_max_without_affecting_parent(self):
        res = guard.run_guarded(
            [sys.executable, "-c", "buf = bytearray(200 * 1024 * 1024); print(len(buf))"],
            timeout=10.0,
            label="oom-test",
            memory_max_mb=64,
        )
        self.assertFalse(res.timed_out)
        self.assertTrue(res.oom_killed, f"expected oom_killed, got rc={res.returncode} stderr={res.stderr!r}")
        self.assertIn(res.returncode, (-signal.SIGKILL, 128 + signal.SIGKILL))

    def test_rlimit_as_fallback_stops_memory_bomb(self):
        with patch.dict(os.environ, {"EDGE_EVAL_DISABLE_SYSTEMD_SCOPE": "1"}):
            res = guard.run_guarded(
                [sys.executable, "-c", "buf = bytearray(300 * 1024 * 1024); print(len(buf))"],
                timeout=10.0,
                label="rlimit-oom",
                rlimit_as_mb=128,
            )
        self.assertFalse(res.timed_out)
        self.assertNotEqual(res.returncode, 0)
        self.assertTrue(res.oom_killed, f"expected MemoryError/oom_killed, got rc={res.returncode} stderr={res.stderr!r}")

    def test_output_flood_is_capped_in_memory(self):
        res = guard.run_guarded(
            [sys.executable, "-c", "import sys; sys.stdout.write('A' * (3 * 1024 * 1024)); sys.stdout.write('END_MARKER')"],
            timeout=10.0,
            label="flood",
            max_output_bytes=128 * 1024,
        )
        self.assertEqual(res.returncode, 0)
        self.assertTrue(res.stdout_truncated)
        self.assertIn("END_MARKER", res.stdout)
        self.assertLess(len(res.stdout), 256 * 1024)

    def test_verify_task_workspace_handles_oom_and_timeout_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            oom_task = EvalTask(
                task_id="oom_probe",
                category="debug",
                description="oom",
                prompt="oom",
                files={},
                verify_cmd=f"{sys.executable} -c \"x = bytearray(200 * 1024 * 1024)\"",
            )
            with patch("eval.tasks.suite.DEFAULT_VERIFY_MEMORY_MB", 64):
                ok, detail = verify_task_workspace(oom_task, ws)
            self.assertFalse(ok)
            self.assertIn("memory limit", detail.lower())

    def test_run_local_eval_sweeps_orphan_children_on_nonzero_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp)
            pid_file = work_dir / "orphan.pid"
            script = (
                "import pathlib, subprocess, sys, time; "
                f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid)); "
                "time.sleep(0.1); "
                "sys.exit(1)"
            )
            with self.assertRaises(RuntimeError):
                matrix.run_local_eval(
                    [sys.executable, "-c", script],
                    work_dir,
                    Event(),
                    matrix.time.monotonic() + 10,
                    [],
                )
            gc_pid = int(pid_file.read_text().strip())
            self.assertTrue(_wait_dead(gc_pid), f"orphan {gc_pid} survived run_local_eval exit")


if __name__ == "__main__":
    unittest.main()
