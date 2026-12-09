"""Offline tests for the Daytona matrix runner and its evaluator integration."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from eval import run_daytona_matrix as matrix
from eval import run_eval


def cli_args(*flags):
    return matrix.build_parser().parse_args(flags)


def option(argv, name):
    return argv[argv.index(name) + 1]


def golden_payload():
    return {
        "golden_set": {
            "exit_code": 1,
            "wall_s": 30.1,
            "stderr_tail": "Golden Set has failing cases",
            "stdout_tail": "",
            "json_summaries": {
                "12-02-175305/summary.json": {
                    "models": [{
                        "status": "failed",
                        "passed_cases": 12,
                        "applicable_tasks": 14,
                        "accuracy_percent": 85.71,
                        "task_results": ["sample transcripts are not persisted"],
                    }],
                },
            },
        },
        "t_eval": {
            "exit_code": 0,
            "wall_s": 10.0,
            "stderr_tail": "",
            "stdout_tail": "",
            "json_summaries": {"some_dir/summary.json": {"models": [{"accuracy": 73.25}]}},
        },
    }


class ConfigTests(unittest.TestCase):
    def test_default_preset(self):
        targets = matrix.load_targets(None)
        self.assertEqual(
            [(target.label, target.thinking, target.reasoning_budget, target.pi_thinking) for target in targets],
            [
                ("lfm3_24l_qad_q4_0_off", "off", 0, "off"),
                ("lfm3_24l_qad_q4_0_concise", "concise", 256, "low"),
                ("lfm3_24l_q8_0_off", "off", 0, "off"),
                ("lfm3_28l_dus_qad_q4_0_off", "off", 0, "off"),
            ],
        )
        vanilla = matrix.resolve_model(targets[0].model)
        dus = matrix.resolve_model(targets[3].model)
        self.assertEqual(vanilla.url, f"{matrix.HF_BASE}/LFM3-1.7B-QAD-Q4_0.gguf")
        self.assertEqual(dus.url, vanilla.url)
        self.assertFalse(vanilla.dus)
        self.assertTrue(dus.dus)
        self.assertTrue(dus.model_path.endswith("LFM3-1.7B-DUS28L-QAD-Q4_0.gguf"))
        for quant in ("q4_k_m", "q8_0"):
            with self.subTest(quant=quant):
                self.assertFalse(matrix.resolve_model(f"lfm3-24l-{quant}").dus)
                self.assertTrue(matrix.resolve_model(f"lfm3-28l-dus-{quant}").dus)

    def test_json_local_paths_and_resource_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for filename in ("local model.gguf", "harness.yaml", "prompt.txt"):
                (root / filename).touch()
            (root / "tokenizer").mkdir()
            cfg = root / "config.json"
            cfg.write_text(json.dumps([{
                "label": "local-q6",
                "model": "local model.gguf",
                "harness_yaml": "harness.yaml",
                "system_prompt_file": "prompt.txt",
                "tokenizer": "tokenizer",
                "threads": 12, "cpu": 10, "memory": 12.5, "disk": 24,
                "ctx_size": 32768, "max_tokens": 1024, "timeout": 10.5,
                "gbench_evals": ["t_eval"], "gbench_limit": 3,
            }]), encoding="utf-8")
            [target] = matrix.load_targets(cfg)
        self.assertEqual(target.model, str(root / "local model.gguf"))
        self.assertEqual(target.harness_yaml, str(root / "harness.yaml"))
        self.assertEqual(target.system_prompt_file, str(root / "prompt.txt"))
        self.assertEqual(target.tokenizer, str(root / "tokenizer"))
        self.assertEqual((target.threads, target.cpu, target.memory, target.disk), (12, 10, 12.5, 24))
        self.assertEqual((target.ctx_size, target.max_tokens, target.timeout), (32768, 1024, 10.5))
        self.assertEqual((target.gbench_evals, target.gbench_limit), (("t_eval",), 3))

    def test_yaml_preserves_unquoted_on_and_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "matrix.yaml"
            cfg.write_text(
                "targets:\n"
                "  - label: plain\n"
                "    model: https://example.test/model.gguf?token=example\n"
                "    thinking: off\n"
                "    pi_thinking: off\n"
                "  - label: reasoning\n"
                "    model: lfm3-24l-q4_k_m\n"
                "    thinking: on\n"
                "    pi_thinking: high\n"
                "    reasoning_budget: 512\n",
                encoding="utf-8",
            )
            plain, reasoning = matrix.load_targets(cfg)
        self.assertEqual((plain.thinking, plain.pi_thinking), ("off", "off"))
        self.assertEqual((reasoning.thinking, reasoning.pi_thinking, reasoning.reasoning_budget), ("on", "high", 512))
        self.assertEqual(matrix.resolve_model(plain.model).filename, "model.gguf")

    def test_invalid_config(self):
        base = {"label": "lfm", "model": "lfm3-24l-q8_0"}
        cases = [
            ({"label": "../escape"}, "file-safe"),
            ({"label": "matrix_summary"}, "file-safe"),
            ({"cpu": True}, "positive finite number"),
            ({"threads": 0}, "positive integer"),
            ({"max_tokens": 16384}, "per-slot"),
            ({"reasoning_budget": 1}, "reasoning_budget"),
            ({"thinking": "concise", "pi_thinking": "off"}, "pi_thinking"),
            ({"gbench_evals": ["../outside"]}, "suite names"),
            ({"model": "http://example.test/model.gguf"}, "HTTPS"),
            ({"typo": 123}, "unknown target fields"),
        ]
        for change, diagnostic in cases:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, diagnostic):
                matrix.parse_target(base | change, Path.cwd())
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "duplicates.json"
            cfg.write_text(json.dumps([base, base | {"label": "LFM"}]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate target label"):
                matrix.load_targets(cfg)


class CommandTests(unittest.TestCase):
    def test_explicit_server_and_pi_thinking_modes(self):
        cases = [
            ("off", "off", "0", False, "off"),
            ("concise", "on", "256", True, "low"),
            ("on", "on", "-1", True, "medium"),
        ]
        for thinking, flag, budget, enabled, pi_level in cases:
            with self.subTest(thinking=thinking):
                target = matrix.Target("test", "lfm3-24l-q8_0", thinking=thinking)
                argv = matrix.server_command(target, "llama-server", "/tmp/test.gguf")
                self.assertEqual(option(argv, "--reasoning"), flag)
                self.assertEqual(option(argv, "--reasoning-budget"), budget)
                self.assertEqual(json.loads(option(argv, "--chat-template-kwargs")), {"enable_thinking": enabled})
                self.assertEqual("--no-reasoning-preserve" in argv, not enabled)
                self.assertEqual(option(argv, "--ctx-size"), "32768")
                self.assertEqual(option(argv, "--parallel"), "2")
                self.assertEqual(option(argv, "-ctk"), "q8_0")
                self.assertEqual(option(argv, "-ctv"), "q8_0")
                ev = matrix.eval_command(target, cli_args(), matrix.REDACTED_ENDPOINT, Path("/tmp"))
                self.assertEqual(option(ev, "--thinking"), pi_level)
                self.assertEqual(option(ev, "--ctx-size"), "16384")
                self.assertIn("--gbench-smoke", ev)

    def test_eval_forwards_preset_independent_gbench_and_harness_flags(self):
        target = matrix.Target(
            "test", "lfm3-24l-q8_0", thinking="on", reasoning_budget=512, pi_thinking="high",
            harness_yaml="/tmp/some harness.yaml", system_prompt_file="/tmp/prompt.txt",
            tokenizer="LiquidAI/LFM3-1.7B", gbench_evals=("t_eval", "gorilla_apibench"), gbench_limit=5,
        )
        args = cli_args("--no-gbench-golden", "--skip-pi", "--tasks", "refactor", "debug")
        argv = matrix.eval_command(target, args, matrix.REDACTED_ENDPOINT, Path("/tmp"))
        self.assertEqual(option(argv, "--thinking"), "high")
        self.assertEqual(option(argv, "--harness-yaml"), "/tmp/some harness.yaml")
        self.assertEqual(option(argv, "--system-prompt-file"), "/tmp/prompt.txt")
        self.assertEqual(option(argv, "--gbench-limit"), "5")
        self.assertEqual(argv[argv.index("--gbench-evals") + 1:][:2], ["t_eval", "gorilla_apibench"])
        self.assertEqual(argv[argv.index("--tasks") + 1:][:2], ["refactor", "debug"])
        self.assertIn("--skip-pi", argv)
        self.assertIn("--no-gbench-golden", argv)

    def test_gbench_eval_thinking_respects_mode_and_golden_toggle(self):
        for mode in ("off", "low", "medium"):
            for golden in (True, False):
                with self.subTest(mode=mode, golden=golden), tempfile.TemporaryDirectory() as tmp:
                    argv = [
                        "--skip-pi", "--model", "test", "--thinking", mode,
                        "--gbench-smoke", "--gbench-evals", "t_eval", "--gbench-dir", tmp,
                    ]
                    if not golden:
                        argv.append("--no-gbench-golden")
                    with (
                        patch.object(run_eval, "http_get_json", return_value={"data": [{"id": "test"}]}),
                        patch.object(run_eval.shutil, "which", side_effect=lambda name: "gbench" if name == "gbench" else None),
                        patch.object(run_eval, "run_guarded", return_value=SimpleNamespace(
                            returncode=0, stdout="", stderr="", timed_out=False, oom_killed=False,
                        )) as process,
                        redirect_stdout(io.StringIO()),
                    ):
                        self.assertEqual(run_eval.main(argv), 0)
                    commands = [call.args[0] for call in process.call_args_list]
                    self.assertEqual(len(commands), 2 if golden else 1)
                    self.assertEqual(any("--golden-only" in command for command in commands), golden)
                    self.assertTrue(all(("--eval-thinking" in command) == (mode != "off") for command in commands))

    def test_cost_is_linear_in_actual_wall_time(self):
        self.assertAlmostEqual(matrix.estimate_cost(8, 8, 3600), 0.5328)
        self.assertAlmostEqual(matrix.estimate_cost(8, 8, 90), 0.01332)
        self.assertEqual(matrix.estimate_cost(8, 8, 0), 0)


class EvaluatorTests(unittest.TestCase):
    def test_prompt_flags_precedence_and_unchanged_payload_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            harness = root / "harness.yaml"
            harness.write_text("system_prompt: |\n  Prompt from YAML\n", encoding="utf-8")
            prompt = root / "prompt.txt"
            prompt.write_text("Plain prompt\n", encoding="utf-8")
            output = root / "eval.json"
            self.assertEqual(run_eval.resolve_pi_system_prompt(harness, None), ("Prompt from YAML", str(harness)))
            self.assertEqual(run_eval.resolve_pi_system_prompt(harness, prompt), ("Plain prompt\n", str(prompt)))
            self.assertEqual(run_eval.resolve_pi_system_prompt(None, None), run_eval.load_pi_system_prompt())
            argv = [
                "--skip-pi", "--model", "test", "--out-json", str(output),
                "--harness-yaml", str(harness), "--system-prompt-file", str(prompt),
            ]
            with patch.object(run_eval, "http_get_json", return_value={}), redirect_stdout(io.StringIO()):
                self.assertEqual(run_eval.main(argv), 0)
            payload = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(set(payload), {"meta", "summary", "results", "gbench"})
        self.assertEqual(payload["meta"]["system_prompt_source"], str(prompt))
        self.assertEqual(payload["results"], [])


class ReportTests(unittest.TestCase):
    def test_report_uses_applicable_golden_cases_and_keeps_partial_results(self):
        raw = golden_payload()
        compact = matrix.compact_gbench(raw)
        self.assertEqual(matrix.gbench_diagnostics(compact, ["golden_set", "t_eval"]), [])
        self.assertNotIn("task_results", compact["golden_set"]["scores"][0])
        first = run_eval.TaskResult("inspect_readme", "inspect", True, "", 1.25, False, 0, 1, 2, 1)
        second = run_eval.TaskResult("debug_math", "debug", False, "", 9.0, True, -1, 1, 1, 0)
        targets = matrix.load_targets(None)
        runs = [
            {
                "target": asdict(targets[0]) | {"gbench_evals": ["t_eval"]},
                "sandbox": {"wall_s": 100, "estimated_cost_usd": 0.0148},
                "gbench": compact,
                "summary": run_eval.summarize_results([first]),
                "results": [asdict(first)],
                "status": "ok", "diagnostics": [],
            },
            {
                "target": asdict(targets[1]),
                "sandbox": {"wall_s": 125, "estimated_cost_usd": 0.0185},
                "gbench": {},
                "summary": run_eval.summarize_results([second]),
                "results": [asdict(second)],
                "status": "failed", "diagnostics": ["model_setup: example failure\nwith more detail"],
            },
        ]
        report = matrix.render_report(
            {"timestamp_utc": "2026-12-07T00:00:00+00:00", "wall_s": 125.0, "estimated_cost_usd": 0.0333},
            runs,
        )
        for text in (
            "Pi Pass Rate", "Tool Errors", "Reasoning Tok", "KV Cache Hit %", "gBench t_eval",
            "12/14 (85.7%)", "73.25%", "Category Pass Rates", "PASS (2tc, 1.2s)",
            "HANG (1tc, 9.0s)", "example failure with more detail", "$0.0333",
        ):
            with self.subTest(text=text):
                self.assertIn(text, report)
        self.assertIn("| `inspect_readme` | `inspect` | PASS (2tc, 1.2s) | — |", report)
        self.assertIn("| `debug_math` | `debug` | — | HANG (1tc, 9.0s) |", report)

    def test_gbench_harness_failure_withholds_partial_score(self):
        raw = golden_payload()
        golden = raw["golden_set"]
        golden["exit_code"] = 2
        golden["json_summaries"]["12-02-175305/summary.json"]["models"][0].update(
            status="error", accuracy_percent=None, harness_errors=["endpoint unavailable"],
        )
        gbench = matrix.compact_gbench(raw)
        self.assertEqual(matrix.gbench_cell({"gbench": gbench}, "golden_set"), "Error")
        self.assertEqual(
            matrix.gbench_diagnostics(gbench, ["golden_set"]),
            ["gBench golden_set exited 2 (endpoint unavailable)"],
        )


class LifecycleTests(unittest.TestCase):
    def test_dry_run_never_initializes_a_daytona_client(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "uncreated"
            with patch.object(matrix, "Daytona") as daytona, redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(matrix.main(["--dry-run", "--preset", "lfm3-baseline", "--out-dir", str(output)]), 0)
                self.assertEqual(matrix.main(["--dry-run", "--cleanup-stale"]), 0)
            daytona.assert_not_called()
            self.assertFalse(output.exists())
        for target in matrix.load_targets(None):
            self.assertIn(target.label, stdout.getvalue())
        self.assertIn("4 parallel workers", stdout.getvalue())

    def test_deletion_and_failure_isolation_with_mocked_sdk(self):
        bad = Mock(id="bad", state="started")
        good = Mock(id="good", state="started")
        token = "mock-preview-token"
        good.ports.signed_preview_link.return_value = SimpleNamespace(
            url=f"https://{token}.example.test", token=token,
        )
        old_key = "mock-api-key-to-redact"
        v2 = Mock()
        v2.create.side_effect = lambda **kw: bad if kw["name"].endswith("-bad") else good
        targets = [
            matrix.parse_target({"label": label, "model": "lfm3-24l-q8_0"}, Path.cwd())
            for label in ("bad", "good")
        ]
        args = cli_args("--no-gbench-golden", "--skip-pi", "--max-workers", "2")
        args.llama_url = "https://example.test/llama.tar.gz"
        response = {
            "meta": {"endpoint": good.ports.signed_preview_link.return_value.url},
            "summary": {}, "results": [], "gbench": None,
        }

        def setup(sandbox, *_):
            if sandbox is bad:
                raise RuntimeError(f"example engine fault {old_key}")
            return f"{matrix.REMOTE_DIR}/llama/bin/llama-server"

        with tempfile.TemporaryDirectory() as tmp:
            args.out_dir = Path(tmp)
            with (
                patch.dict(os.environ, {"DAYTONA_API_KEY": old_key}),
                patch.object(matrix, "setup_engine", side_effect=setup),
                patch.object(matrix, "acquire_model"),
                patch.object(matrix, "wait_for_server"),
                patch.object(matrix, "verify_preview") as verify,
                patch.object(matrix, "run_local_eval", return_value=response),
                redirect_stdout(io.StringIO()),
            ):
                runs = matrix.run_matrix(v2, targets, args, Event())
                matrix.write_results(args, runs, datetime.now(timezone.utc), 100.0)
            self.assertEqual({p.name for p in args.out_dir.iterdir()}, {"bad.json", "good.json", "matrix_summary.json", "report.md"})
            for path in args.out_dir.iterdir():
                contents = path.read_text(encoding="utf-8")
                self.assertNotIn(old_key, contents)
                self.assertNotIn(token, contents)
        self.assertEqual([run["status"] for run in runs], ["failed", "ok"])
        self.assertIn("engine_setup: RuntimeError: example engine fault [redacted]", runs[0]["diagnostics"])
        self.assertTrue(all(run["sandbox"]["deleted"] for run in runs))
        good.delete.assert_called_once()
        bad.delete.assert_called_once()
        good.ports.signed_preview_link.assert_called_once_with(8080, expires_in_seconds=3600)
        self.assertEqual(verify.call_args.args[0], f"https://{token}.example.test/v1")

    def test_interrupt_deletes_an_active_sandbox_once(self):
        sandbox = Mock(id="active", state="started")
        deleted = Event()
        sandbox.delete.side_effect = deleted.set
        v2 = Mock()
        v2.create.return_value = sandbox
        stop = Event()
        args = cli_args("--max-workers", "1")
        args.llama_url = "https://example.test/llama.tar.gz"

        def setup(*_):
            stop.set()
            self.assertTrue(deleted.wait(4))
            raise RuntimeError("sandbox deleted")

        with (
            patch.object(matrix, "setup_engine", side_effect=setup),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            [result] = matrix.run_matrix(v2, matrix.load_targets(None)[:1], args, stop)
        self.assertEqual(result["status"], "interrupted")
        self.assertTrue(result["sandbox"]["deleted"])
        sandbox.delete.assert_called_once()

    def test_stale_cleanup_follows_pages_and_filters_prefix(self):
        v2 = Mock()
        v2.list.side_effect = [
            SimpleNamespace(items=[SimpleNamespace(id="a", name="lfm3-eval-a")], next_cursor="next"),
            SimpleNamespace(items=[
                SimpleNamespace(id="b", name="unrelated"),
                SimpleNamespace(id="c", name="lfm3-eval-c"),
            ], next_cursor=None),
        ]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(matrix.cleanup_stale(v2, Event()), 0)
        self.assertEqual([call.kwargs for call in v2.list.call_args_list], [{}, {"cursor": "next"}])
        self.assertEqual([call.args for call in v2.delete.call_args_list], [("a",), ("c",)])

    def test_lost_create_response_reuses_idempotency_key(self):
        v2 = Mock()
        sandbox = Mock()
        v2.create.side_effect = [matrix.SandboxCreateRequestTimeoutError("test"), sandbox]
        target = matrix.load_targets(None)[0]
        self.assertIs(matrix.create_sandbox(v2, "test", target), sandbox)
        first, retry = v2.create.call_args_list
        self.assertEqual(first, retry)
        self.assertEqual(first.kwargs["idempotency_key"], "test")

    def test_eval_subprocess_excludes_daytona_api_key(self):
        script = (
            "import json, os; from pathlib import Path; "
            "assert 'DAYTONA_API_KEY' not in os.environ; "
            "Path('eval.json').write_text(json.dumps({'ok': True}))"
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"DAYTONA_API_KEY": "synthetic-api-key"}),
        ):
            result = matrix.run_local_eval(
                [sys.executable, "-c", script],
                Path(tmp), Event(), matrix.time.monotonic() + 5, ["synthetic-api-key"],
            )
        self.assertEqual(result, {"ok": True})


if __name__ == "__main__":
    unittest.main()
