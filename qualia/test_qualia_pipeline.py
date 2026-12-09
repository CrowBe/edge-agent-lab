"""Offline unit tests for the Phase 3 qualia LFM3 tuning & export suite."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import textwrap
import unittest

import numpy as np
from safetensors.numpy import load_file, save_file

from qualia.make_dus_lfm3 import build_dus_config, make_dus_hf_checkpoint
from qualia.prepare_pi_dataset import (
    DEFAULT_HARNESS_YAML,
    distill_concise_thinking,
    load_pi_harness_config,
    normalize_pi_tool_call,
    prepare_dataset_for_mode,
    verify_lfm3_masking_spans,
    write_jsonl,
)
from qualia.train_grpo_pi import (
    HELD_OUT_NEAR_DUPLICATES,
    RewardConfig,
    TrajectoryMetrics,
    compute_trajectory_reward,
    count_duplicate_tool_calls_from_pi_jsonl,
    select_tasks,
)
from qualia.rft_tasks import RFT_TASKS
from eval.tasks.suite import TASKS, setup_task_workspace, verify_task_workspace
from qualia.train_sft_pi import (
    LFM3_LORA_TARGET_MODULES,
    main as sft_main,
    validate_lfm3_dataset_rows,
)
from qualia.train_grpo_pi import main as grpo_main

REPO_ROOT = Path(__file__).resolve().parent.parent

LFM3_24L_TYPES = [
    "conv", "conv", "full_attention", "conv",
    "sliding_attention", "conv", "full_attention", "conv",
    "sliding_attention", "conv", "full_attention", "conv",
    "sliding_attention", "conv", "full_attention", "conv",
    "sliding_attention", "conv", "full_attention", "conv",
    "sliding_attention", "conv", "full_attention", "conv",
]


class TestMakeDusLfm3(unittest.TestCase):
    def test_build_dus_config_24l_to_28l(self) -> None:
        cfg = {"model_type": "lfm3", "num_hidden_layers": 24, "layer_types": list(LFM3_24L_TYPES)}
        dus = build_dus_config(cfg, loop_start=8, loop_end=12)
        self.assertEqual(dus["num_hidden_layers"], 28)
        self.assertEqual(len(dus["layer_types"]), 28)
        self.assertEqual(dus["layer_types"][8:12], ["sliding_attention", "conv", "full_attention", "conv"])
        self.assertEqual(dus["layer_types"][12:16], ["sliding_attention", "conv", "full_attention", "conv"])
        self.assertEqual(dus["layer_types"][16:], LFM3_24L_TYPES[12:])

    def test_make_dus_hf_checkpoint_remaps_and_damps_only_looped_norms(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src"
            dst = Path(td) / "dst"
            src.mkdir()
            (src / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "lfm3",
                        "architectures": ["Lfm3ForCausalLM"],
                        "num_hidden_layers": 24,
                        "layer_types": list(LFM3_24L_TYPES),
                        "use_sandwich_norm": True,
                    }
                ),
                encoding="utf-8",
            )
            (src / "modeling_lfm3.py").write_text("# stub modeling\n", encoding="utf-8")
            (src / "chat_template.jinja").write_text("{{- bos_token -}}\n", encoding="utf-8")

            tensors: dict[str, np.ndarray] = {
                "model.embed_tokens.weight": np.ones((8, 4), dtype=np.float32),
                "model.embedding_norm.weight": np.ones((4,), dtype=np.float32),
            }
            for i in range(24):
                val = float(i + 1)
                tensors[f"model.layers.{i}.operator_norm.weight"] = np.full((4,), val, dtype=np.float32)
                tensors[f"model.layers.{i}.post_operator_norm.weight"] = np.full((4,), val, dtype=np.float32)
                tensors[f"model.layers.{i}.post_ffn_norm.weight"] = np.full((4,), val, dtype=np.float32)
                tensors[f"model.layers.{i}.feed_forward.w1.weight"] = np.full((4, 4), val, dtype=np.float32)
            save_file(tensors, str(src / "model.safetensors"))

            manifest = make_dus_hf_checkpoint(src, dst, loop_start=8, loop_end=12, alpha=0.5)
            self.assertEqual(manifest["orig_layers"], 24)
            self.assertEqual(manifest["new_layers"], 28)
            # 8 looped destination layers (8..15) x 2 post norms = 16 damped tensors
            self.assertEqual(manifest["damped_tensor_count"], 16)
            self.assertTrue((dst / "modeling_lfm3.py").is_file())
            self.assertTrue((dst / "chat_template.jinja").is_file())
            self.assertTrue((dst / "dus_manifest.json").is_file())

            out = load_file(str(dst / "model.safetensors"))
            # Layer 7 untouched
            np.testing.assert_allclose(out["model.layers.7.post_operator_norm.weight"], 8.0)
            # Layer 8 (pass 1) and Layer 12 (pass 2) both come from src layer 8 (value 9.0) * 0.5 = 4.5
            np.testing.assert_allclose(out["model.layers.8.post_operator_norm.weight"], 4.5)
            np.testing.assert_allclose(out["model.layers.12.post_operator_norm.weight"], 4.5)
            np.testing.assert_allclose(out["model.layers.8.post_ffn_norm.weight"], 4.5)
            np.testing.assert_allclose(out["model.layers.12.post_ffn_norm.weight"], 4.5)
            # Non-post-norm weights in looped layers are NOT damped
            np.testing.assert_allclose(out["model.layers.8.operator_norm.weight"], 9.0)
            np.testing.assert_allclose(out["model.layers.12.feed_forward.w1.weight"], 9.0)
            # Original layer 23 (value 24.0) shifted to layer 27 untouched
            np.testing.assert_allclose(out["model.layers.27.post_operator_norm.weight"], 24.0)


class TestPreparePiDataset(unittest.TestCase):
    def test_legacy_edit_upgrade_and_dict_args(self) -> None:
        tc, ok = normalize_pi_tool_call(
            "edit",
            '{"path": "a.py", "oldText": "x = 1", "newText": "x = 2"}',
            call_id="c1",
        )
        self.assertTrue(ok)
        assert tc is not None
        self.assertIsInstance(tc["function"]["arguments"], dict)
        self.assertEqual(tc["function"]["arguments"]["edits"], [{"oldText": "x = 1", "newText": "x = 2"}])

        bad_tc, bad_ok = normalize_pi_tool_call("bash", "{not json")
        self.assertFalse(bad_ok)
        self.assertIsNone(bad_tc)

    def test_prepare_both_modes_from_pi_v3_and_openai_traces(self) -> None:
        cfg = load_pi_harness_config(DEFAULT_HARNESS_YAML)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Native pi v3 session with branch + thinking + legacy edit
            v3_path = root / "session1.jsonl"
            v3_records = [
                {"type": "session", "version": 3, "id": "s1"},
                {"type": "message", "id": "m1", "parentId": None, "message": {"role": "user", "content": [{"type": "text", "text": "Fix bug in app.py"}]}},
                {"type": "message", "id": "m2", "parentId": "m1", "message": {
                    "role": "assistant",
                    "stopReason": "toolUse",
                    "content": [
                        {"type": "thinking", "thinking": "First inspect app.py carefully. " + ("detail " * 200)},
                        {"type": "toolCall", "id": "t1", "name": "read", "arguments": {"path": "app.py"}},
                    ],
                }},
                {"type": "message", "id": "m3", "parentId": "m2", "message": {"role": "toolResult", "toolCallId": "t1", "toolName": "read", "content": [{"type": "text", "text": "x = 1\n"}]}},
                {"type": "message", "id": "m4", "parentId": "m3", "message": {
                    "role": "assistant",
                    "stopReason": "stop",
                    "content": [{"type": "text", "text": "<think>Done</think>Updated app.py cleanly."}],
                }},
            ]
            v3_path.write_text("\n".join(json.dumps(r) for r in v3_records) + "\n", encoding="utf-8")

            # 2. Slash-only session (should be dropped)
            slash_path = root / "slash.jsonl"
            slash_path.write_text(
                json.dumps({"messages": [{"role": "user", "content": "/exit"}, {"role": "assistant", "content": "bye"}]}) + "\n",
                encoding="utf-8",
            )

            # 3. Error stop session (should be dropped)
            err_path = root / "err.jsonl"
            err_path.write_text(
                json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "err", "stopReason": "error"}]}) + "\n",
                encoding="utf-8",
            )

            train_off, val_off, stats_off = prepare_dataset_for_mode(
                [v3_path, slash_path, err_path],
                cfg,
                thinking_mode="off",
                max_think_chars=120,
                max_estimated_tokens=6144,
                val_ratio=0.15,
                seed=3407,
            )
            self.assertEqual(stats_off.kept, 1)
            self.assertEqual(stats_off.dropped_slash_only, 1)
            self.assertEqual(stats_off.dropped_error_stop, 1)
            all_off = train_off + val_off
            self.assertEqual(all_off[0]["thinking_mode"], "off")
            self.assertFalse(all_off[0]["preserve_thinking"])
            validate_lfm3_dataset_rows(all_off, "off")

            train_c, val_c, _ = prepare_dataset_for_mode(
                [v3_path],
                cfg,
                thinking_mode="concise",
                max_think_chars=120,
                max_estimated_tokens=6144,
                val_ratio=0.15,
                seed=3407,
            )
            all_c = train_c + val_c
            validate_lfm3_dataset_rows(all_c, "concise")
            assistant_msgs = [m for m in all_c[0]["messages"] if m["role"] == "assistant"]
            self.assertTrue(len(assistant_msgs[0]["reasoning_content"]) <= 120)
            self.assertTrue(len(assistant_msgs[0]["reasoning_content"]) > 0)
            self.assertEqual(assistant_msgs[1]["content"], "Updated app.py cleanly.")

            # SFT dry-run CLI validation
            train_file = root / "concise_train.jsonl"
            write_jsonl(train_file, all_c)
            rc = sft_main([
                "--model", "LiquidAI/LFM3-1.7B",
                "--train-jsonl", str(train_file),
                "--output-dir", str(root / "sft_out"),
                "--thinking-mode", "concise",
                "--dry-run",
            ])
            self.assertEqual(rc, 0)

    def test_distill_and_masking_verifier(self) -> None:
        distilled = distill_concise_thinking("First sentence. Second sentence. " + "word " * 100, max_chars=40)
        self.assertLessEqual(len(distilled), 40)
        rendered = (
            "<|startoftext|><|im_start|>system\nSys<|im_end|>\n"
            "<|im_start|>user\nFix bug<|im_end|>\n"
            "<|im_start|>assistant\n<think>Plan</think><tool_call>\n<function=read>\n</function>\n</tool_call><|im_end|>\n"
            "<|im_start|>tool\n<tool_response>\ncontent\n</tool_response><|im_end|>\n"
            "<|im_start|>assistant\n<think></think>Fixed.<|im_end|>\n"
        )
        ok, errs, ratio = verify_lfm3_masking_spans(rendered)
        self.assertTrue(ok, errs)
        self.assertGreater(ratio, 0.0)

        leaked = rendered.replace("Fixed.", "<tool_response>oops</tool_response>")
        ok_bad, errs_bad, _ = verify_lfm3_masking_spans(leaked)
        self.assertFalse(ok_bad)
        self.assertTrue(errs_bad)


class TestGrpoAndExport(unittest.TestCase):
    def test_lfm3_lora_modules_include_o_proj_and_gate_proj(self) -> None:
        self.assertIn("o_proj", LFM3_LORA_TARGET_MODULES)
        self.assertIn("gate_proj", LFM3_LORA_TARGET_MODULES)
        self.assertIn("in_proj", LFM3_LORA_TARGET_MODULES)
        self.assertIn("out_proj", LFM3_LORA_TARGET_MODULES)

    def test_grpo_reward_shaping_and_duplicate_counting(self) -> None:
        cfg = RewardConfig(thinking_mode="concise", max_think_chars=100)
        clean_pass = compute_trajectory_reward(
            TrajectoryMetrics(True, False, 4, 0, 0, False, 80, True), cfg
        )
        self.assertEqual(clean_pass.total, 1.0)

        spiral_fail = compute_trajectory_reward(
            TrajectoryMetrics(False, True, 25, 10, 8, True, 500, True), cfg
        )
        # 0 - 0.30 (capped) - 0.15 (malformed) - 0.10 (think) - 0.20 (timeout) = -0.75
        self.assertEqual(spiral_fail.total, -0.75)

        off_cfg = RewardConfig(thinking_mode="off")
        leaked_think = compute_trajectory_reward(
            TrajectoryMetrics(True, False, 2, 0, 0, False, 20, True), off_cfg
        )
        self.assertEqual(leaked_think.total, 0.9)

        events = [
            {"type": "message_end", "message": {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "Check file"},
                {"type": "toolCall", "name": "read", "arguments": {"path": "a.py"}},
            ]}},
            {"type": "message_end", "message": {"role": "assistant", "content": [
                {"type": "toolCall", "name": "read", "arguments": {"path": "a.py"}},
            ]}},
        ]
        dups, malformed, max_len, any_th = count_duplicate_tool_calls_from_pi_jsonl(
            "\n".join(json.dumps(e) for e in events)
        )
        self.assertEqual(dups, 1)
        self.assertFalse(malformed)
        self.assertEqual(max_len, len("Check file"))
        self.assertTrue(any_th)

    def test_grpo_dry_run_and_export_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rc = grpo_main([
                "--model", "LiquidAI/LFM3-1.7B",
                "--output-dir", str(root / "grpo_out"),
                "--tasks", "rft_11", "rft_15", "rft_18",
                "--dry-run",
            ])
            self.assertEqual(rc, 0)

            ckpt = root / "lora_ckpt"
            ckpt.mkdir()
            (ckpt / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": "LiquidAI/LFM3-1.7B"}),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [
                    "bash",
                    str(REPO_ROOT / "qualia/export_gguf.sh"),
                    "--checkpoint", str(ckpt),
                    "--out-dir", str(root / "gguf_out"),
                    "--name", "LFM3-test",
                    "--quants", "Q8_0 Q4_K_M Q4_0",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("Detected LoRA adapter", proc.stdout)
            self.assertIn("LFM3-test-Q8_0.gguf", proc.stdout)
            self.assertIn("LFM3-test-Q4_K_M.gguf", proc.stdout)
            self.assertIn("LFM3-test-Q4_0.gguf", proc.stdout)

    def test_grpo_uses_training_bank_not_held_out_ids(self) -> None:
        selected = select_tasks(None)
        ids = [task.task_id for task in selected]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {task.task_id for task in RFT_TASKS} - HELD_OUT_NEAR_DUPLICATES)
        self.assertFalse(set(ids) & {task.task_id for task in TASKS})
        with self.assertRaisesRegex(ValueError, "No tasks matched"):
            select_tasks(["11_fix_cache_lru"])
        for task_id in HELD_OUT_NEAR_DUPLICATES:
            with self.assertRaisesRegex(ValueError, "No tasks matched"):
                select_tasks([task_id])

    def test_grpo_training_is_blocked_before_creating_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            output = Path(td) / "grpo_out"
            with self.assertRaisesRegex(RuntimeError, "rewards currently come from independent"):
                grpo_main(["--model", "LiquidAI/LFM3-1.7B", "--output-dir", str(output)])
            self.assertFalse(output.exists())

    def test_pilot_task_verifiers_reject_starters_and_accept_solutions(self) -> None:
        solutions = {
            "rft_03_ring_buffer": (
                "src/ring.py",
                """
                from collections import deque

                class RingBuffer:
                    def __init__(self, capacity):
                        if capacity <= 0:
                            raise ValueError("capacity must be positive")
                        self.items = deque(maxlen=capacity)

                    def push(self, item):
                        self.items.append(item)

                    def pop(self):
                        return self.items.popleft()

                    def to_list(self):
                        return list(self.items)

                    def __len__(self):
                        return len(self.items)
                """,
            ),
            "rft_22_rle_codec": (
                "src/rle.py",
                r"""
                from itertools import groupby

                def encode(s):
                    out = []
                    for char, group in groupby(s):
                        count = sum(1 for _ in group)
                        out.append((str(count) if count > 1 else "") +
                                   ("\\" if char.isdigit() or char == "\\" else "") + char)
                    return "".join(out)

                def decode(s):
                    out = []
                    i = 0
                    while i < len(s):
                        start = i
                        while i < len(s) and s[i].isdigit():
                            i += 1
                        count = int(s[start:i]) if i > start else 1
                        if i == len(s):
                            raise ValueError("missing character")
                        if s[i] == "\\":
                            i += 1
                            if i == len(s):
                                raise ValueError("incomplete escape")
                        out.append(s[i] * count)
                        i += 1
                    return "".join(out)
                """,
            ),
        }
        tasks = {task.task_id: task for task in select_tasks(None)}
        for task_id, (path, solution) in solutions.items():
            with self.subTest(task=task_id), tempfile.TemporaryDirectory() as td:
                workspace = Path(td)
                task = tasks[task_id]
                setup_task_workspace(task, workspace)
                passed, detail = verify_task_workspace(task, workspace)
                self.assertFalse(passed, detail)
                (workspace / path).write_text(textwrap.dedent(solution), encoding="utf-8")
                passed, detail = verify_task_workspace(task, workspace)
                self.assertTrue(passed, detail)


if __name__ == "__main__":
    unittest.main()
