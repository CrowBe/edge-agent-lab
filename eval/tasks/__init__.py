"""Deterministic local repo tasks for pi evaluation."""

from .suite import EvalTask, TASKS, setup_task_workspace, verify_task_workspace

__all__ = ["EvalTask", "TASKS", "setup_task_workspace", "verify_task_workspace"]
