#!/usr/bin/env python3
"""Prepare verified `pi` SFT datasets for LiquidAI/LFM3-1.7B (`thinking=off` & `concise`).

Reuses canonical `pi` v3 tool schemas, system prompt, and curated `harness-hub`
trace manifests from `~/Development/harness-tuning/configs/harnesses/pi.yaml`
(with a standalone fallback for cloud training nodes), plus optional local `pi`
sessions, seed trajectories, and Cortheon rescue logs.

Every emitted record satisfies `LiquidAI/LFM3-1.7B`'s `chat_template.jinja`:
- `tool_calls[].function.arguments` is always a parsed `dict` (never a JSON string).
- `thinking=off` emits `reasoning_content=""` (renders `<think></think>`).
- `thinking=concise` caps `reasoning_content` to `max_think_chars` (default 900 chars
  ≈ 200–256 tokens) on clean sentence/line boundaries and sets `preserve_thinking=True`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import glob
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HARNESS_YAML = Path.home() / "Development/harness-tuning/configs/harnesses/pi.yaml"
DEFAULT_SEED_JSONL = Path.home() / "Development/harness-tuning/data/seed/pi_seed_trajectories.jsonl"

THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
SLASH_ONLY_RE = re.compile(r"^/[a-zA-Z0-9_-]+(?:\s.*)?$")


@dataclass(frozen=True)
class FilterStats:
    raw_files: int = 0
    raw_records: int = 0
    kept: int = 0
    dropped_malformed: int = 0
    dropped_error_stop: int = 0
    dropped_slash_only: int = 0
    dropped_short: int = 0
    dropped_too_long: int = 0
    dropped_duplicate: int = 0


def load_pi_harness_config(harness_yaml: Path) -> dict[str, Any]:
    path = harness_yaml.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"pi harness config not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data.get("tools"):
        raise ValueError(f"Invalid pi harness YAML (missing tools): {path}")
    return data


def coerce_arguments_dict(raw_args: Any) -> tuple[dict[str, Any] | None, bool]:
    """Return `(args_dict, is_valid)` guaranteeing a dict for LFM3's Jinja template."""
    if raw_args is None or raw_args == "":
        return {}, True
    if isinstance(raw_args, dict):
        return raw_args, True
    if isinstance(raw_args, str):
        text = raw_args.strip()
        if not text:
            return {}, True
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return None, False
        if isinstance(parsed, dict):
            return parsed, True
        return None, False
    return None, False


def normalize_pi_tool_call(name: str, raw_args: Any, call_id: str | None = None) -> tuple[dict[str, Any] | None, bool]:
    """Normalize tool call to pi v3 schema and LFM3 dict-arguments contract."""
    norm_name = str(name).strip()
    if not norm_name:
        return None, False
    norm_args, valid = coerce_arguments_dict(raw_args)
    if not valid or norm_args is None:
        return None, False

    # Upgrade legacy pi `edit(path, oldText, newText)` -> pi v3 `edit(path, edits=[...])`
    if (
        norm_name == "edit"
        and "edits" not in norm_args
        and "oldText" in norm_args
        and "newText" in norm_args
    ):
        norm_args = {
            "path": norm_args.get("path", ""),
            "edits": [
                {
                    "oldText": norm_args["oldText"],
                    "newText": norm_args["newText"],
                }
            ],
        }

    # Validate required fields for canonical pi tools
    if norm_name == "read" and not isinstance(norm_args.get("path"), str):
        return None, False
    if norm_name == "bash" and not isinstance(norm_args.get("command"), str):
        return None, False
    if norm_name == "write" and (
        not isinstance(norm_args.get("path"), str) or not isinstance(norm_args.get("content"), str)
    ):
        return None, False
    if norm_name == "edit":
        edits = norm_args.get("edits")
        if not isinstance(norm_args.get("path"), str) or not isinstance(edits, list) or not edits:
            return None, False
        if any(
            not isinstance(e, dict) or "oldText" not in e or "newText" not in e
            for e in edits
        ):
            return None, False

    entry: dict[str, Any] = {
        "type": "function",
        "function": {
            "name": norm_name,
            "arguments": norm_args,
        },
    }
    if call_id:
        entry["id"] = str(call_id)
    return entry, True


def distill_concise_thinking(text: str, max_chars: int = 900) -> str:
    """Trim teacher reasoning to a clean, bounded concise thought block."""
    cleaned = re.sub(r"\n{3,}", "\n\n", (text or "").strip())
    if not cleaned:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned

    # Prefer cutting at a paragraph or sentence boundary inside the last 35% of budget
    window = cleaned[:max_chars]
    min_cut = int(max_chars * 0.65)
    for sep in ("\n\n", "\n", ". ", "; ", " "):
        idx = window.rfind(sep)
        if idx >= min_cut:
            cut = window[: idx + (1 if sep == ". " else 0)].rstrip()
            return cut
    return window.rstrip()


def split_raw_think_tags(content: str) -> tuple[str, str]:
    """Extract inline `<think>...</think>` blocks from text content."""
    thoughts: list[str] = []

    def _collect(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if inner:
            thoughts.append(inner)
        return ""

    visible = THINK_TAG_RE.sub(_collect, content or "").strip()
    return visible, "\n".join(thoughts).strip()


def truncate_tool_output(content: str, max_chars: int = 12000) -> str:
    if len(content) <= max_chars:
        return content
    head = int(max_chars * 0.7)
    tail = max_chars - head - 48
    return (
        content[:head].rstrip()
        + "\n...[truncated tool output]...\n"
        + (content[-tail:].lstrip() if tail > 0 else "")
    )


def _extract_pi_blocks(content: Any) -> tuple[str, str, list[dict[str, Any]], bool]:
    """Extract `(visible_text, thinking_text, tool_calls, valid)` from pi/Anthropic/OpenAI content."""
    if content is None:
        return "", "", [], True
    if isinstance(content, str):
        visible, inline_think = split_raw_think_tags(content)
        return visible, inline_think, [], True
    if not isinstance(content, list):
        return str(content), "", [], True

    text_parts: list[str] = []
    think_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []

    for block in content:
        if isinstance(block, str):
            vis, th = split_raw_think_tags(block)
            if vis:
                text_parts.append(vis)
            if th:
                think_parts.append(th)
            continue
        if not isinstance(block, dict):
            continue
        btype = block.get("type", "")
        if btype in ("text", "output_text", "input_text"):
            vis, th = split_raw_think_tags(str(block.get("text") or ""))
            if vis:
                text_parts.append(vis)
            if th:
                think_parts.append(th)
        elif btype in ("thinking", "reasoning"):
            thought = block.get("thinking") or block.get("text") or block.get("summary") or ""
            if thought:
                think_parts.append(str(thought).strip())
        elif btype in ("toolCall", "tool_call", "tool_use"):
            name = block.get("name") or block.get("function", {}).get("name")
            raw_args = (
                block.get("arguments")
                if "arguments" in block
                else block.get("input", block.get("function", {}).get("arguments", {}))
            )
            tc, ok = normalize_pi_tool_call(str(name or ""), raw_args, call_id=block.get("id"))
            if not ok or tc is None:
                return "", "", [], False
            tool_calls.append(tc)

    return "\n".join(text_parts).strip(), "\n".join(think_parts).strip(), tool_calls, True


def _reconstruct_pi_v3_branch(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    last_msg_id: str | None = None
    for rec in records:
        rid = rec.get("id")
        if rid:
            by_id[str(rid)] = rec
        if rec.get("type") == "message" and rid:
            last_msg_id = str(rid)
    if not last_msg_id:
        return records

    chain: list[dict[str, Any]] = []
    seen: set[str] = set()
    cur: str | None = last_msg_id
    while cur and cur in by_id and cur not in seen:
        seen.add(cur)
        node = by_id[cur]
        chain.append(node)
        parent = node.get("parentId")
        cur = str(parent) if parent else None
    chain.reverse()
    return chain


def parse_pi_session_records(
    records: list[dict[str, Any]],
    *,
    source: str,
    drop_error_stop_reasons: set[str],
    max_tool_response_chars: int,
) -> tuple[list[dict[str, Any]], str | None]:
    """Parse either a pi v3 session tree or OpenAI-messages trajectory into normalized messages.

    Returns `(messages, drop_reason)`.
    """
    if not records:
        return [], "empty"

    # Case A: OpenAI-style record `{"messages": [...]}` (seed JSONL or Cortheon trace)
    if len(records) == 1 and isinstance(records[0].get("messages"), list):
        raw_msgs = records[0]["messages"]
        out: list[dict[str, Any]] = []
        for msg in raw_msgs:
            if not isinstance(msg, dict):
                return [], "malformed"
            role = str(msg.get("role") or "").strip()
            if role not in ("system", "user", "assistant", "tool"):
                continue
            if role == "system":
                continue  # Canonical pi system prompt is injected uniformly
            if role == "assistant":
                stop_reason = str(msg.get("stopReason") or msg.get("finish_reason") or "").lower()
                if stop_reason in drop_error_stop_reasons:
                    return [], "error_stop"
                vis, inline_think, block_tcs, ok = _extract_pi_blocks(msg.get("content"))
                if not ok:
                    return [], "malformed"
                explicit_think = str(
                    msg.get("reasoning_content")
                    or msg.get("thinking")
                    or msg.get("reasoning")
                    or ""
                ).strip()
                combined_think = "\n".join(t for t in (explicit_think, inline_think) if t).strip()
                tcs: list[dict[str, Any]] = list(block_tcs)
                for raw_tc in msg.get("tool_calls") or []:
                    if not isinstance(raw_tc, dict):
                        return [], "malformed"
                    fn = raw_tc.get("function") if isinstance(raw_tc.get("function"), dict) else raw_tc
                    tc, tc_ok = normalize_pi_tool_call(
                        str(fn.get("name") or ""),
                        fn.get("arguments"),
                        call_id=raw_tc.get("id"),
                    )
                    if not tc_ok or tc is None:
                        return [], "malformed"
                    tcs.append(tc)
                entry: dict[str, Any] = {"role": "assistant", "content": vis, "reasoning_content": combined_think}
                if tcs:
                    entry["tool_calls"] = tcs
                out.append(entry)
            elif role == "tool":
                vis, _, _, ok = _extract_pi_blocks(msg.get("content"))
                if not ok:
                    return [], "malformed"
                tool_entry: dict[str, Any] = {
                    "role": "tool",
                    "content": truncate_tool_output(vis, max_tool_response_chars),
                }
                if msg.get("tool_call_id"):
                    tool_entry["tool_call_id"] = str(msg["tool_call_id"])
                if msg.get("name"):
                    tool_entry["name"] = str(msg["name"])
                out.append(tool_entry)
            else:  # user
                vis, _, _, ok = _extract_pi_blocks(msg.get("content"))
                if not ok:
                    return [], "malformed"
                out.append({"role": "user", "content": vis})
        return out, None

    # Case B: Native pi v3 session JSONL (append-only tree with `type == "message"`)
    branch = _reconstruct_pi_v3_branch(records)
    out = []
    for rec in branch:
        if rec.get("type") != "message":
            continue
        msg = rec.get("message")
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "").strip()
        if role == "user":
            vis, _, _, ok = _extract_pi_blocks(msg.get("content"))
            if not ok:
                return [], "malformed"
            if vis:
                out.append({"role": "user", "content": vis})
        elif role == "assistant":
            stop_reason = str(msg.get("stopReason") or "").lower()
            if stop_reason in drop_error_stop_reasons:
                return [], "error_stop"
            vis, think, tcs, ok = _extract_pi_blocks(msg.get("content"))
            if not ok:
                return [], "malformed"
            if not vis and not tcs:
                continue
            entry = {"role": "assistant", "content": vis, "reasoning_content": think}
            if tcs:
                entry["tool_calls"] = tcs
            out.append(entry)
        elif role in ("toolResult", "tool"):
            vis, _, _, ok = _extract_pi_blocks(msg.get("content"))
            if not ok:
                return [], "malformed"
            tool_entry = {
                "role": "tool",
                "content": truncate_tool_output(vis, max_tool_response_chars),
            }
            tc_id = msg.get("toolCallId") or msg.get("tool_call_id")
            if tc_id:
                tool_entry["tool_call_id"] = str(tc_id)
            tname = msg.get("toolName") or msg.get("name")
            if tname:
                tool_entry["name"] = str(tname)
            out.append(tool_entry)
    return out, None


def format_for_lfm3(
    messages: list[dict[str, Any]],
    *,
    system_prompt: str,
    tools: list[dict[str, Any]],
    thinking_mode: str,
    max_think_chars: int = 900,
) -> dict[str, Any]:
    """Apply LFM3 thinking policy and attach canonical system prompt + tools."""
    if thinking_mode not in ("off", "concise"):
        raise ValueError(f"thinking_mode must be 'off' or 'concise', got {thinking_mode!r}")

    formatted: list[dict[str, Any]] = [{"role": "system", "content": system_prompt.strip()}]
    for msg in messages:
        role = msg["role"]
        if role == "assistant":
            raw_think = str(msg.get("reasoning_content") or "")
            reasoning = "" if thinking_mode == "off" else distill_concise_thinking(raw_think, max_think_chars)
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": str(msg.get("content") or ""),
                "reasoning_content": reasoning,
            }
            if msg.get("tool_calls"):
                entry["tool_calls"] = msg["tool_calls"]
            formatted.append(entry)
        else:
            formatted.append(dict(msg))

    return {
        "thinking_mode": thinking_mode,
        "preserve_thinking": thinking_mode == "concise",
        "enable_thinking": thinking_mode == "concise",
        "tools": tools,
        "messages": formatted,
    }


def estimate_tokens(record: dict[str, Any]) -> int:
    """Fast character-based token estimate (~3.6 chars/tok for code + JSON)."""
    blob = json.dumps(record.get("messages", []), ensure_ascii=False)
    tools_blob = json.dumps(record.get("tools", []), ensure_ascii=False)
    return max(1, int((len(blob) + len(tools_blob)) / 3.6))


def verify_lfm3_masking_spans(rendered_text: str) -> tuple[bool, list[str], float]:
    """Verify LFM3 `<|im_start|>` turn headers isolate loss strictly to assistant spans.

    Returns `(valid, errors, unmasked_ratio)`.
    """
    errors: list[str] = []
    if not rendered_text:
        return False, ["Empty rendered text"], 0.0

    pattern = re.compile(r"<\|im_start\|>(system|user|assistant|tool)\n(.*?)<\|im_end\|>\n?", re.DOTALL)
    matches = list(pattern.finditer(rendered_text))
    if not matches:
        return False, ["No <|im_start|>role...<|im_end|> blocks found"], 0.0

    assistant_chars = 0
    assistant_count = 0
    for m in matches:
        role = m.group(1)
        body = m.group(2)
        if role == "assistant":
            assistant_count += 1
            assistant_chars += len(body)
            if "<tool_response>" in body or "</tool_response>" in body:
                errors.append("Tool response leaked into assistant span")
            if "<|im_start|>user\n" in body or "<|im_start|>tool\n" in body:
                errors.append("Non-assistant turn header leaked into assistant span")

    if assistant_count == 0:
        errors.append("No assistant spans found")
    ratio = assistant_chars / max(1, len(rendered_text))
    if ratio <= 0.0 or ratio >= 0.99:
        errors.append(f"Suspicious unmasked ratio: {ratio:.3f}")
    return len(errors) == 0, errors, round(ratio, 4)


def _iter_jsonl_trajectories(path: Path) -> list[tuple[str, list[dict[str, Any]]]]:
    """Read a JSONL file as either multi-trajectory (1 JSON per line w/ `messages`) or 1 pi v3 session."""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    if not lines:
        return []

    parsed: list[dict[str, Any]] = []
    for ln in lines:
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError:
            return []
        if isinstance(obj, dict):
            parsed.append(obj)

    if not parsed:
        return []

    # OpenAI multi-row JSONL (each line has `messages`)
    if all(isinstance(row.get("messages"), list) for row in parsed):
        return [(f"{path.name}#L{idx}", [row]) for idx, row in enumerate(parsed, start=1)]

    # Single pi v3 session file
    return [(path.name, parsed)]


def discover_input_files(
    harness_cfg: dict[str, Any],
    *,
    extra_inputs: list[Path],
    cortheon_logs: list[Path],
    include_local_sessions: bool,
    fetch_hf: bool,
    hf_max_files: int | None,
    hf_cache_dir: Path,
) -> list[Path]:
    files: list[Path] = []
    ds_cfg = harness_cfg.get("dataset", {})

    if include_local_sessions:
        for pattern in ds_cfg.get("raw_log_globs") or []:
            expanded = os.path.expanduser(pattern)
            for hit in sorted(glob.glob(expanded, recursive=True)):
                p = Path(hit)
                if p.is_file():
                    files.append(p)

    # Seed files (resolve relative to harness-tuning root if present)
    ht_root = DEFAULT_HARNESS_YAML.parent.parent.parent
    for seed_rel in ds_cfg.get("seed_files") or []:
        for candidate in (Path(seed_rel).expanduser(), ht_root / seed_rel, DEFAULT_SEED_JSONL):
            if candidate.is_file():
                files.append(candidate.resolve())
                break

    for p in [*extra_inputs, *cortheon_logs]:
        resolved = p.expanduser().resolve()
        if resolved.is_dir():
            files.extend(sorted(f for f in resolved.rglob("*.jsonl") if f.is_file()))
        elif resolved.is_file():
            files.append(resolved)

    if fetch_hf:
        hf_sources = ds_cfg.get("hf_sources", {})
        manifest_cfg = hf_sources.get("harness_hub_manifest")
        # Reuse harness-tuning's fetcher when importable, else fetch directly via huggingface_hub
        try:
            sys.path.insert(0, str(ht_root))
            from harness_tuning.hf_sources import fetch_configured_hf_sources

            files.extend(fetch_configured_hf_sources(harness_cfg, hf_cache_dir, max_files=hf_max_files))
        except Exception:
            if manifest_cfg:
                from huggingface_hub import hf_hub_download

                hf_cache_dir.mkdir(parents=True, exist_ok=True)
                mpath = Path(
                    hf_hub_download(
                        repo_id=manifest_cfg["repo_id"],
                        filename=manifest_cfg["manifest_file"],
                        repo_type="dataset",
                    )
                )
                manifest = json.loads(mpath.read_text(encoding="utf-8"))
                allowed = set(manifest_cfg.get("allowed_repos") or [])
                targets: list[tuple[str, str]] = []
                for uri in manifest.get("files", []):
                    if not isinstance(uri, str) or not uri.startswith("hf://datasets/"):
                        continue
                    parts = uri[len("hf://datasets/") :].split("/")
                    if len(parts) < 3:
                        continue
                    repo_id = f"{parts[0]}/{parts[1]}"
                    fpath = "/".join(parts[2:])
                    if (not allowed or repo_id in allowed) and fpath.endswith(".jsonl"):
                        targets.append((repo_id, fpath))
                if hf_max_files:
                    targets = targets[:hf_max_files]
                for repo_id, fpath in targets:
                    dest = hf_cache_dir / repo_id.replace("/", "__") / fpath
                    if not dest.is_file():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        cached = Path(hf_hub_download(repo_id=repo_id, filename=fpath, repo_type="dataset"))
                        dest.write_bytes(cached.read_bytes())
                    files.append(dest)

    # Deduplicate paths preserving order
    seen: set[Path] = set()
    unique: list[Path] = []
    for f in files:
        rf = f.resolve()
        if rf not in seen:
            seen.add(rf)
            unique.append(rf)
    return unique


def prepare_dataset_for_mode(
    files: list[Path],
    harness_cfg: dict[str, Any],
    *,
    thinking_mode: str,
    max_think_chars: int,
    max_estimated_tokens: int,
    val_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], FilterStats]:
    ds_cfg = harness_cfg.get("dataset", {})
    system_prompt = str(harness_cfg.get("system_prompt") or "")
    tools = list(harness_cfg.get("tools") or [])
    drop_error_stops = {str(s).lower() for s in (ds_cfg.get("drop_error_stop_reasons") or ["error", "aborted"])}
    max_tool_chars = int(ds_cfg.get("max_tool_response_chars", 12000))
    min_turns = int(ds_cfg.get("min_turns", 2))

    raw_records = 0
    dropped_malformed = 0
    dropped_error_stop = 0
    dropped_slash_only = 0
    dropped_short = 0
    dropped_too_long = 0
    dropped_duplicate = 0
    seen_hashes: set[str] = set()
    kept_examples: list[dict[str, Any]] = []

    for fpath in files:
        for source_id, recs in _iter_jsonl_trajectories(fpath):
            raw_records += 1
            msgs, drop_reason = parse_pi_session_records(
                recs,
                source=source_id,
                drop_error_stop_reasons=drop_error_stops,
                max_tool_response_chars=max_tool_chars,
            )
            if drop_reason == "malformed":
                dropped_malformed += 1
                continue
            if drop_reason == "error_stop":
                dropped_error_stop += 1
                continue
            if len(msgs) < min_turns or not any(m["role"] == "assistant" for m in msgs):
                dropped_short += 1
                continue

            user_texts = [str(m.get("content") or "").strip() for m in msgs if m["role"] == "user"]
            if user_texts and all(SLASH_ONLY_RE.match(t) for t in user_texts):
                dropped_slash_only += 1
                continue

            formatted = format_for_lfm3(
                msgs,
                system_prompt=system_prompt,
                tools=tools,
                thinking_mode=thinking_mode,
                max_think_chars=max_think_chars,
            )
            est_tok = estimate_tokens(formatted)
            if est_tok > max_estimated_tokens:
                dropped_too_long += 1
                continue

            digest = hashlib.sha256(
                json.dumps(formatted["messages"], sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            if digest in seen_hashes:
                dropped_duplicate += 1
                continue
            seen_hashes.add(digest)

            formatted["id"] = f"pi_{thinking_mode}_{digest[:12]}"
            formatted["source"] = source_id
            formatted["estimated_tokens"] = est_tok
            kept_examples.append(formatted)

    rng = random.Random(seed)
    rng.shuffle(kept_examples)
    n_val = 0 if len(kept_examples) <= 1 else max(1, int(round(len(kept_examples) * val_ratio)))
    val_examples = kept_examples[:n_val]
    train_examples = kept_examples[n_val:]

    stats = FilterStats(
        raw_files=len(files),
        raw_records=raw_records,
        kept=len(kept_examples),
        dropped_malformed=dropped_malformed,
        dropped_error_stop=dropped_error_stop,
        dropped_slash_only=dropped_slash_only,
        dropped_short=dropped_short,
        dropped_too_long=dropped_too_long,
        dropped_duplicate=dropped_duplicate,
    )
    return train_examples, val_examples, stats


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--harness-yaml",
        type=Path,
        default=DEFAULT_HARNESS_YAML,
        help="Path to canonical pi.yaml (default: ~/Development/harness-tuning/configs/harnesses/pi.yaml)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "data/pi_lfm3",
        help="Output root directory (creates <thinking_mode>/{train,val}.jsonl)",
    )
    parser.add_argument(
        "--thinking-mode",
        choices=["off", "concise", "both"],
        default="both",
        help="Which LFM3 thinking dataset(s) to generate (default: both)",
    )
    parser.add_argument("--max-think-chars", type=int, default=900, help="Max chars per <think> block in concise mode")
    parser.add_argument("--max-estimated-tokens", type=int, default=6144, help="Drop traces exceeding this token estimate")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=3407, help="Deterministic split seed")
    parser.add_argument("--inputs", type=Path, nargs="*", default=[], help="Additional JSONL files or directories")
    parser.add_argument("--cortheon-logs", type=Path, nargs="*", default=[], help="Cortheon rescue trajectory JSONL paths")
    parser.add_argument("--no-local-sessions", action="store_true", help="Skip ~/.pi/agent/sessions discovery")
    parser.add_argument("--fetch-hf", action="store_true", help="Fetch curated pi traces from Hugging Face harness-hub manifest")
    parser.add_argument("--hf-max-files", type=int, default=None, help="Optional cap on HF trace files downloaded")
    parser.add_argument(
        "--hf-cache-dir",
        type=Path,
        default=REPO_ROOT / ".cache/hf_pi_traces",
        help="Cache directory for downloaded HF traces",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    harness_cfg = load_pi_harness_config(args.harness_yaml)
    files = discover_input_files(
        harness_cfg,
        extra_inputs=args.inputs,
        cortheon_logs=args.cortheon_logs,
        include_local_sessions=not args.no_local_sessions,
        fetch_hf=args.fetch_hf,
        hf_max_files=args.hf_max_files,
        hf_cache_dir=args.hf_cache_dir,
    )
    if not files:
        print("ERROR: No input trace JSONL files discovered. Pass --inputs or --fetch-hf.", file=sys.stderr)
        return 1

    modes = ["off", "concise"] if args.thinking_mode == "both" else [args.thinking_mode]
    out_root = args.out_dir.expanduser().resolve()
    summary: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "harness_yaml": str(args.harness_yaml.expanduser().resolve()),
        "input_files": len(files),
        "modes": {},
    }

    for mode in modes:
        train_rows, val_rows, stats = prepare_dataset_for_mode(
            files,
            harness_cfg,
            thinking_mode=mode,
            max_think_chars=args.max_think_chars,
            max_estimated_tokens=args.max_estimated_tokens,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
        mode_dir = out_root / mode
        write_jsonl(mode_dir / "train.jsonl", train_rows)
        write_jsonl(mode_dir / "val.jsonl", val_rows)
        summary["modes"][mode] = {
            "train_examples": len(train_rows),
            "val_examples": len(val_rows),
            "stats": stats.__dict__,
        }
        print(
            f"[prepare_pi_dataset:{mode}] files={stats.raw_files} raw={stats.raw_records} "
            f"kept={stats.kept} (train={len(train_rows)}, val={len(val_rows)}) -> {mode_dir}",
            flush=True,
        )

    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
