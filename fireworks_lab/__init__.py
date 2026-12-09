"""Fireworks Serverless Training prep and runner utilities for Inkling 2 + pi."""

from __future__ import annotations

import os
from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = REPO_ROOT / ".env"
FIREWORKS_SERVERLESS_URL = "https://api.fireworks.ai/training/v1/serverless"
FIREWORKS_GATEWAY_URL = "https://api.fireworks.ai"

INKLING2_VARIANTS: dict[str, dict[str, str]] = {
    "mini": {
        "base_model": "accounts/fireworks/models/inkling-2-mini",
        "tokenizer_model": "thinkingmachines/Inkling-2-Mini",
        "display_name": "Inkling 2 Mini (26.4B / 3.4B active, looped MoE)",
    },
    "small": {
        "base_model": "accounts/fireworks/models/inkling-2-small",
        "tokenizer_model": "thinkingmachines/Inkling-2-Small",
        "display_name": "Inkling 2 Small (594B / 17B active, looped MoE)",
    },
}

INKLING2_RENDERERS: dict[str, str] = {
    "concise": "inkling2",
    "off": "inkling2_disable_thinking",
}

_KEY_LINE_RE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")


def read_env_value(key: str, env_file: Path = DEFAULT_ENV_FILE) -> str:
    """Read a single key from process env or `.env` without executing shell code."""
    existing = os.environ.get(key, "").strip()
    if existing:
        return existing
    if not env_file.is_file():
        return ""

    value = ""
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _KEY_LINE_RE.match(line)
        if not match or match.group(1) != key:
            continue
        raw_val = match.group(2).strip()
        if raw_val and raw_val[0] in ("'", '"') and raw_val[-1:] == raw_val[0] and len(raw_val) >= 2:
            raw_val = raw_val[1:-1]
        else:
            raw_val = re.sub(r"\s+#.*$", "", raw_val).strip()
        value = raw_val
    return value


def load_fireworks_env(env_file: Path = DEFAULT_ENV_FILE) -> dict[str, str]:
    """Load `FIREWORKS_API_KEY` and `FIREWORKS_TRAINING_TIER` into `os.environ` safely."""
    loaded: dict[str, str] = {}
    for key in ("FIREWORKS_API_KEY", "FIREWORKS_TRAINING_TIER"):
        val = read_env_value(key, env_file=env_file)
        if val:
            os.environ[key] = val
            loaded[key] = val
    return loaded
