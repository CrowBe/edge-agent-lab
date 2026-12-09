"""Deterministic local repository evaluation tasks for `pi` (read, bash, edit, write).

18 fast, self-contained tasks across 5 categories:
  - inspect  (3): read/search & exact extraction
  - bugfix   (5): targeted single-file bug fixes with unit tests
  - refactor (4): multi-file/multi-hunk edits and CLI flags
  - create   (3): writing new modules from specs + test suites
  - debug    (3): multi-step debugging and algorithmic edge cases

Every task runs in a fresh isolated workspace and is graded strictly by an
independent verifier (never trusting model self-report).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import subprocess
import sys
from typing import Callable, Optional

from eval.process_guard import (
    DEFAULT_FSIZE_MB,
    DEFAULT_VERIFY_MEMORY_MB,
    run_guarded,
)


@dataclass(frozen=True)
class EvalTask:
    task_id: str
    category: str
    description: str
    prompt: str
    files: dict[str, str]
    # Either a shell verify_cmd (exit 0 == pass) or exact file match check
    verify_cmd: Optional[str] = None
    expected_file: Optional[tuple[str, str]] = None
    extra_check: Optional[Callable[[Path], tuple[bool, str]]] = None
    # Hidden verification tests written ONLY after the agent finishes (prevents cheating)
    hidden_test_files: dict[str, str] = field(default_factory=dict)


def _check_no_calc_tax_symbol(ws: Path) -> tuple[bool, str]:
    for rel in ("src/billing.py", "src/invoice.py", "tests/test_billing.py"):
        text = (ws / rel).read_text(encoding="utf-8")
        if "calc_tax" in text:
            return False, f"Old name 'calc_tax' still present in {rel}"
        if "calculate_tax" not in text:
            return False, f"New name 'calculate_tax' missing in {rel}"
    return True, "renamed cleanly across all 3 files"


TASKS: list[EvalTask] = [
    # ------------------------------------------------------------------
    # Category A: File Inspection & Exact Extraction (3 tasks)
    # ------------------------------------------------------------------
    EvalTask(
        task_id="01_read_config_value",
        category="inspect",
        description="Read config/service.toml and write exact retry_budget value to ANSWER.txt",
        prompt=(
            "Read `config/service.toml`, find the value of `retry_budget` under `[worker]`, "
            "and write ONLY that integer value (no extra text) to `ANSWER.txt`."
        ),
        files={
            "config/service.toml": (
                "[service]\n"
                'name = "edge-dispatch"\n'
                "port = 8080\n\n"
                "[worker]\n"
                "concurrency = 4\n"
                "retry_budget = 7\n"
                "backoff_ms = 250\n"
            ),
            "README.md": "# Edge Dispatch\nConfiguration lives in `config/service.toml`.\n",
        },
        expected_file=("ANSWER.txt", "7"),
    ),
    EvalTask(
        task_id="02_find_symbol_line",
        category="inspect",
        description="Locate compute_backoff definition and write <relpath>:<line> to ANSWER.txt",
        prompt=(
            "Find which file under `src/` defines `def compute_backoff` and what 1-based line "
            "number that `def` statement is on. Write ONLY `<relative_path>:<line_number>` "
            "(for example `src/foo.py:12`) to `ANSWER.txt`."
        ),
        files={
            "src/alpha.py": "def helper_a(x):\n    return x + 1\n",
            "src/retry.py": (
                "\"\"\"Retry helpers.\"\"\"\n\n"
                "BASE_MS = 100\n\n"
                "def clamp(v, lo, hi):\n"
                "    return max(lo, min(hi, v))\n\n"
                "def compute_backoff(attempt: int, cap_ms: int = 5000) -> int:\n"
                "    return clamp(BASE_MS * (2 ** attempt), BASE_MS, cap_ms)\n"
            ),
            "src/beta.py": "from src.retry import compute_backoff\n",
        },
        expected_file=("ANSWER.txt", "src/retry.py:8"),
    ),
    EvalTask(
        task_id="03_count_todo_tags",
        category="inspect",
        description="Count TODO: comments in src/*.py (excluding tests/) and write integer to ANSWER.txt",
        prompt=(
            "Count the total number of lines containing `TODO:` across all `.py` files in `src/` "
            "(do NOT count files in `tests/`). Write ONLY the integer count to `ANSWER.txt`."
        ),
        files={
            "src/a.py": "# TODO: handle empty input\ndef f(x):\n    # TODO: add logging\n    return x\n",
            "src/b.py": "def g(y):\n    return y * 2  # TODO: check overflow\n",
            "src/c.py": "# Nothing pending here\nVALUE = 42\n",
            "tests/test_a.py": "# TODO: ignore this test comment\n# TODO: and this one\n",
        },
        expected_file=("ANSWER.txt", "3"),
    ),
    # ------------------------------------------------------------------
    # Category B: Targeted Single-File Bug Fixes (5 tasks)
    # ------------------------------------------------------------------
    EvalTask(
        task_id="04_fix_off_by_one",
        category="bugfix",
        description="Fix off-by-one pagination slice bug in src/pagination.py",
        prompt=(
            "Run the unit tests (`python3 -m unittest discover -s tests`), inspect `src/pagination.py`, "
            "fix the bug so all tests pass, and re-run the test suite to verify."
        ),
        files={
            "src/__init__.py": "",
            "src/pagination.py": (
                "def paginate(items: list, page: int, per_page: int) -> list:\n"
                "    \"\"\"Return 1-indexed page slice from items.\"\"\"\n"
                "    if page < 1 or per_page < 1:\n"
                "        raise ValueError('page and per_page must be >= 1')\n"
                "    start = page * per_page\n"
                "    end = start + per_page\n"
                "    return items[start:end]\n"
            ),
            "tests/test_pagination.py": (
                "import unittest\n"
                "from src.pagination import paginate\n\n"
                "class TestPagination(unittest.TestCase):\n"
                "    def test_pages(self):\n"
                "        data = [1, 2, 3, 4, 5]\n"
                "        self.assertEqual(paginate(data, 1, 2), [1, 2])\n"
                "        self.assertEqual(paginate(data, 2, 2), [3, 4])\n"
                "        self.assertEqual(paginate(data, 3, 2), [5])\n"
                "        self.assertEqual(paginate(data, 4, 2), [])\n\n"
                "    def test_invalid(self):\n"
                "        with self.assertRaises(ValueError):\n"
                "            paginate([1, 2], 0, 2)\n"
                "        with self.assertRaises(ValueError):\n"
                "            paginate([1, 2], 1, 0)\n"
            ),
        },
        verify_cmd=f"{sys.executable} -m unittest discover -s tests -v",
    ),
    EvalTask(
        task_id="05_fix_slugify_edge",
        category="bugfix",
        description="Fix slugify() to collapse repeated hyphens and strip edge hyphens",
        prompt=(
            "Inspect `src/text_utils.py` and `tests/test_text_utils.py`. Fix `slugify` so all "
            "unit tests pass (`python3 -m unittest discover -s tests`)."
        ),
        files={
            "src/__init__.py": "",
            "src/text_utils.py": (
                "import re\n\n"
                "def slugify(text: str) -> str:\n"
                "    s = text.lower().strip()\n"
                "    s = re.sub(r'[^a-z0-9]', '-', s)\n"
                "    return s\n"
            ),
            "tests/test_text_utils.py": (
                "import unittest\n"
                "from src.text_utils import slugify\n\n"
                "class TestSlugify(unittest.TestCase):\n"
                "    def test_basic(self):\n"
                "        self.assertEqual(slugify('Hello World'), 'hello-world')\n\n"
                "    def test_collapses_and_strips(self):\n"
                "        self.assertEqual(slugify('  Hello,   World!!  '), 'hello-world')\n"
                "        self.assertEqual(slugify('---Edge__Agent---Lab 2.0---'), 'edge-agent-lab-2-0')\n"
                "        self.assertEqual(slugify('!!!'), '')\n"
            ),
        },
        verify_cmd=f"{sys.executable} -m unittest discover -s tests -v",
    ),
    EvalTask(
        task_id="06_fix_json_merge",
        category="bugfix",
        description="Fix deep_merge() to merge nested dicts without mutating inputs",
        prompt=(
            "Inspect `src/config_merge.py` and `tests/test_config_merge.py`. Fix `deep_merge` "
            "so nested dicts merge recursively without mutating either input dictionary, and verify "
            "with `python3 -m unittest discover -s tests`."
        ),
        files={
            "src/__init__.py": "",
            "src/config_merge.py": (
                "def deep_merge(base: dict, override: dict) -> dict:\n"
                "    for k, v in override.items():\n"
                "        base[k] = v\n"
                "    return base\n"
            ),
            "tests/test_config_merge.py": (
                "import unittest\n"
                "from src.config_merge import deep_merge\n\n"
                "class TestDeepMerge(unittest.TestCase):\n"
                "    def test_recursive_no_mutation(self):\n"
                "        base = {'a': 1, 'nested': {'x': 10, 'y': 20}}\n"
                "        over = {'nested': {'y': 99, 'z': 30}, 'b': 2}\n"
                "        out = deep_merge(base, over)\n"
                "        self.assertEqual(out, {'a': 1, 'b': 2, 'nested': {'x': 10, 'y': 99, 'z': 30}})\n"
                "        self.assertEqual(base, {'a': 1, 'nested': {'x': 10, 'y': 20}})\n"
                "        out['nested']['x'] = -1\n"
                "        self.assertEqual(base['nested']['x'], 10)\n\n"
                "    def test_replace_non_dict(self):\n"
                "        self.assertEqual(deep_merge({'a': {'k': 1}}, {'a': 5}), {'a': 5})\n"
                "        self.assertEqual(deep_merge({'a': 5}, {'a': {'k': 1}}), {'a': {'k': 1}})\n"
            ),
        },
        verify_cmd=f"{sys.executable} -m unittest discover -s tests -v",
    ),
    EvalTask(
        task_id="07_fix_rate_limiter",
        category="bugfix",
        description="Fix TokenBucket refill clamping and negative/zero cost handling",
        prompt=(
            "Inspect `src/limiter.py` and `tests/test_limiter.py`. Fix the bugs in `TokenBucket` "
            "and verify that `python3 -m unittest discover -s tests` passes."
        ),
        files={
            "src/__init__.py": "",
            "src/limiter.py": (
                "class TokenBucket:\n"
                "    def __init__(self, capacity: float, refill_per_sec: float):\n"
                "        self.capacity = float(capacity)\n"
                "        self.refill_per_sec = float(refill_per_sec)\n"
                "        self.tokens = float(capacity)\n"
                "        self.last_ts = 0.0\n\n"
                "    def allow(self, now: float, cost: float = 1.0) -> bool:\n"
                "        elapsed = now - self.last_ts\n"
                "        self.tokens += elapsed * self.refill_per_sec\n"
                "        self.last_ts = now\n"
                "        if self.tokens > cost:\n"
                "            self.tokens -= cost\n"
                "            return True\n"
                "        return False\n"
            ),
            "tests/test_limiter.py": (
                "import unittest\n"
                "from src.limiter import TokenBucket\n\n"
                "class TestTokenBucket(unittest.TestCase):\n"
                "    def test_exact_capacity_and_clamping(self):\n"
                "        tb = TokenBucket(capacity=3, refill_per_sec=1.0)\n"
                "        # First call at t=100 should clamp to capacity=3, not 103\n"
                "        self.assertTrue(tb.allow(100.0, cost=3.0))\n"
                "        self.assertFalse(tb.allow(100.0, cost=1.0))\n"
                "        # After 2.0s we have 2.0 tokens -> cost=2.0 should succeed (exact boundary)\n"
                "        self.assertTrue(tb.allow(102.0, cost=2.0))\n\n"
                "    def test_backwards_clock_and_invalid_cost(self):\n"
                "        tb = TokenBucket(capacity=2, refill_per_sec=1.0)\n"
                "        self.assertTrue(tb.allow(10.0, cost=1.0))\n"
                "        # Backwards timestamp should not subtract tokens\n"
                "        self.assertTrue(tb.allow(9.0, cost=1.0))\n"
                "        with self.assertRaises(ValueError):\n"
                "            tb.allow(11.0, cost=-1.0)\n"
            ),
        },
        verify_cmd=f"{sys.executable} -m unittest discover -s tests -v",
    ),
    EvalTask(
        task_id="08_fix_csv_totals",
        category="bugfix",
        description="Fix CSV ledger aggregation with blank lines, whitespace, and rounding",
        prompt=(
            "Inspect `src/ledger.py` and `tests/test_ledger.py`. Fix `sum_by_category` so all "
            "tests pass (`python3 -m unittest discover -s tests`)."
        ),
        files={
            "src/__init__.py": "",
            "src/ledger.py": (
                "def sum_by_category(csv_text: str) -> dict[str, float]:\n"
                "    totals: dict[str, float] = {}\n"
                "    for line in csv_text.splitlines()[1:]:\n"
                "        cat, amt = line.split(',')\n"
                "        totals[cat] = totals.get(cat, 0.0) + float(amt)\n"
                "    return totals\n"
            ),
            "tests/test_ledger.py": (
                "import unittest\n"
                "from src.ledger import sum_by_category\n\n"
                "class TestLedger(unittest.TestCase):\n"
                "    def test_blank_lines_whitespace_and_rounding(self):\n"
                "        raw = (\n"
                "            'category,amount\\n'\n"
                "            ' food , 0.1 \\n'\n"
                "            '\\n'\n"
                "            'food, 0.2\\n'\n"
                "            '   \\n'\n"
                "            'travel, 12.345\\n'\n"
                "            'travel, 1.004\\n'\n"
                "        )\n"
                "        self.assertEqual(sum_by_category(raw), {'food': 0.3, 'travel': 13.35})\n"
            ),
        },
        verify_cmd=f"{sys.executable} -m unittest discover -s tests -v",
    ),
    # ------------------------------------------------------------------
    # Category C: Multi-Edit & Refactoring (4 tasks)
    # ------------------------------------------------------------------
    EvalTask(
        task_id="09_rename_function_across_files",
        category="refactor",
        description="Rename calc_tax -> calculate_tax across src/billing.py, src/invoice.py, and tests/test_billing.py",
        prompt=(
            "Rename the function `calc_tax` to `calculate_tax` everywhere in `src/billing.py`, "
            "`src/invoice.py`, and `tests/test_billing.py`. Verify that no occurrences of "
            "`calc_tax` remain and `python3 -m unittest discover -s tests` passes."
        ),
        files={
            "src/__init__.py": "",
            "src/billing.py": (
                "def calc_tax(subtotal: float, rate: float = 0.1) -> float:\n"
                "    return round(subtotal * rate, 2)\n"
            ),
            "src/invoice.py": (
                "from src.billing import calc_tax\n\n"
                "def invoice_total(items: list[float], rate: float = 0.1) -> float:\n"
                "    sub = sum(items)\n"
                "    return round(sub + calc_tax(sub, rate), 2)\n"
            ),
            "tests/test_billing.py": (
                "import unittest\n"
                "from src.billing import calc_tax\n"
                "from src.invoice import invoice_total\n\n"
                "class TestBilling(unittest.TestCase):\n"
                "    def test_tax(self):\n"
                "        self.assertEqual(calc_tax(100.0, 0.1), 10.0)\n"
                "        self.assertEqual(invoice_total([40.0, 60.0], 0.15), 115.0)\n"
            ),
        },
        verify_cmd=f"{sys.executable} -m unittest discover -s tests -v",
        extra_check=_check_no_calc_tax_symbol,
    ),
    EvalTask(
        task_id="10_add_cli_flag",
        category="refactor",
        description="Add --reverse flag to src/cli_sort.py preserving default ascending sort",
        prompt=(
            "Inspect `src/cli_sort.py` and `tests/test_cli_sort.py`. Add support for the "
            "`--reverse` (or `-r`) CLI flag so lines are sorted in descending order when passed. "
            "Verify with `python3 -m unittest discover -s tests`."
        ),
        files={
            "src/__init__.py": "",
            "src/cli_sort.py": (
                "import argparse\n"
                "from pathlib import Path\n\n"
                "def main(argv=None) -> int:\n"
                "    parser = argparse.ArgumentParser()\n"
                "    parser.add_argument('file')\n"
                "    args = parser.parse_args(argv)\n"
                "    lines = Path(args.file).read_text(encoding='utf-8').splitlines()\n"
                "    for line in sorted(lines):\n"
                "        print(line)\n"
                "    return 0\n\n"
                "if __name__ == '__main__':\n"
                "    raise SystemExit(main())\n"
            ),
            "tests/test_cli_sort.py": (
                "import subprocess, sys, tempfile, unittest\n"
                "from pathlib import Path\n\n"
                "class TestCliSort(unittest.TestCase):\n"
                "    def test_asc_and_desc(self):\n"
                "        with tempfile.TemporaryDirectory() as td:\n"
                "            p = Path(td) / 'in.txt'\n"
                "            p.write_text('banana\\napple\\ncherry\\n', encoding='utf-8')\n"
                "            r1 = subprocess.run([sys.executable, 'src/cli_sort.py', str(p)], capture_output=True, text=True, check=True)\n"
                "            self.assertEqual(r1.stdout.splitlines(), ['apple', 'banana', 'cherry'])\n"
                "            r2 = subprocess.run([sys.executable, 'src/cli_sort.py', '--reverse', str(p)], capture_output=True, text=True, check=True)\n"
                "            self.assertEqual(r2.stdout.splitlines(), ['cherry', 'banana', 'apple'])\n"
            ),
        },
        verify_cmd=f"{sys.executable} -m unittest discover -s tests -v",
    ),
    EvalTask(
        task_id="11_fix_cache_lru",
        category="refactor",
        description="Fix LRUCache recency refresh on get() and existing-key put() eviction bug",
        prompt=(
            "Inspect `src/cache.py` and `tests/test_cache.py`. Fix `LRUCache` so `get()` updates "
            "recency and `put()` on an existing key updates its value & recency without evicting "
            "other keys. Run `python3 -m unittest discover -s tests` to verify."
        ),
        files={
            "src/__init__.py": "",
            "src/cache.py": (
                "from collections import OrderedDict\n\n"
                "class LRUCache:\n"
                "    def __init__(self, capacity: int):\n"
                "        if capacity <= 0:\n"
                "            raise ValueError('capacity must be > 0')\n"
                "        self.capacity = capacity\n"
                "        self._data: OrderedDict = OrderedDict()\n\n"
                "    def get(self, key, default=None):\n"
                "        return self._data.get(key, default)\n\n"
                "    def put(self, key, value) -> None:\n"
                "        if len(self._data) >= self.capacity:\n"
                "            self._data.popitem(last=False)\n"
                "        self._data[key] = value\n"
            ),
            "tests/test_cache.py": (
                "import unittest\n"
                "from src.cache import LRUCache\n\n"
                "class TestLRU(unittest.TestCase):\n"
                "    def test_recency_and_update(self):\n"
                "        c = LRUCache(2)\n"
                "        c.put('a', 1)\n"
                "        c.put('b', 2)\n"
                "        # Touch 'a' so 'b' becomes LRU\n"
                "        self.assertEqual(c.get('a'), 1)\n"
                "        c.put('c', 3)\n"
                "        self.assertIsNone(c.get('b'))\n"
                "        self.assertEqual(c.get('a'), 1)\n"
                "        self.assertEqual(c.get('c'), 3)\n\n"
                "    def test_update_existing_key_no_eviction(self):\n"
                "        c = LRUCache(2)\n"
                "        c.put('a', 1)\n"
                "        c.put('b', 2)\n"
                "        c.put('a', 10)\n"
                "        self.assertEqual(c.get('a'), 10)\n"
                "        self.assertEqual(c.get('b'), 2)\n"
                "        c.put('c', 3)\n"
                "        # 'b' was LRU, 'a' was refreshed by put('a', 10)\n"
                "        self.assertIsNone(c.get('b'))\n"
                "        self.assertEqual(c.get('a'), 10)\n"
            ),
        },
        verify_cmd=f"{sys.executable} -m unittest discover -s tests -v",
    ),
    EvalTask(
        task_id="12_fix_env_parser",
        category="refactor",
        description="Fix .env parser for comments, values containing '=', and quoted strings",
        prompt=(
            "Inspect `src/dotenv_lite.py` and `tests/test_dotenv_lite.py`. Fix `parse_dotenv` so "
            "it skips blank/comment lines, splits only on the first `=`, strips outer whitespace, "
            "and unquotes matching single or double quotes. Verify with unit tests."
        ),
        files={
            "src/__init__.py": "",
            "src/dotenv_lite.py": (
                "def parse_dotenv(text: str) -> dict[str, str]:\n"
                "    result: dict[str, str] = {}\n"
                "    for line in text.splitlines():\n"
                "        k, v = line.split('=')\n"
                "        result[k] = v\n"
                "    return result\n"
            ),
            "tests/test_dotenv_lite.py": (
                "import unittest\n"
                "from src.dotenv_lite import parse_dotenv\n\n"
                "class TestDotenv(unittest.TestCase):\n"
                "    def test_parse(self):\n"
                "        raw = (\n"
                "            '# top comment\\n'\n"
                "            '\\n'\n"
                "            'HOST = 127.0.0.1\\n'\n"
                "            'DATABASE_URL=\"postgres://u:p@h/db?sslmode=require\"\\n'\n"
                "            \"TOKEN='abc=def=123'\\n\"\n"
                "            '  # indented comment\\n'\n"
                "            'EMPTY=\\n'\n"
                "        )\n"
                "        self.assertEqual(\n"
                "            parse_dotenv(raw),\n"
                "            {\n"
                "                'HOST': '127.0.0.1',\n"
                "                'DATABASE_URL': 'postgres://u:p@h/db?sslmode=require',\n"
                "                'TOKEN': 'abc=def=123',\n"
                "                'EMPTY': '',\n"
                "            },\n"
                "        )\n"
            ),
        },
        verify_cmd=f"{sys.executable} -m unittest discover -s tests -v",
    ),
    # ------------------------------------------------------------------
    # Category D: New File / Feature Creation (3 tasks)
    # ------------------------------------------------------------------
    EvalTask(
        task_id="13_write_validator_module",
        category="create",
        description="Create src/validator.py implementing validate_semver and parse_semver per SPEC.md",
        prompt=(
            "Read `SPEC.md` and `tests/test_validator.py`, then create `src/validator.py` "
            "implementing `validate_semver` and `parse_semver`. Run `python3 -m unittest discover -s tests` to verify."
        ),
        files={
            "src/__init__.py": "",
            "SPEC.md": (
                "# Semver Validator Spec\n"
                "Create `src/validator.py` with:\n"
                "- `validate_semver(s: str) -> bool`: True iff `s` is `MAJOR.MINOR.PATCH` where each component is a non-negative integer without leading zeros (except `'0'` itself) and no whitespace or prefixes like `'v'`.\n"
                "- `parse_semver(s: str) -> tuple[int, int, int]`: Returns `(major, minor, patch)` or raises `ValueError` if invalid.\n"
            ),
            "tests/test_validator.py": (
                "import unittest\n"
                "from src.validator import validate_semver, parse_semver\n\n"
                "class TestValidator(unittest.TestCase):\n"
                "    def test_valid(self):\n"
                "        self.assertTrue(validate_semver('0.0.0'))\n"
                "        self.assertTrue(validate_semver('1.2.3'))\n"
                "        self.assertTrue(validate_semver('10.20.300'))\n"
                "        self.assertEqual(parse_semver('1.20.3'), (1, 20, 3))\n\n"
                "    def test_invalid(self):\n"
                "        for bad in ['v1.2.3', '01.2.3', '1.02.3', '1.2', '1.2.3.4', '1.2.-1', ' 1.2.3', '1.2.3a']:\n"
                "            self.assertFalse(validate_semver(bad), bad)\n"
                "            with self.assertRaises(ValueError):\n"
                "                parse_semver(bad)\n"
            ),
        },
        verify_cmd=f"{sys.executable} -m unittest discover -s tests -v",
    ),
    EvalTask(
        task_id="14_write_cli_stats",
        category="create",
        description="Create src/stats.py implementing summarize(nums) passing unit tests",
        prompt=(
            "Read `tests/test_stats.py` and create `src/stats.py` implementing `summarize(nums)` "
            "so all unit tests pass (`python3 -m unittest discover -s tests`)."
        ),
        files={
            "src/__init__.py": "",
            "tests/test_stats.py": (
                "import unittest\n"
                "from src.stats import summarize\n\n"
                "class TestStats(unittest.TestCase):\n"
                "    def test_odd(self):\n"
                "        s = summarize([10, 2, 8])\n"
                "        self.assertEqual(s['count'], 3)\n"
                "        self.assertEqual(s['min'], 2)\n"
                "        self.assertEqual(s['max'], 10)\n"
                "        self.assertAlmostEqual(s['mean'], 20 / 3)\n"
                "        self.assertEqual(s['median'], 8)\n\n"
                "    def test_even(self):\n"
                "        s = summarize([4, 1, 9, 2])\n"
                "        self.assertEqual(s['median'], 3.0)\n"
                "        self.assertAlmostEqual(s['mean'], 4.0)\n\n"
                "    def test_empty(self):\n"
                "        with self.assertRaises(ValueError):\n"
                "            summarize([])\n"
            ),
        },
        verify_cmd=f"{sys.executable} -m unittest discover -s tests -v",
    ),
    EvalTask(
        task_id="15_write_markdown_toc",
        category="create",
        description="Create src/toc.py extracting markdown headings while ignoring fenced code blocks",
        prompt=(
            "Read `tests/test_toc.py`, then create `src/toc.py` implementing `extract_headings(md: str)`. "
            "Run `python3 -m unittest discover -s tests` to verify."
        ),
        files={
            "src/__init__.py": "",
            "tests/test_toc.py": (
                "import unittest\n"
                "from src.toc import extract_headings\n\n"
                "class TestToc(unittest.TestCase):\n"
                "    def test_extract_ignores_code_fences(self):\n"
                "        md = (\n"
                "            '# Intro Guide\\n'\n"
                "            'Some text.\\n'\n"
                "            '```python\\n'\n"
                "            '# Not a heading\\n'\n"
                "            '## Also not a heading\\n'\n"
                "            '```\\n'\n"
                "            '## Quick Start!\\n'\n"
                "            '### Step 1: Build\\n'\n"
                "        )\n"
                "        self.assertEqual(\n"
                "            extract_headings(md),\n"
                "            [\n"
                "                (1, 'Intro Guide', 'intro-guide'),\n"
                "                (2, 'Quick Start!', 'quick-start'),\n"
                "                (3, 'Step 1: Build', 'step-1-build'),\n"
                "            ],\n"
                "        )\n"
            ),
        },
        verify_cmd=f"{sys.executable} -m unittest discover -s tests -v",
    ),
    # ------------------------------------------------------------------
    # Category E: Multi-Step Debugging & Recovery (3 tasks)
    # ------------------------------------------------------------------
    EvalTask(
        task_id="16_debug_pipeline_chain",
        category="debug",
        description="Fix 2 interacting bugs across a 3-file pipeline (loader -> transform -> report)",
        prompt=(
            "Run `python3 -m unittest discover -s tests`, diagnose the failures across "
            "`src/loader.py`, `src/transform.py`, and `src/report.py`, fix all bugs, and "
            "re-run tests to confirm everything passes."
        ),
        files={
            "src/__init__.py": "",
            "src/loader.py": (
                "def load_records(lines: list[str]) -> list[dict]:\n"
                "    out = []\n"
                "    for ln in lines:\n"
                "        ln = ln.strip()\n"
                "        if not ln:\n"
                "            continue\n"
                "        name, score = ln.split(':')\n"
                "        out.append({'name': name.strip(), 'score': int(score.strip())})\n"
                "    return out\n"
            ),
            "src/transform.py": (
                "def normalize_scores(records: list[dict], bonus: int = 0) -> list[dict]:\n"
                "    # Bug 1: writes 'points' instead of 'score' and mutates/drops 'name' casing\n"
                "    return [\n"
                "        {'name': r['name'], 'points': min(100, r['score'] + bonus)}\n"
                "        for r in records\n"
                "    ]\n"
            ),
            "src/report.py": (
                "from src.loader import load_records\n"
                "from src.transform import normalize_scores\n\n"
                "def top_names(lines: list[str], bonus: int = 0, limit: int = 2) -> list[str]:\n"
                "    recs = normalize_scores(load_records(lines), bonus=bonus)\n"
                "    # Bug 2: sorts ascending instead of descending by score, and should tie-break alphabetically by name\n"
                "    recs.sort(key=lambda r: (r['score'], r['name']))\n"
                "    return [r['name'] for r in recs[:limit]]\n"
            ),
            "tests/test_pipeline.py": (
                "import unittest\n"
                "from src.report import top_names\n\n"
                "class TestPipeline(unittest.TestCase):\n"
                "    def test_ranking_with_bonus_cap_and_tiebreak(self):\n"
                "        lines = ['zoe: 95', 'amy: 95', 'bob: 80', 'cat: 98']\n"
                "        # With bonus=5: zoe=100, amy=100, cat=100, bob=85 -> alphabetical tie-break: amy, cat, zoe\n"
                "        self.assertEqual(top_names(lines, bonus=5, limit=3), ['amy', 'cat', 'zoe'])\n"
                "        self.assertEqual(top_names(lines, bonus=0, limit=2), ['cat', 'amy'])\n"
            ),
        },
        verify_cmd=f"{sys.executable} -m unittest discover -s tests -v",
    ),
    EvalTask(
        task_id="17_fix_interval_merger",
        category="debug",
        description="Fix merge_intervals() for unsorted, touching, negative, and immutability edge cases",
        prompt=(
            "Inspect `src/intervals.py` and `tests/test_intervals.py`. Fix `merge_intervals` so "
            "it merges overlapping AND touching intervals without mutating the input list. "
            "Run `python3 -m unittest discover -s tests` to verify."
        ),
        files={
            "src/__init__.py": "",
            "src/intervals.py": (
                "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n"
                "    merged = [intervals[0]]\n"
                "    for start, end in intervals[1:]:\n"
                "        if start < merged[-1][1]:\n"
                "            merged[-1][1] = end\n"
                "        else:\n"
                "            merged.append([start, end])\n"
                "    return merged\n"
            ),
            "tests/test_intervals.py": (
                "import unittest\n"
                "from src.intervals import merge_intervals\n\n"
                "class TestIntervals(unittest.TestCase):\n"
                "    def test_empty(self):\n"
                "        self.assertEqual(merge_intervals([]), [])\n\n"
                "    def test_unsorted_touching_contained_and_no_mutation(self):\n"
                "        raw = [[5, 8], [1, 4], [2, 3], [4, 5], [-3, -1]]\n"
                "        snap = [list(x) for x in raw]\n"
                "        self.assertEqual(merge_intervals(raw), [[-3, -1], [1, 8]])\n"
                "        self.assertEqual(raw, snap)\n"
            ),
        },
        verify_cmd=f"{sys.executable} -m unittest discover -s tests -v",
    ),
    EvalTask(
        task_id="18_fix_expr_evaluator",
        category="debug",
        description="Fix arithmetic expression evaluator with operator precedence, unary minus, and parens",
        prompt=(
            "Inspect `src/calc.py` and `tests/test_calc.py`. Fix `evaluate(expr: str) -> float` "
            "so it handles `+`, `-`, `*`, `/`, parentheses, and unary minus with standard "
            "operator precedence (do NOT use Python `eval()`). Verify with `python3 -m unittest discover -s tests`."
        ),
        files={
            "src/__init__.py": "",
            "src/calc.py": (
                "def evaluate(expr: str) -> float:\n"
                "    # Broken naive left-to-right evaluator ignoring precedence and parens\n"
                "    tokens = expr.split()\n"
                "    acc = float(tokens[0])\n"
                "    i = 1\n"
                "    while i < len(tokens):\n"
                "        op, val = tokens[i], float(tokens[i + 1])\n"
                "        if op == '+': acc += val\n"
                "        elif op == '-': acc -= val\n"
                "        elif op == '*': acc *= val\n"
                "        elif op == '/': acc /= val\n"
                "        i += 2\n"
                "    return acc\n"
            ),
            "tests/test_calc.py": (
                "import unittest\n"
                "from src.calc import evaluate\n\n"
                "class TestCalc(unittest.TestCase):\n"
                "    def test_precedence_and_parens(self):\n"
                "        self.assertAlmostEqual(evaluate('2 + 3 * 4'), 14.0)\n"
                "        self.assertAlmostEqual(evaluate('(2 + 3) * 4'), 20.0)\n"
                "        self.assertAlmostEqual(evaluate('10 - 6 / 2 + 1'), 8.0)\n"
                "        self.assertAlmostEqual(evaluate('-5 + (2 * -3)'), -11.0)\n"
                "        self.assertAlmostEqual(evaluate('((1 + 2) * (3 + 4)) / 7'), 3.0)\n\n"
                "    def test_div_zero(self):\n"
                "        with self.assertRaises(ZeroDivisionError):\n"
                "            evaluate('10 / (3 - 3)')\n"
            ),
        },
        verify_cmd=f"{sys.executable} -m unittest discover -s tests -v",
        extra_check=lambda ws: (
            ("eval(" not in (ws / "src/calc.py").read_text(encoding="utf-8") and "exec(" not in (ws / "src/calc.py").read_text(encoding="utf-8")),
            "forbids eval()/exec()",
        ),
    ),
]


def setup_task_workspace(task: EvalTask, workspace: Path) -> None:
    """Materialize fixture files in a fresh directory and initialize a local git repo."""
    for rel_path, content in task.files.items():
        dst = workspace / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=workspace, check=True)
    subprocess.run(["git", "config", "user.email", "eval@edge-agent-lab.local"], cwd=workspace, check=True)
    subprocess.run(["git", "config", "user.name", "Eval Harness"], cwd=workspace, check=True)
    subprocess.run(["git", "add", "."], cwd=workspace, check=True)
    subprocess.run(["git", "commit", "-q", "-m", f"init {task.task_id}"], cwd=workspace, check=True)


def verify_task_workspace(task: EvalTask, workspace: Path) -> tuple[bool, str]:
    """Independently verify whether the workspace satisfies the task acceptance criteria."""
    for rel_path, content in task.hidden_test_files.items():
        dst = workspace / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")

    if task.expected_file is not None:
        rel_path, expected = task.expected_file
        target = workspace / rel_path
        if not target.exists():
            return False, f"Missing expected file: {rel_path}"
        actual = target.read_text(encoding="utf-8").strip()
        if actual != expected:
            return False, f"{rel_path} mismatch: got {actual!r}, expected {expected!r}"

    if task.verify_cmd:
        proc = run_guarded(
            task.verify_cmd,
            shell=True,
            cwd=workspace,
            timeout=30,
            label=f"verify-{task.task_id}",
            memory_max_mb=DEFAULT_VERIFY_MEMORY_MB,
            tasks_max=64,
            rlimit_as_mb=DEFAULT_VERIFY_MEMORY_MB,
            rlimit_fsize_mb=DEFAULT_FSIZE_MB,
            max_output_bytes=2 * 1024 * 1024,
        )
        if proc.timed_out:
            tail = (proc.stderr or proc.stdout or "").strip()[-400:]
            return False, f"verify_cmd timed out after 30s{': ' + tail if tail else ''}"
        if proc.oom_killed:
            tail = (proc.stderr or proc.stdout or "").strip()[-400:]
            return (
                False,
                f"verify_cmd killed by memory limit ({DEFAULT_VERIFY_MEMORY_MB} MiB)"
                f"{': ' + tail if tail else ''}",
            )
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip()[-400:]
            return False, f"verify_cmd exited {proc.returncode}: {tail}"

    if task.extra_check is not None:
        ok, msg = task.extra_check(workspace)
        if not ok:
            return False, msg

    return True, "ok"
