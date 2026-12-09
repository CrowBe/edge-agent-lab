"""36-task disjoint coding training bank for On-Policy RFT / GRPO on `pi`.

Task IDs are disjoint from the held-out evaluation tasks in `eval/tasks/suite.py`;
this alone does not establish semantic independence from the evaluation suite.
Covers 6 targeted engineering families (6 tasks each):
  - stateful  (6): caches, buffers, queues, tries, bidicts
  - parser    (6): boolean exprs, INI, cron, templates, CSV quotes, semver
  - document  (6): fenced code blocks, diff hunks, outlines, stack traces, links, key-val
  - algo      (6): calendar free slots, topo sort, Dijkstra, RLE, sliding window, range ops
  - refactor  (6): multi-file renames, CLI flags, package splits, config migrations
  - debug     (6): quota windows, retry backoff, dict patch, query strings, path safety, ETL

Every task runs in a fresh git workspace and is verified strictly via `verify_task_workspace`
(including hidden edge-case tests injected only after the agent finishes).
"""

from __future__ import annotations

from pathlib import Path
import sys

from eval.tasks.suite import EvalTask

PY = sys.executable


def _make_check_symbol(rel_paths: tuple[str, ...], old_sym: str, new_sym: str):
    def _check(ws: Path) -> tuple[bool, str]:
        for rel in rel_paths:
            txt = (ws / rel).read_text(encoding="utf-8")
            if old_sym in txt:
                return False, f"Old symbol {old_sym!r} still in {rel}"
            if new_sym not in txt:
                return False, f"New symbol {new_sym!r} missing in {rel}"
        return True, "ok"

    return _check


RFT_TASKS: list[EvalTask] = [
    # ==================================================================
    # 1. Stateful Data Structures & Caches (6 tasks)
    # ==================================================================
    EvalTask(
        task_id="rft_01_ttl_cache",
        category="stateful",
        description="Fix TTL cache expiration and capacity eviction",
        prompt=(
            "Fix `src/ttl_cache.py` so `TTLCache(capacity, clock)` expires entries where "
            "`clock() >= expires_at`, updates existing keys without growing size or losing FIFO/LRU "
            "eviction correctness, and purges expired entries before evicting live entries when full. "
            "Run `tests/test_ttl_cache.py` to verify."
        ),
        files={
            "src/__init__.py": "",
            "src/ttl_cache.py": (
                "class TTLCache:\n"
                "    def __init__(self, capacity: int, clock):\n"
                "        self.capacity = capacity\n"
                "        self.clock = clock\n"
                "        self._data = {}\n"
                "\n"
                "    def put(self, key: str, value, ttl: float) -> None:\n"
                "        if len(self._data) >= self.capacity:\n"
                "            first = next(iter(self._data))\n"
                "            del self._data[first]\n"
                "        self._data[key] = (value, self.clock() + ttl)\n"
                "\n"
                "    def get(self, key: str):\n"
                "        item = self._data.get(key)\n"
                "        if item is None:\n"
                "            return None\n"
                "        val, exp = item\n"
                "        if self.clock() > exp:\n"
                "            return None\n"
                "        return val\n"
            ),
            "tests/test_ttl_cache.py": (
                "import unittest\n"
                "from src.ttl_cache import TTLCache\n\n"
                "class TestTTLCache(unittest.TestCase):\n"
                "    def test_expiry_and_purge_before_evict(self):\n"
                "        now = [0.0]\n"
                "        c = TTLCache(2, lambda: now[0])\n"
                "        c.put('a', 1, ttl=5.0)\n"
                "        c.put('b', 2, ttl=20.0)\n"
                "        now[0] = 5.0\n"
                "        self.assertIsNone(c.get('a'))\n"
                "        c.put('c', 3, ttl=20.0)\n"
                "        self.assertEqual(c.get('b'), 2)\n"
                "        self.assertEqual(c.get('c'), 3)\n"
                "    def test_update_existing_key(self):\n"
                "        now = [0.0]\n"
                "        c = TTLCache(2, lambda: now[0])\n"
                "        c.put('a', 1, ttl=10.0)\n"
                "        c.put('b', 2, ttl=10.0)\n"
                "        c.put('a', 10, ttl=10.0)\n"
                "        self.assertEqual(c.get('a'), 10)\n"
                "        self.assertEqual(c.get('b'), 2)\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
        hidden_test_files={
            "tests/test_ttl_hidden.py": (
                "import unittest\n"
                "from src.ttl_cache import TTLCache\n\n"
                "class TestTTLHidden(unittest.TestCase):\n"
                "    def test_lru_after_get(self):\n"
                "        now = [0.0]\n"
                "        c = TTLCache(2, lambda: now[0])\n"
                "        c.put('a', 1, ttl=50.0)\n"
                "        c.put('b', 2, ttl=50.0)\n"
                "        self.assertEqual(c.get('a'), 1)\n"
                "        c.put('c', 3, ttl=50.0)\n"
                "        self.assertEqual(c.get('a'), 1)\n"
                "        self.assertIsNone(c.get('b'))\n"
                "        self.assertEqual(c.get('c'), 3)\n"
            ),
        },
    ),
    EvalTask(
        task_id="rft_02_lfu_cache",
        category="stateful",
        description="Fix LFU cache eviction with LRU tie-breaking",
        prompt=(
            "Fix `src/lfu.py` so `LFUCache(capacity)` evicts the least frequently used key, "
            "breaking ties by least recently used. Updating an existing key increments its frequency "
            "and refreshes recency; capacity <= 0 stores nothing. Run `tests/test_lfu.py` to verify."
        ),
        files={
            "src/__init__.py": "",
            "src/lfu.py": (
                "class LFUCache:\n"
                "    def __init__(self, capacity: int):\n"
                "        self.capacity = capacity\n"
                "        self.vals = {}\n"
                "        self.freq = {}\n"
                "\n"
                "    def get(self, key: int) -> int:\n"
                "        if key not in self.vals:\n"
                "            return -1\n"
                "        self.freq[key] += 1\n"
                "        return self.vals[key]\n"
                "\n"
                "    def put(self, key: int, value: int) -> None:\n"
                "        if len(self.vals) >= self.capacity:\n"
                "            victim = min(self.freq, key=self.freq.get)\n"
                "            del self.vals[victim]\n"
                "            del self.freq[victim]\n"
                "        self.vals[key] = value\n"
                "        self.freq[key] = 1\n"
            ),
            "tests/test_lfu.py": (
                "import unittest\n"
                "from src.lfu import LFUCache\n\n"
                "class TestLFU(unittest.TestCase):\n"
                "    def test_lfu_with_lru_tiebreak(self):\n"
                "        c = LFUCache(2)\n"
                "        c.put(1, 10)\n"
                "        c.put(2, 20)\n"
                "        self.assertEqual(c.get(1), 10)\n"
                "        c.put(3, 30)\n"
                "        self.assertEqual(c.get(2), -1)\n"
                "        self.assertEqual(c.get(3), 30)\n"
                "        c.put(4, 40)\n"
                "        self.assertEqual(c.get(1), -1)\n"
                "        self.assertEqual(c.get(3), 30)\n"
                "        self.assertEqual(c.get(4), 40)\n"
                "    def test_zero_cap(self):\n"
                "        c = LFUCache(0)\n"
                "        c.put(1, 1)\n"
                "        self.assertEqual(c.get(1), -1)\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
        hidden_test_files={
            "tests/test_lfu_hidden.py": (
                "import unittest\n"
                "from src.lfu import LFUCache\n\n"
                "class TestLFUHidden(unittest.TestCase):\n"
                "    def test_update_increments_freq(self):\n"
                "        c = LFUCache(2)\n"
                "        c.put(1, 1)\n"
                "        c.put(2, 2)\n"
                "        c.put(1, 100)\n"
                "        c.put(3, 3)\n"
                "        self.assertEqual(c.get(1), 100)\n"
                "        self.assertEqual(c.get(2), -1)\n"
            ),
        },
    ),
    EvalTask(
        task_id="rft_03_ring_buffer",
        category="stateful",
        description="Fix circular ring buffer overwrite and pop order",
        prompt=(
            "Fix `src/ring.py` so `RingBuffer(capacity)` supports `push(item)` (overwriting the oldest "
            "item when full), `pop()` (returning oldest item or raising `IndexError` when empty), "
            "`to_list()` (oldest to newest), and `len()`. Run `tests/test_ring.py` to verify."
        ),
        files={
            "src/__init__.py": "",
            "src/ring.py": (
                "class RingBuffer:\n"
                "    def __init__(self, capacity: int):\n"
                "        if capacity <= 0:\n"
                "            raise ValueError('capacity must be positive')\n"
                "        self.capacity = capacity\n"
                "        self._buf = [None] * capacity\n"
                "        self._head = 0\n"
                "        self._tail = 0\n"
                "        self._size = 0\n"
                "\n"
                "    def push(self, item) -> None:\n"
                "        self._buf[self._tail] = item\n"
                "        self._tail = (self._tail + 1) % self.capacity\n"
                "        self._size += 1\n"
                "\n"
                "    def pop(self):\n"
                "        if self._size == 0:\n"
                "            raise IndexError('empty')\n"
                "        val = self._buf[self._head]\n"
                "        self._head = (self._head + 1) % self.capacity\n"
                "        self._size -= 1\n"
                "        return val\n"
                "\n"
                "    def to_list(self) -> list:\n"
                "        return [self._buf[(self._head + i) % self.capacity] for i in range(self._size)]\n"
                "\n"
                "    def __len__(self) -> int:\n"
                "        return self._size\n"
            ),
            "tests/test_ring.py": (
                "import unittest\n"
                "from src.ring import RingBuffer\n\n"
                "class TestRing(unittest.TestCase):\n"
                "    def test_overwrite_oldest(self):\n"
                "        r = RingBuffer(3)\n"
                "        for x in [1, 2, 3, 4, 5]:\n"
                "            r.push(x)\n"
                "        self.assertEqual(len(r), 3)\n"
                "        self.assertEqual(r.to_list(), [3, 4, 5])\n"
                "        self.assertEqual(r.pop(), 3)\n"
                "        r.push(6)\n"
                "        self.assertEqual(r.to_list(), [4, 5, 6])\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
        hidden_test_files={
            "tests/test_ring_hidden.py": (
                "import unittest\n"
                "from src.ring import RingBuffer\n\n"
                "class TestRingHidden(unittest.TestCase):\n"
                "    def test_empty_after_drain(self):\n"
                "        r = RingBuffer(2)\n"
                "        r.push('a'); r.push('b'); r.push('c')\n"
                "        self.assertEqual([r.pop(), r.pop()], ['b', 'c'])\n"
                "        self.assertEqual(len(r), 0)\n"
                "        with self.assertRaises(IndexError):\n"
                "            r.pop()\n"
            ),
        },
    ),
    EvalTask(
        task_id="rft_04_priority_queue_cancel",
        category="stateful",
        description="Fix priority task queue supporting update and cancel",
        prompt=(
            "Fix `src/task_queue.py` so `TaskQueue` supports `add(task_id, priority)` (updating "
            "priority if `task_id` already exists), `cancel(task_id)` (removing pending task, "
            "returning True if removed else False), `pop()` (returning lowest priority task_id, "
            "breaking ties by insertion/update order, or None if empty), and `len()`. Run tests."
        ),
        files={
            "src/__init__.py": "",
            "src/task_queue.py": (
                "import heapq\n\n"
                "class TaskQueue:\n"
                "    def __init__(self):\n"
                "        self._heap = []\n"
                "\n"
                "    def add(self, task_id: str, priority: int) -> None:\n"
                "        heapq.heappush(self._heap, (priority, task_id))\n"
                "\n"
                "    def cancel(self, task_id: str) -> bool:\n"
                "        return False\n"
                "\n"
                "    def pop(self):\n"
                "        if not self._heap:\n"
                "            return None\n"
                "        return heapq.heappop(self._heap)[1]\n"
                "\n"
                "    def __len__(self) -> int:\n"
                "        return len(self._heap)\n"
            ),
            "tests/test_task_queue.py": (
                "import unittest\n"
                "from src.task_queue import TaskQueue\n\n"
                "class TestTaskQueue(unittest.TestCase):\n"
                "    def test_priority_update_and_cancel(self):\n"
                "        q = TaskQueue()\n"
                "        q.add('a', 5)\n"
                "        q.add('b', 2)\n"
                "        q.add('c', 2)\n"
                "        q.add('a', 1)\n"
                "        self.assertTrue(q.cancel('b'))\n"
                "        self.assertFalse(q.cancel('b'))\n"
                "        self.assertEqual(len(q), 2)\n"
                "        self.assertEqual(q.pop(), 'a')\n"
                "        self.assertEqual(q.pop(), 'c')\n"
                "        self.assertIsNone(q.pop())\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
        hidden_test_files={
            "tests/test_tq_hidden.py": (
                "import unittest\n"
                "from src.task_queue import TaskQueue\n\n"
                "class TestTQHidden(unittest.TestCase):\n"
                "    def test_tie_break_order(self):\n"
                "        q = TaskQueue()\n"
                "        q.add('z', 3)\n"
                "        q.add('a', 3)\n"
                "        self.assertEqual(q.pop(), 'z')\n"
                "        self.assertEqual(q.pop(), 'a')\n"
            ),
        },
    ),
    EvalTask(
        task_id="rft_05_trie_delete",
        category="stateful",
        description="Fix Trie word deletion and prefix search",
        prompt=(
            "Fix `src/trie.py` so `Trie` supports `insert(word)`, `contains(word)`, "
            "`delete(word)` (returns True if word existed else False, pruning unused nodes without "
            "breaking sibling/prefix words), and `words_with_prefix(prefix)` (sorted list). Run tests."
        ),
        files={
            "src/__init__.py": "",
            "src/trie.py": (
                "class _Node:\n"
                "    def __init__(self):\n"
                "        self.children = {}\n"
                "        self.end = False\n\n"
                "class Trie:\n"
                "    def __init__(self):\n"
                "        self.root = _Node()\n"
                "\n"
                "    def insert(self, word: str) -> None:\n"
                "        cur = self.root\n"
                "        for ch in word:\n"
                "            cur = cur.children.setdefault(ch, _Node())\n"
                "        cur.end = True\n"
                "\n"
                "    def contains(self, word: str) -> bool:\n"
                "        cur = self.root\n"
                "        for ch in word:\n"
                "            if ch not in cur.children:\n"
                "                return False\n"
                "            cur = cur.children[ch]\n"
                "        return cur.end\n"
                "\n"
                "    def delete(self, word: str) -> bool:\n"
                "        return False\n"
                "\n"
                "    def words_with_prefix(self, prefix: str) -> list[str]:\n"
                "        return []\n"
            ),
            "tests/test_trie.py": (
                "import unittest\n"
                "from src.trie import Trie\n\n"
                "class TestTrie(unittest.TestCase):\n"
                "    def test_insert_prefix_delete(self):\n"
                "        t = Trie()\n"
                "        for w in ['app', 'apple', 'apt', 'bat']:\n"
                "            t.insert(w)\n"
                "        self.assertEqual(t.words_with_prefix('ap'), ['app', 'apple', 'apt'])\n"
                "        self.assertTrue(t.delete('app'))\n"
                "        self.assertFalse(t.delete('app'))\n"
                "        self.assertFalse(t.contains('app'))\n"
                "        self.assertTrue(t.contains('apple'))\n"
                "        self.assertEqual(t.words_with_prefix('ap'), ['apple', 'apt'])\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
        hidden_test_files={
            "tests/test_trie_hidden.py": (
                "import unittest\n"
                "from src.trie import Trie\n\n"
                "class TestTrieHidden(unittest.TestCase):\n"
                "    def test_prune_and_missing_prefix(self):\n"
                "        t = Trie()\n"
                "        t.insert('hello')\n"
                "        self.assertTrue(t.delete('hello'))\n"
                "        self.assertEqual(t.words_with_prefix('h'), [])\n"
                "        self.assertEqual(t.root.children, {})\n"
            ),
        },
    ),
    EvalTask(
        task_id="rft_06_bidict",
        category="stateful",
        description="Write bidirectional map enforcing 1-to-1 invariant",
        prompt=(
            "Create `src/bidict.py` implementing `BiDict` with `put(k, v)` (maintaining strict 1-to-1 "
            "mapping by evicting any conflicting previous key or value), `get_val(k)`, `get_key(v)`, "
            "`remove_key(k)`, `remove_val(v)`, and `__len__()`. Make `tests/test_bidict.py` pass."
        ),
        files={
            "src/__init__.py": "",
            "tests/test_bidict.py": (
                "import unittest\n"
                "from src.bidict import BiDict\n\n"
                "class TestBiDict(unittest.TestCase):\n"
                "    def test_one_to_one_overwrite(self):\n"
                "        b = BiDict()\n"
                "        b.put('a', 1)\n"
                "        b.put('b', 2)\n"
                "        b.put('a', 2)  # overwrites both a->1 and b->2\n"
                "        self.assertEqual(len(b), 1)\n"
                "        self.assertEqual(b.get_val('a'), 2)\n"
                "        self.assertEqual(b.get_key(2), 'a')\n"
                "        self.assertIsNone(b.get_val('b'))\n"
                "        self.assertIsNone(b.get_key(1))\n"
                "    def test_remove(self):\n"
                "        b = BiDict()\n"
                "        b.put('x', 9)\n"
                "        b.remove_val(9)\n"
                "        self.assertEqual(len(b), 0)\n"
                "        self.assertIsNone(b.get_val('x'))\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
        hidden_test_files={
            "tests/test_bidict_hidden.py": (
                "import unittest\n"
                "from src.bidict import BiDict\n\n"
                "class TestBiDictHidden(unittest.TestCase):\n"
                "    def test_remove_key_and_missing(self):\n"
                "        b = BiDict()\n"
                "        b.put('k1', 'v1')\n"
                "        b.remove_key('k1')\n"
                "        b.remove_key('missing')\n"
                "        b.remove_val('missing')\n"
                "        self.assertEqual(len(b), 0)\n"
            ),
        },
    ),
    # ==================================================================
    # 2. Parsers, Tokenizers & Evaluators (6 tasks)
    # ==================================================================
    EvalTask(
        task_id="rft_07_bool_expr",
        category="parser",
        description="Fix recursive-descent boolean expression evaluator",
        prompt=(
            "Fix `src/booleval.py` so `eval_bool(expr, env)` parses boolean expressions with "
            "variables, literals `true`/`false` (case-insensitive), parentheses, and operator "
            "precedence `not` (right-associative unary) > `and` > `or`. Do NOT use `eval()`. "
            "Raise `ValueError` on syntax errors or unknown variables. Run `tests/test_booleval.py`."
        ),
        files={
            "src/__init__.py": "",
            "src/booleval.py": (
                "def eval_bool(expr: str, env: dict[str, bool] | None = None) -> bool:\n"
                "    env = env or {}\n"
                "    toks = expr.split()\n"
                "    if not toks:\n"
                "        raise ValueError('empty')\n"
                "    return bool(env.get(toks[0], toks[0].lower() == 'true'))\n"
            ),
            "tests/test_booleval.py": (
                "import unittest\n"
                "from src.booleval import eval_bool\n\n"
                "class TestBoolEval(unittest.TestCase):\n"
                "    def test_precedence_and_parens(self):\n"
                "        self.assertTrue(eval_bool('true or false and false'))\n"
                "        self.assertFalse(eval_bool('(true or false) and false'))\n"
                "        self.assertTrue(eval_bool('not false and not (a or b)', {'a': False, 'b': False}))\n"
                "        self.assertTrue(eval_bool('not not true'))\n"
                "    def test_errors(self):\n"
                "        with self.assertRaises(ValueError):\n"
                "            eval_bool('(true and false')\n"
                "        with self.assertRaises(ValueError):\n"
                "            eval_bool('unknown_var')\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
        hidden_test_files={
            "tests/test_booleval_hidden.py": (
                "import unittest\n"
                "from src.booleval import eval_bool\n\n"
                "class TestBoolHidden(unittest.TestCase):\n"
                "    def test_nested_and_tight_parens(self):\n"
                "        self.assertFalse(eval_bool('not(a and (b or not c))', {'a': True, 'b': False, 'c': False}))\n"
                "        with self.assertRaises(ValueError):\n"
                "            eval_bool('true false')\n"
            ),
        },
    ),
    EvalTask(
        task_id="rft_08_ini_parser",
        category="parser",
        description="Fix INI config parser with sections, quotes, and inline comments",
        prompt=(
            "Fix `src/ini_parser.py` so `parse_ini(text)` returns `dict[str, dict[str, str]]` "
            "(keys before any `[section]` go under `'DEFAULT'`), strips `#` or `;` comments unless "
            "inside double quotes, preserves `=` inside values, and strips outer double quotes. "
            "Run `tests/test_ini.py`."
        ),
        files={
            "src/__init__.py": "",
            "src/ini_parser.py": (
                "def parse_ini(text: str) -> dict[str, dict[str, str]]:\n"
                "    out = {}\n"
                "    sec = 'DEFAULT'\n"
                "    for line in text.splitlines():\n"
                "        line = line.strip()\n"
                "        if not line or line.startswith('#'):\n"
                "            continue\n"
                "        if line.startswith('[') and line.endswith(']'):\n"
                "            sec = line[1:-1]\n"
                "            continue\n"
                "        k, v = line.split('=')\n"
                "        out.setdefault(sec, {})[k.strip()] = v.strip()\n"
                "    return out\n"
            ),
            "tests/test_ini.py": (
                "import unittest\n"
                "from src.ini_parser import parse_ini\n\n"
                "class TestIni(unittest.TestCase):\n"
                "    def test_sections_quotes_comments(self):\n"
                "        sample = (\n"
                "            'global = 1 ; comment\\n'\n"
                "            '[db] # section comment\\n'\n"
                "            'url = \"postgres://u:p@h/db?a=1#frag\" # trailing\\n'\n"
                "            '; full line comment\\n'\n"
                "            'port = 5432\\n'\n"
                "        )\n"
                "        got = parse_ini(sample)\n"
                "        self.assertEqual(got['DEFAULT']['global'], '1')\n"
                "        self.assertEqual(got['db']['url'], 'postgres://u:p@h/db?a=1#frag')\n"
                "        self.assertEqual(got['db']['port'], '5432')\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
        hidden_test_files={
            "tests/test_ini_hidden.py": (
                "import unittest\n"
                "from src.ini_parser import parse_ini\n\n"
                "class TestIniHidden(unittest.TestCase):\n"
                "    def test_unquoted_equals_and_empty_value(self):\n"
                "        got = parse_ini('[s]\\ntok = a=b=c # note\\nempty =\\n')\n"
                "        self.assertEqual(got['s']['tok'], 'a=b=c')\n"
                "        self.assertEqual(got['s']['empty'], '')\n"
            ),
        },
    ),
    EvalTask(
        task_id="rft_09_cron_matcher",
        category="parser",
        description="Write 5-field cron field parser and matcher",
        prompt=(
            "Create `src/cron.py` implementing `parse_field(expr, min_val, max_val) -> set[int]` "
            "supporting `*`, `*/step`, `a-b`, `a-b/step`, single numbers, and comma-separated lists "
            "(raising `ValueError` on out-of-range or invalid syntax), plus "
            "`matches_cron(cron_expr, minute, hour, dom, month, dow) -> bool`. Run `tests/test_cron.py`."
        ),
        files={
            "src/__init__.py": "",
            "tests/test_cron.py": (
                "import unittest\n"
                "from src.cron import parse_field, matches_cron\n\n"
                "class TestCron(unittest.TestCase):\n"
                "    def test_fields(self):\n"
                "        self.assertEqual(parse_field('*/15', 0, 59), {0, 15, 30, 45})\n"
                "        self.assertEqual(parse_field('1-5/2,10', 0, 23), {1, 3, 5, 10})\n"
                "        with self.assertRaises(ValueError):\n"
                "            parse_field('60', 0, 59)\n"
                "    def test_match(self):\n"
                "        self.assertTrue(matches_cron('*/15 9-17 * * 1-5', 30, 10, 4, 6, 2))\n"
                "        self.assertFalse(matches_cron('*/15 9-17 * * 1-5', 31, 10, 4, 6, 2))\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
        hidden_test_files={
            "tests/test_cron_hidden.py": (
                "import unittest\n"
                "from src.cron import parse_field\n\n"
                "class TestCronHidden(unittest.TestCase):\n"
                "    def test_invalid_step_and_range(self):\n"
                "        with self.assertRaises(ValueError):\n"
                "            parse_field('*/0', 0, 59)\n"
                "        with self.assertRaises(ValueError):\n"
                "            parse_field('10-5', 0, 59)\n"
            ),
        },
    ),
    EvalTask(
        task_id="rft_10_template_expander",
        category="parser",
        description="Fix template expander supporting defaults and escaped braces",
        prompt=(
            "Fix `src/template.py` so `render_template(tpl, ctx)` replaces `{{key}}` and "
            "`{{key|default}}` from `ctx` (stripping whitespace around key/default), treats `\\{{` "
            "as a literal `{{`, and raises `KeyError` when a key without default is missing. Run tests."
        ),
        files={
            "src/__init__.py": "",
            "src/template.py": (
                "import re\n\n"
                "def render_template(tpl: str, ctx: dict[str, str]) -> str:\n"
                "    return re.sub(r'\\{\\{(.*?)\\}\\}', lambda m: str(ctx[m.group(1)]), tpl)\n"
            ),
            "tests/test_template.py": (
                "import unittest\n"
                "from src.template import render_template\n\n"
                "class TestTemplate(unittest.TestCase):\n"
                "    def test_defaults_and_escaping(self):\n"
                "        got = render_template('Hi {{ name | guest }}, literal \\{{x}}!', {})\n"
                "        self.assertEqual(got, 'Hi guest, literal {{x}}!')\n"
                "        self.assertEqual(render_template('{{ a | b }}', {'a': 'ok'}), 'ok')\n"
                "    def test_missing_raises(self):\n"
                "        with self.assertRaises(KeyError):\n"
                "            render_template('Hello {{missing}}', {})\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
        hidden_test_files={
            "tests/test_tpl_hidden.py": (
                "import unittest\n"
                "from src.template import render_template\n\n"
                "class TestTplHidden(unittest.TestCase):\n"
                "    def test_empty_default_and_multiple_vars(self):\n"
                "        self.assertEqual(render_template('[{{x|}}]-[{{y}}]', {'y': '2'}), '[]-[2]')\n"
            ),
        },
    ),
    EvalTask(
        task_id="rft_11_csv_line_parser",
        category="parser",
        description="Write RFC-4180 CSV line parser without stdlib csv",
        prompt=(
            "Fix `src/csvline.py` so `parse_csv_line(line)` parses a single CSV row handling "
            "quoted fields with commas, doubled quotes (`\"\"` -> `\"`), empty fields, and raises "
            "`ValueError` on unclosed quotes (do not import `csv`). Run `tests/test_csvline.py`."
        ),
        files={
            "src/__init__.py": "",
            "src/csvline.py": (
                "def parse_csv_line(line: str) -> list[str]:\n"
                "    return line.split(',')\n"
            ),
            "tests/test_csvline.py": (
                "import unittest\n"
                "from src.csvline import parse_csv_line\n\n"
                "class TestCsvLine(unittest.TestCase):\n"
                "    def test_quotes_and_escaped_quotes(self):\n"
                "        self.assertEqual(parse_csv_line('a,\"b,c\",\"d\"\"e\",'), ['a', 'b,c', 'd\"e', ''])\n"
                "    def test_unclosed_quote(self):\n"
                "        with self.assertRaises(ValueError):\n"
                "            parse_csv_line('a,\"unclosed')\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
        hidden_test_files={
            "tests/test_csvline_hidden.py": (
                "import unittest\n"
                "from src.csvline import parse_csv_line\n\n"
                "class TestCsvHidden(unittest.TestCase):\n"
                "    def test_empty_and_all_quoted(self):\n"
                "        self.assertEqual(parse_csv_line('\"\",\"\"\"\"'), ['', '\"'])\n"
                "        self.assertEqual(parse_csv_line(''), [''])\n"
            ),
        },
    ),
    EvalTask(
        task_id="rft_12_semver_matcher",
        category="parser",
        description="Fix SemVer parser, precedence comparator, and caret range matcher",
        prompt=(
            "Fix `src/semver.py` so `parse_semver(s)` parses `MAJOR.MINOR.PATCH[-prerelease][+build]`, "
            "`compare_semver(a, b)` returns `-1/0/1` ignoring build metadata and ordering prereleases "
            "below release (comparing numeric identifiers numerically), and `satisfies_caret(ver, req)` "
            "implements npm caret (`^`) semantics for `^1.2.3`, `^0.2.3`, and `^0.0.3`. Run tests."
        ),
        files={
            "src/__init__.py": "",
            "src/semver.py": (
                "def parse_semver(s: str):\n"
                "    parts = s.split('.')\n"
                "    return tuple(int(p) for p in parts)\n\n"
                "def compare_semver(a: str, b: str) -> int:\n"
                "    pa, pb = parse_semver(a), parse_semver(b)\n"
                "    return (pa > pb) - (pa < pb)\n\n"
                "def satisfies_caret(ver: str, req: str) -> bool:\n"
                "    return compare_semver(ver, req.lstrip('^')) >= 0\n"
            ),
            "tests/test_semver.py": (
                "import unittest\n"
                "from src.semver import compare_semver, satisfies_caret\n\n"
                "class TestSemver(unittest.TestCase):\n"
                "    def test_compare(self):\n"
                "        self.assertEqual(compare_semver('1.0.0-alpha.2', '1.0.0-alpha.10'), -1)\n"
                "        self.assertEqual(compare_semver('1.0.0-rc.1', '1.0.0'), -1)\n"
                "        self.assertEqual(compare_semver('1.0.0+build1', '1.0.0+build2'), 0)\n"
                "    def test_caret(self):\n"
                "        self.assertTrue(satisfies_caret('1.9.0', '^1.2.3'))\n"
                "        self.assertFalse(satisfies_caret('2.0.0', '^1.2.3'))\n"
                "        self.assertTrue(satisfies_caret('0.2.9', '^0.2.3'))\n"
                "        self.assertFalse(satisfies_caret('0.3.0', '^0.2.3'))\n"
                "        self.assertFalse(satisfies_caret('0.0.4', '^0.0.3'))\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
        hidden_test_files={
            "tests/test_semver_hidden.py": (
                "import unittest\n"
                "from src.semver import compare_semver, satisfies_caret\n\n"
                "class TestSemverHidden(unittest.TestCase):\n"
                "    def test_numeric_vs_string_prerelease(self):\n"
                "        self.assertEqual(compare_semver('1.0.0-1', '1.0.0-alpha'), -1)\n"
                "        self.assertTrue(satisfies_caret('0.0.3', '^0.0.3'))\n"
            ),
        },
    ),
    # ==================================================================
    # 3. Stateful Line/Text & Document Processing (6 tasks)
    # ==================================================================
    EvalTask(
        task_id="rft_13_fenced_blocks",
        category="document",
        description="Fix fenced code block extractor handling backticks and tildes",
        prompt=(
            "Fix `src/fences.py` so `extract_code_blocks(md)` extracts `(lang, code)` tuples for "
            "fenced blocks using 3+ backticks or 3+ tildes (closing fence must match fence char "
            "and have length >= opening fence; nested shorter fences stay inside the block). Run tests."
        ),
        files={
            "src/__init__.py": "",
            "src/fences.py": (
                "def extract_code_blocks(md: str) -> list[tuple[str, str]]:\n"
                "    blocks = []\n"
                "    in_block = False\n"
                "    lang, buf = '', []\n"
                "    for line in md.splitlines():\n"
                "        if line.startswith('```'):\n"
                "            if not in_block:\n"
                "                in_block, lang, buf = True, line[3:].strip(), []\n"
                "            else:\n"
                "                blocks.append((lang, '\\n'.join(buf)))\n"
                "                in_block = False\n"
                "        elif in_block:\n"
                "            buf.append(line)\n"
                "    return blocks\n"
            ),
            "tests/test_fences.py": (
                "import unittest\n"
                "from src.fences import extract_code_blocks\n\n"
                "class TestFences(unittest.TestCase):\n"
                "    def test_nested_and_tilde_fences(self):\n"
                "        md = (\n"
                "            '````md\\n'\n"
                "            '```py\\n'\n"
                "            'x = 1\\n'\n"
                "            '```\\n'\n"
                "            '````\\n'\n"
                "            '~~~bash\\n'\n"
                "            'echo hi\\n'\n"
                "            '~~~\\n'\n"
                "        )\n"
                "        self.assertEqual(\n"
                "            extract_code_blocks(md),\n"
                "            [('md', '```py\\nx = 1\\n```'), ('bash', 'echo hi')],\n"
                "        )\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
        hidden_test_files={
            "tests/test_fences_hidden.py": (
                "import unittest\n"
                "from src.fences import extract_code_blocks\n\n"
                "class TestFencesHidden(unittest.TestCase):\n"
                "    def test_closing_fence_no_info_string(self):\n"
                "        md = '```python\\n```not_close\\nprint(1)\\n```\\n'\n"
                "        self.assertEqual(extract_code_blocks(md), [('python', '```not_close\\nprint(1)')])\n"
            ),
        },
    ),
    EvalTask(
        task_id="rft_14_md_link_extractor",
        category="document",
        description="Extract Markdown links while skipping fenced and inline code",
        prompt=(
            "Create `src/mdlinks.py` implementing `extract_links(md) -> list[tuple[str, str]]` "
            "returning `(text, url)` for `[text](url)` links (excluding image links `![alt](url)`), "
            "ignoring anything inside fenced code blocks (``` or ~~~) or inline backtick spans. "
            "Make `tests/test_mdlinks.py` pass."
        ),
        files={
            "src/__init__.py": "",
            "tests/test_mdlinks.py": (
                "import unittest\n"
                "from src.mdlinks import extract_links\n\n"
                "class TestMdLinks(unittest.TestCase):\n"
                "    def test_skip_code_and_images(self):\n"
                "        md = (\n"
                "            'See [Docs](https://a.test) and ![logo](img.png) and `[fake](no)`.\\n'\n"
                "            '```\\n'\n"
                "            '[ignored](https://b.test)\\n'\n"
                "            '```\\n'\n"
                "            'Also [API](/api).\\n'\n"
                "        )\n"
                "        self.assertEqual(extract_links(md), [('Docs', 'https://a.test'), ('API', '/api')])\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
        hidden_test_files={
            "tests/test_mdlinks_hidden.py": (
                "import unittest\n"
                "from src.mdlinks import extract_links\n\n"
                "class TestMdLinksHidden(unittest.TestCase):\n"
                "    def test_tilde_fence_and_double_backticks(self):\n"
                "        md = '``[x](y)`` [real](u)\\n~~~\\n[nope](z)\\n~~~\\n'\n"
                "        self.assertEqual(extract_links(md), [('real', 'u')])\n"
            ),
        },
    ),
    EvalTask(
        task_id="rft_15_diff_hunk_mapper",
        category="document",
        description="Parse unified diff hunks into added/removed line numbers",
        prompt=(
            "Create `src/diffmap.py` implementing `parse_added_removed(diff_text) -> dict` "
            "returning `{'added': [(new_lineno, text), ...], 'removed': [(old_lineno, text), ...]}` "
            "by tracking unified diff `@@ -old_start[,old_count] +new_start[,new_count] @@` hunks "
            "and ignoring `---`/`+++` headers and `\\ No newline` lines. Run `tests/test_diffmap.py`."
        ),
        files={
            "src/__init__.py": "",
            "tests/test_diffmap.py": (
                "import unittest\n"
                "from src.diffmap import parse_added_removed\n\n"
                "class TestDiffMap(unittest.TestCase):\n"
                "    def test_hunk_line_numbers(self):\n"
                "        diff = (\n"
                "            '--- a/foo.py\\n'\n"
                "            '+++ b/foo.py\\n'\n"
                "            '@@ -10,4 +10,4 @@ def f():\\n'\n"
                "            ' keep\\n'\n"
                "            '-old1\\n'\n"
                "            '+new1\\n'\n"
                "            '+new2\\n'\n"
                "            ' tail\\n'\n"
                "        )\n"
                "        got = parse_added_removed(diff)\n"
                "        self.assertEqual(got['removed'], [(11, 'old1')])\n"
                "        self.assertEqual(got['added'], [(11, 'new1'), (12, 'new2')])\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
        hidden_test_files={
            "tests/test_diffmap_hidden.py": (
                "import unittest\n"
                "from src.diffmap import parse_added_removed\n\n"
                "class TestDiffHidden(unittest.TestCase):\n"
                "    def test_two_hunks(self):\n"
                "        diff = '@@ -1 +1 @@\\n-a\\n+b\\n@@ -20,2 +20,1 @@\\n x\\n-y\\n'\n"
                "        got = parse_added_removed(diff)\n"
                "        self.assertEqual(got['removed'], [(1, 'a'), (21, 'y')])\n"
                "        self.assertEqual(got['added'], [(1, 'b')])\n"
            ),
        },
    ),
    EvalTask(
        task_id="rft_16_indent_outline",
        category="document",
        description="Parse indented bullet outline into nested tree",
        prompt=(
            "Fix `src/outline.py` so `parse_outline(text)` parses 2-space indented `- item` lines "
            "into a list of `{'title': str, 'children': [...]}` dicts (ignoring blank lines; raising "
            "`ValueError` if indent increases by more than one level at once). Run tests."
        ),
        files={
            "src/__init__.py": "",
            "src/outline.py": (
                "def parse_outline(text: str) -> list[dict]:\n"
                "    return [{'title': ln.strip('- '), 'children': []} for ln in text.splitlines() if ln.strip()]\n"
            ),
            "tests/test_outline.py": (
                "import unittest\n"
                "from src.outline import parse_outline\n\n"
                "class TestOutline(unittest.TestCase):\n"
                "    def test_nested_tree(self):\n"
                "        txt = '- Root\\n  - Child 1\\n    - Leaf\\n  - Child 2\\n- Root 2\\n'\n"
                "        got = parse_outline(txt)\n"
                "        self.assertEqual(len(got), 2)\n"
                "        self.assertEqual(got[0]['children'][0]['children'][0]['title'], 'Leaf')\n"
                "        self.assertEqual(got[0]['children'][1]['title'], 'Child 2')\n"
                "    def test_bad_jump(self):\n"
                "        with self.assertRaises(ValueError):\n"
                "            parse_outline('- Root\\n    - TooDeep\\n')\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
        hidden_test_files={
            "tests/test_outline_hidden.py": (
                "import unittest\n"
                "from src.outline import parse_outline\n\n"
                "class TestOutlineHidden(unittest.TestCase):\n"
                "    def test_blank_lines_ignored(self):\n"
                "        got = parse_outline('\\n- A\\n\\n  - B\\n')\n"
                "        self.assertEqual(got, [{'title': 'A', 'children': [{'title': 'B', 'children': []}]}])\n"
            ),
        },
    ),
    EvalTask(
        task_id="rft_17_multiline_log_parser",
        category="document",
        description="Aggregate multi-line stack traces into structured log entries",
        prompt=(
            "Fix `src/logagg.py` so `parse_logs(text)` groups lines starting with "
            "`YYYY-MM-DD HH:MM:SS LEVEL message` together with any following continuation lines "
            "(like tracebacks), returning `[{'timestamp': ..., 'level': ..., 'message': ...}]`. Run tests."
        ),
        files={
            "src/__init__.py": "",
            "src/logagg.py": (
                "def parse_logs(text: str) -> list[dict]:\n"
                "    out = []\n"
                "    for ln in text.splitlines():\n"
                "        parts = ln.split(' ', 3)\n"
                "        if len(parts) == 4:\n"
                "            out.append({'timestamp': parts[0] + ' ' + parts[1], 'level': parts[2], 'message': parts[3]})\n"
                "    return out\n"
            ),
            "tests/test_logagg.py": (
                "import unittest\n"
                "from src.logagg import parse_logs\n\n"
                "class TestLogAgg(unittest.TestCase):\n"
                "    def test_multiline_traceback(self):\n"
                "        raw = (\n"
                "            '2026-01-01 10:00:00 INFO started\\n'\n"
                "            '2026-01-01 10:00:01 ERROR crash\\n'\n"
                "            'Traceback (most recent call last):\\n'\n"
                "            '  File \"a.py\", line 1\\n'\n"
                "            '2026-01-01 10:00:02 WARN recovered\\n'\n"
                "        )\n"
                "        got = parse_logs(raw)\n"
                "        self.assertEqual(len(got), 3)\n"
                "        self.assertIn('Traceback', got[1]['message'])\n"
                "        self.assertIn('File \"a.py\"', got[1]['message'])\n"
                "        self.assertEqual(got[2]['level'], 'WARN')\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
        hidden_test_files={
            "tests/test_logagg_hidden.py": (
                "import unittest\n"
                "from src.logagg import parse_logs\n\n"
                "class TestLogHidden(unittest.TestCase):\n"
                "    def test_leading_junk_ignored(self):\n"
                "        got = parse_logs('orphan line\\n2026-01-01 00:00:00 INFO ok\\n')\n"
                "        self.assertEqual(len(got), 1)\n"
                "        self.assertEqual(got[0]['message'], 'ok')\n"
            ),
        },
    ),
    EvalTask(
        task_id="rft_18_flat_yaml_subset",
        category="document",
        description="Parse simple nested YAML mapping + list subset",
        prompt=(
            "Create `src/mini_yaml.py` implementing `loads_mini_yaml(text) -> dict` supporting "
            "2-space nested mappings, `- item` lists under a key, comments starting with `#`, "
            "and scalar types (`true`/`false`, ints, floats, quoted/unquoted strings) without "
            "importing `yaml`. Make `tests/test_mini_yaml.py` pass."
        ),
        files={
            "src/__init__.py": "",
            "tests/test_mini_yaml.py": (
                "import unittest\n"
                "from src.mini_yaml import loads_mini_yaml\n\n"
                "class TestMiniYaml(unittest.TestCase):\n"
                "    def test_nested_map_and_list(self):\n"
                "        doc = (\n"
                "            '# config\\n'\n"
                "            'name: \"app\"\\n'\n"
                "            'retries: 3\\n'\n"
                "            'debug: false\\n'\n"
                "            'server:\\n'\n"
                "            '  port: 8080\\n'\n"
                "            '  tags:\\n'\n"
                "            '    - web\\n'\n"
                "            '    - api\\n'\n"
                "        )\n"
                "        got = loads_mini_yaml(doc)\n"
                "        self.assertEqual(got['name'], 'app')\n"
                "        self.assertEqual(got['retries'], 3)\n"
                "        self.assertIs(got['debug'], False)\n"
                "        self.assertEqual(got['server']['port'], 8080)\n"
                "        self.assertEqual(got['server']['tags'], ['web', 'api'])\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
        hidden_test_files={
            "tests/test_mini_yaml_hidden.py": (
                "import unittest\n"
                "from src.mini_yaml import loads_mini_yaml\n\n"
                "class TestMiniYamlHidden(unittest.TestCase):\n"
                "    def test_float_and_true(self):\n"
                "        got = loads_mini_yaml('ratio: 0.5\\nok: true\\n')\n"
                "        self.assertEqual(got['ratio'], 0.5)\n"
                "        self.assertIs(got['ok'], True)\n"
            ),
        },
    ),
    # ==================================================================
    # 4. Algorithms, Intervals & Graphs (6 tasks)
    # ==================================================================
    EvalTask(
        task_id="rft_19_calendar_free_slots",
        category="algo",
        description="Compute free meeting slots across overlapping busy schedules",
        prompt=(
            "Fix `src/calendar_slots.py` so `find_free_slots(busy, day_start, day_end, min_duration)` "
            "clips busy intervals to `[day_start, day_end]`, merges overlaps, and returns all free "
            "`(start, end)` gaps with `end - start >= min_duration`. Run tests."
        ),
        files={
            "src/__init__.py": "",
            "src/calendar_slots.py": (
                "def find_free_slots(busy, day_start: int, day_end: int, min_duration: int):\n"
                "    slots = []\n"
                "    cur = day_start\n"
                "    for s, e in busy:\n"
                "        if s - cur >= min_duration:\n"
                "            slots.append((cur, s))\n"
                "        cur = e\n"
                "    if day_end - cur >= min_duration:\n"
                "        slots.append((cur, day_end))\n"
                "    return slots\n"
            ),
            "tests/test_calendar_slots.py": (
                "import unittest\n"
                "from src.calendar_slots import find_free_slots\n\n"
                "class TestSlots(unittest.TestCase):\n"
                "    def test_unsorted_overlapping_and_out_of_bounds(self):\n"
                "        busy = [(14, 16), (8, 10), (10, 12), (11, 13), (17, 20)]\n"
                "        self.assertEqual(find_free_slots(busy, 9, 18, 1), [(13, 14), (16, 17)])\n"
                "    def test_empty_busy(self):\n"
                "        self.assertEqual(find_free_slots([], 9, 12, 2), [(9, 12)])\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
        hidden_test_files={
            "tests/test_slots_hidden.py": (
                "import unittest\n"
                "from src.calendar_slots import find_free_slots\n\n"
                "class TestSlotsHidden(unittest.TestCase):\n"
                "    def test_contained_interval(self):\n"
                "        self.assertEqual(find_free_slots([(10, 15), (11, 12)], 9, 17, 2), [(15, 17)])\n"
            ),
        },
    ),
    EvalTask(
        task_id="rft_20_toposort_cycle",
        category="algo",
        description="Deterministic Kahn topological sort with cycle detection",
        prompt=(
            "Fix `src/topo.py` so `topo_sort(deps)` takes `{node: [prereq, ...]}` (including prereqs "
            "that aren't keys in `deps`), returns a lexicographically smallest valid build order "
            "(all prereqs before dependents), and raises `ValueError` if a cycle exists. Run tests."
        ),
        files={
            "src/__init__.py": "",
            "src/topo.py": (
                "def topo_sort(deps: dict[str, list[str]]) -> list[str]:\n"
                "    return sorted(deps.keys())\n"
            ),
            "tests/test_topo.py": (
                "import unittest\n"
                "from src.topo import topo_sort\n\n"
                "class TestTopo(unittest.TestCase):\n"
                "    def test_order_and_implicit_nodes(self):\n"
                "        order = topo_sort({'app': ['lib', 'ui'], 'ui': ['lib']})\n"
                "        self.assertEqual(order, ['lib', 'ui', 'app'])\n"
                "    def test_cycle_raises(self):\n"
                "        with self.assertRaises(ValueError):\n"
                "            topo_sort({'a': ['b'], 'b': ['a']})\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
        hidden_test_files={
            "tests/test_topo_hidden.py": (
                "import unittest\n"
                "from src.topo import topo_sort\n\n"
                "class TestTopoHidden(unittest.TestCase):\n"
                "    def test_lex_smallest(self):\n"
                "        self.assertEqual(topo_sort({'c': ['a'], 'b': []}), ['a', 'b', 'c'])\n"
            ),
        },
    ),
    EvalTask(
        task_id="rft_21_dijkstra_path",
        category="algo",
        description="Fix weighted shortest path (Dijkstra) with path reconstruction",
        prompt=(
            "Fix `src/graph.py` so `shortest_path(edges, start, goal)` takes weighted directed edges "
            "`[(u, v, w), ...]` (raising `ValueError` on negative weights) and returns `(cost, [path])` "
            "or `None` if unreachable. Run `tests/test_graph.py`."
        ),
        files={
            "src/__init__.py": "",
            "src/graph.py": (
                "from collections import deque\n\n"
                "def shortest_path(edges, start: str, goal: str):\n"
                "    adj = {}\n"
                "    for u, v, w in edges:\n"
                "        adj.setdefault(u, []).append((v, w))\n"
                "    q = deque([(start, [start], 0)])\n"
                "    seen = {start}\n"
                "    while q:\n"
                "        u, path, cost = q.popleft()\n"
                "        if u == goal:\n"
                "            return cost, path\n"
                "        for v, w in adj.get(u, []):\n"
                "            if v not in seen:\n"
                "                seen.add(v)\n"
                "                q.append((v, path + [v], cost + w))\n"
                "    return None\n"
            ),
            "tests/test_graph.py": (
                "import unittest\n"
                "from src.graph import shortest_path\n\n"
                "class TestGraph(unittest.TestCase):\n"
                "    def test_weighted_not_bfs(self):\n"
                "        edges = [('a', 'c', 10), ('a', 'b', 2), ('b', 'c', 3)]\n"
                "        self.assertEqual(shortest_path(edges, 'a', 'c'), (5, ['a', 'b', 'c']))\n"
                "    def test_unreachable_and_negative(self):\n"
                "        self.assertIsNone(shortest_path([('a', 'b', 1)], 'a', 'z'))\n"
                "        with self.assertRaises(ValueError):\n"
                "            shortest_path([('a', 'b', -1)], 'a', 'b')\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
        hidden_test_files={
            "tests/test_graph_hidden.py": (
                "import unittest\n"
                "from src.graph import shortest_path\n\n"
                "class TestGraphHidden(unittest.TestCase):\n"
                "    def test_same_start_goal(self):\n"
                "        self.assertEqual(shortest_path([], 'a', 'a'), (0, ['a']))\n"
            ),
        },
    ),
    EvalTask(
        task_id="rft_22_rle_codec",
        category="algo",
        description="Fix lossless run-length encoder/decoder with digit & escape handling",
        prompt=(
            "Fix `src/rle.py` so `encode(s)` and `decode(s)` round-trip arbitrary strings INCLUDING "
            "digits and backslashes (escape digits and `\\` with `\\`, and only emit counts > 1, "
            "or any unambiguous lossless format passing `tests/test_rle.py` — check the exact format "
            "assertions in `tests/test_rle.py`). Run tests."
        ),
        files={
            "src/__init__.py": "",
            "src/rle.py": (
                "def encode(s: str) -> str:\n"
                "    return s\n\n"
                "def decode(s: str) -> str:\n"
                "    return s\n"
            ),
            "tests/test_rle.py": (
                "import unittest\n"
                "from src.rle import encode, decode\n\n"
                "class TestRLE(unittest.TestCase):\n"
                "    def test_format_and_roundtrip(self):\n"
                "        self.assertEqual(encode('aaabbc'), '3a2bc')\n"
                "        for sample in ['', 'a', 'aaabbc', 'a111b\\\\c', '123', '\\\\\\\\', 'a' * 12]:\n"
                "            self.assertEqual(decode(encode(sample)), sample)\n"
                "    def test_invalid_decode(self):\n"
                "        with self.assertRaises(ValueError):\n"
                "            decode('12')\n"
                "        with self.assertRaises(ValueError):\n"
                "            decode('abc\\\\')\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
        hidden_test_files={
            "tests/test_rle_hidden.py": (
                "import unittest\n"
                "from src.rle import encode, decode\n\n"
                "class TestRLEHidden(unittest.TestCase):\n"
                "    def test_long_digit_run(self):\n"
                "        s = '9' * 15 + 'x'\n"
                "        self.assertEqual(decode(encode(s)), s)\n"
            ),
        },
    ),
    EvalTask(
        task_id="rft_23_sliding_window_stats",
        category="algo",
        description="Fix sliding window mean and median tracker",
        prompt=(
            "Fix `src/win_stats.py` so `SlidingWindow(size)` maintains the last `size` pushed floats "
            "and returns exact `mean()`, `median()`, and `max()` (raising `ValueError` if empty). "
            "Run `tests/test_win_stats.py`."
        ),
        files={
            "src/__init__.py": "",
            "src/win_stats.py": (
                "class SlidingWindow:\n"
                "    def __init__(self, size: int):\n"
                "        self.size = size\n"
                "        self.items = []\n"
                "    def push(self, x: float) -> None:\n"
                "        self.items.append(float(x))\n"
                "    def mean(self) -> float:\n"
                "        return sum(self.items) / len(self.items)\n"
                "    def median(self) -> float:\n"
                "        s = sorted(self.items)\n"
                "        return s[len(s) // 2]\n"
                "    def max(self) -> float:\n"
                "        return max(self.items)\n"
            ),
            "tests/test_win_stats.py": (
                "import unittest\n"
                "from src.win_stats import SlidingWindow\n\n"
                "class TestWinStats(unittest.TestCase):\n"
                "    def test_even_and_eviction(self):\n"
                "        w = SlidingWindow(4)\n"
                "        for v in [10, 1, 2, 3, 4]:\n"
                "            w.push(v)\n"
                "        self.assertAlmostEqual(w.mean(), 2.5)\n"
                "        self.assertAlmostEqual(w.median(), 2.5)\n"
                "        self.assertAlmostEqual(w.max(), 4.0)\n"
                "    def test_empty_raises(self):\n"
                "        w = SlidingWindow(3)\n"
                "        with self.assertRaises(ValueError):\n"
                "            w.mean()\n"
                "        with self.assertRaises(ValueError):\n"
                "            w.median()\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
        hidden_test_files={
            "tests/test_win_hidden.py": (
                "import unittest\n"
                "from src.win_stats import SlidingWindow\n\n"
                "class TestWinHidden(unittest.TestCase):\n"
                "    def test_max_empty_and_bad_size(self):\n"
                "        with self.assertRaises(ValueError):\n"
                "            SlidingWindow(0)\n"
                "        w = SlidingWindow(2)\n"
                "        with self.assertRaises(ValueError):\n"
                "            w.max()\n"
            ),
        },
    ),
    EvalTask(
        task_id="rft_24_interval_subtract",
        category="algo",
        description="Implement interval union and interval subtraction",
        prompt=(
            "Create `src/ranges.py` with `subtract_intervals(base, remove)` where `base` and `remove` "
            "are lists of `[start, end]` half-open intervals (`start < end`). Merge `base` first, "
            "remove all sub-intervals covered by `remove`, and return sorted merged remaining intervals. "
            "Make `tests/test_ranges.py` pass."
        ),
        files={
            "src/__init__.py": "",
            "tests/test_ranges.py": (
                "import unittest\n"
                "from src.ranges import subtract_intervals\n\n"
                "class TestRanges(unittest.TestCase):\n"
                "    def test_split_and_clip(self):\n"
                "        got = subtract_intervals([[0, 10], [8, 20]], [[3, 5], [15, 25]])\n"
                "        self.assertEqual(got, [[0, 3], [5, 15]])\n"
                "    def test_complete_removal(self):\n"
                "        self.assertEqual(subtract_intervals([[1, 5]], [[0, 10]]), [])\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
        hidden_test_files={
            "tests/test_ranges_hidden.py": (
                "import unittest\n"
                "from src.ranges import subtract_intervals\n\n"
                "class TestRangesHidden(unittest.TestCase):\n"
                "    def test_touching_and_unsorted_remove(self):\n"
                "        self.assertEqual(subtract_intervals([[0, 4], [4, 10]], [[6, 8], [2, 3]]), [[0, 2], [3, 6], [8, 10]])\n"
            ),
        },
    ),
    # ==================================================================
    # 5. Multi-File Refactors & CLI Flags (6 tasks)
    # ==================================================================
    EvalTask(
        task_id="rft_25_rename_symbol_3files",
        category="refactor",
        description="Rename compute_fee -> calculate_shipping across 3 files",
        prompt=(
            "Rename `compute_fee` to `calculate_shipping` across `src/shipping.py`, `src/checkout.py`, "
            "and `tests/test_checkout.py` (no leftover references to `compute_fee`). Run tests."
        ),
        files={
            "src/__init__.py": "",
            "src/shipping.py": (
                "def compute_fee(weight_kg: float, express: bool = False) -> float:\n"
                "    base = 5.0 + 2.0 * weight_kg\n"
                "    return round(base * 1.5 if express else base, 2)\n"
            ),
            "src/checkout.py": (
                "from src.shipping import compute_fee\n\n"
                "def order_total(subtotal: float, weight_kg: float, express: bool = False) -> float:\n"
                "    return round(subtotal + compute_fee(weight_kg, express=express), 2)\n"
            ),
            "tests/test_checkout.py": (
                "import unittest\n"
                "from src.shipping import compute_fee\n"
                "from src.checkout import order_total\n\n"
                "class TestCheckout(unittest.TestCase):\n"
                "    def test_shipping(self):\n"
                "        self.assertEqual(compute_fee(2.0), 9.0)\n"
                "        self.assertEqual(order_total(20.0, 2.0, express=True), 33.5)\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
        extra_check=_make_check_symbol(
            ("src/shipping.py", "src/checkout.py", "tests/test_checkout.py"),
            "compute_fee",
            "calculate_shipping",
        ),
    ),
    EvalTask(
        task_id="rft_26_cli_reverse_unique",
        category="refactor",
        description="Add --reverse and --unique flags to line sorting CLI",
        prompt=(
            "Update `src/linesort.py` to support `--reverse` and `--unique` CLI flags (preserving "
            "case-sensitive sorting, deduplicating when `--unique` is passed, reversing when `--reverse` "
            "is passed). Run `tests/test_linesort.py`."
        ),
        files={
            "src/__init__.py": "",
            "src/linesort.py": (
                "import argparse, sys\n\n"
                "def main(argv=None):\n"
                "    p = argparse.ArgumentParser()\n"
                "    p.add_argument('path')\n"
                "    args = p.parse_args(argv)\n"
                "    lines = [l.strip() for l in open(args.path, encoding='utf-8') if l.strip()]\n"
                "    for l in sorted(lines):\n"
                "        print(l)\n\n"
                "if __name__ == '__main__':\n"
                "    main()\n"
            ),
            "tests/test_linesort.py": (
                "import subprocess, sys, tempfile, unittest\n"
                "from pathlib import Path\n\n"
                "class TestLineSort(unittest.TestCase):\n"
                "    def test_unique_and_reverse(self):\n"
                "        with tempfile.TemporaryDirectory() as td:\n"
                "            f = Path(td) / 'in.txt'\n"
                "            f.write_text('b\\na\\nb\\nc\\n', encoding='utf-8')\n"
                "            r = subprocess.run([sys.executable, 'src/linesort.py', '--unique', '--reverse', str(f)], capture_output=True, text=True, check=True)\n"
                "            self.assertEqual(r.stdout.splitlines(), ['c', 'b', 'a'])\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
        hidden_test_files={
            "tests/test_linesort_hidden.py": (
                "import subprocess, sys, tempfile, unittest\n"
                "from pathlib import Path\n\n"
                "class TestLineSortHidden(unittest.TestCase):\n"
                "    def test_reverse_keeps_dups(self):\n"
                "        with tempfile.TemporaryDirectory() as td:\n"
                "            f = Path(td) / 'in.txt'\n"
                "            f.write_text('b\\na\\nb\\n', encoding='utf-8')\n"
                "            r = subprocess.run([sys.executable, 'src/linesort.py', '--reverse', str(f)], capture_output=True, text=True, check=True)\n"
                "            self.assertEqual(r.stdout.splitlines(), ['b', 'b', 'a'])\n"
            ),
        },
    ),
    EvalTask(
        task_id="rft_27_cli_json_format",
        category="refactor",
        description="Add --format json output flag to word-count CLI",
        prompt=(
            "Update `src/wc_cli.py` to support `--format {text,json}` (default `text`). In `json` "
            "mode print a JSON object with keys `lines`, `words`, `chars`. Run `tests/test_wc_cli.py`."
        ),
        files={
            "src/__init__.py": "",
            "src/wc_cli.py": (
                "import argparse\n\n"
                "def main(argv=None):\n"
                "    p = argparse.ArgumentParser()\n"
                "    p.add_argument('path')\n"
                "    args = p.parse_args(argv)\n"
                "    txt = open(args.path, encoding='utf-8').read()\n"
                "    print(f'{len(txt.splitlines())} {len(txt.split())} {len(txt)}')\n\n"
                "if __name__ == '__main__':\n"
                "    main()\n"
            ),
            "tests/test_wc_cli.py": (
                "import json, subprocess, sys, tempfile, unittest\n"
                "from pathlib import Path\n\n"
                "class TestWcCli(unittest.TestCase):\n"
                "    def test_json_mode(self):\n"
                "        with tempfile.TemporaryDirectory() as td:\n"
                "            f = Path(td) / 's.txt'\n"
                "            f.write_text('hello world\\nfoo\\n', encoding='utf-8')\n"
                "            r = subprocess.run([sys.executable, 'src/wc_cli.py', '--format', 'json', str(f)], capture_output=True, text=True, check=True)\n"
                "            self.assertEqual(json.loads(r.stdout), {'lines': 2, 'words': 3, 'chars': 16})\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
    ),
    EvalTask(
        task_id="rft_28_split_module_shim",
        category="refactor",
        description="Split monolithic utils.py into math_ops.py & text_ops.py with re-exports",
        prompt=(
            "Refactor `src/utils.py` by moving `clamp` and `lerp` into `src/math_ops.py`, moving "
            "`truncate` into `src/text_ops.py`, and keeping `src/utils.py` re-exporting all three "
            "for backwards compatibility. Make `tests/test_split.py` pass."
        ),
        files={
            "src/__init__.py": "",
            "src/utils.py": (
                "def clamp(x: float, lo: float, hi: float) -> float:\n"
                "    return max(lo, min(hi, x))\n\n"
                "def lerp(a: float, b: float, t: float) -> float:\n"
                "    return a + (b - a) * t\n\n"
                "def truncate(s: str, limit: int) -> str:\n"
                "    return s if len(s) <= limit else s[:limit - 3] + '...'\n"
            ),
            "tests/test_split.py": (
                "import unittest\n"
                "from src import utils\n"
                "from src.math_ops import clamp, lerp\n"
                "from src.text_ops import truncate\n\n"
                "class TestSplit(unittest.TestCase):\n"
                "    def test_exports(self):\n"
                "        self.assertIs(utils.clamp, clamp)\n"
                "        self.assertIs(utils.lerp, lerp)\n"
                "        self.assertIs(utils.truncate, truncate)\n"
                "        self.assertEqual(clamp(15, 0, 10), 10)\n"
                "        self.assertEqual(lerp(0, 10, 0.25), 2.5)\n"
                "        self.assertEqual(truncate('abcdefg', 6), 'abc...')\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
    ),
    EvalTask(
        task_id="rft_29_config_dataclass",
        category="refactor",
        description="Migrate dict config to typed ServiceConfig dataclass across 2 files",
        prompt=(
            "Create a `ServiceConfig` dataclass in `src/config.py` (`host: str = '127.0.0.1'`, "
            "`port: int = 8080`, `workers: int = 4`) with `from_dict(d)` validation (port 1..65535, "
            "workers >= 1, raising `ValueError` otherwise), and update `src/server.py` `format_bind(cfg)` "
            "to accept `ServiceConfig`. Run `tests/test_config.py`."
        ),
        files={
            "src/__init__.py": "",
            "src/config.py": "DEFAULT_CONFIG = {'host': '127.0.0.1', 'port': 8080, 'workers': 4}\n",
            "src/server.py": (
                "def format_bind(cfg: dict) -> str:\n"
                "    return f\"{cfg['host']}:{cfg['port']} ({cfg['workers']}w)\"\n"
            ),
            "tests/test_config.py": (
                "import unittest\n"
                "from src.config import ServiceConfig\n"
                "from src.server import format_bind\n\n"
                "class TestConfig(unittest.TestCase):\n"
                "    def test_dataclass_and_validation(self):\n"
                "        cfg = ServiceConfig.from_dict({'port': 9000})\n"
                "        self.assertEqual(format_bind(cfg), '127.0.0.1:9000 (4w)')\n"
                "        with self.assertRaises(ValueError):\n"
                "            ServiceConfig.from_dict({'port': 70000})\n"
                "        with self.assertRaises(ValueError):\n"
                "            ServiceConfig.from_dict({'workers': 0})\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
    ),
    EvalTask(
        task_id="rft_30_dry_run_runner",
        category="refactor",
        description="Add dry_run mode to file cleaner across cleaner.py and cli.py",
        prompt=(
            "Update `src/cleaner.py` `clean_tmp_files(root, dry_run=False)` so when `dry_run=True` "
            "it returns the sorted list of `.tmp` file paths that WOULD be deleted without actually "
            "deleting them, and wire `--dry-run` in `src/cli.py`. Run `tests/test_cleaner.py`."
        ),
        files={
            "src/__init__.py": "",
            "src/cleaner.py": (
                "from pathlib import Path\n\n"
                "def clean_tmp_files(root: Path) -> list[str]:\n"
                "    removed = []\n"
                "    for p in sorted(Path(root).rglob('*.tmp')):\n"
                "        p.unlink()\n"
                "        removed.append(p.name)\n"
                "    return removed\n"
            ),
            "src/cli.py": (
                "import argparse\n"
                "from pathlib import Path\n"
                "from src.cleaner import clean_tmp_files\n\n"
                "def main(argv=None):\n"
                "    p = argparse.ArgumentParser()\n"
                "    p.add_argument('root')\n"
                "    args = p.parse_args(argv)\n"
                "    for name in clean_tmp_files(Path(args.root)):\n"
                "        print(name)\n\n"
                "if __name__ == '__main__':\n"
                "    main()\n"
            ),
            "tests/test_cleaner.py": (
                "import subprocess, sys, tempfile, unittest\n"
                "from pathlib import Path\n\n"
                "class TestCleaner(unittest.TestCase):\n"
                "    def test_dry_run_preserves_files(self):\n"
                "        with tempfile.TemporaryDirectory() as td:\n"
                "            f = Path(td) / 'a.tmp'\n"
                "            f.write_text('x')\n"
                "            r = subprocess.run([sys.executable, '-m', 'src.cli', '--dry-run', td], capture_output=True, text=True, check=True)\n"
                "            self.assertEqual(r.stdout.splitlines(), ['a.tmp'])\n"
                "            self.assertTrue(f.exists())\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
    ),
    # ==================================================================
    # 6. Bugfix & Debugging Pipelines (6 tasks)
    # ==================================================================
    EvalTask(
        task_id="rft_31_sliding_quota",
        category="debug",
        description="Fix sliding-window request quota counter",
        prompt=(
            "Fix `src/quota.py` so `SlidingQuota(limit, window_s, clock)` allows at most `limit` "
            "requests per key within any sliding window `(now - window_s, now]` (pruning timestamps "
            "with `ts <= now - window_s` and NOT recording rejected requests). Run `tests/test_quota.py`."
        ),
        files={
            "src/__init__.py": "",
            "src/quota.py": (
                "class SlidingQuota:\n"
                "    def __init__(self, limit: int, window_s: float, clock):\n"
                "        self.limit = limit\n"
                "        self.window_s = window_s\n"
                "        self.clock = clock\n"
                "        self.hits = {}\n"
                "\n"
                "    def allow(self, key: str) -> bool:\n"
                "        now = self.clock()\n"
                "        q = self.hits.setdefault(key, [])\n"
                "        q.append(now)\n"
                "        return len(q) <= self.limit\n"
            ),
            "tests/test_quota.py": (
                "import unittest\n"
                "from src.quota import SlidingQuota\n\n"
                "class TestQuota(unittest.TestCase):\n"
                "    def test_sliding_and_rejected_not_counted(self):\n"
                "        t = [0.0]\n"
                "        q = SlidingQuota(2, 10.0, lambda: t[0])\n"
                "        self.assertTrue(q.allow('u'))\n"
                "        t[0] = 4.0\n"
                "        self.assertTrue(q.allow('u'))\n"
                "        t[0] = 6.0\n"
                "        self.assertFalse(q.allow('u'))\n"
                "        t[0] = 10.0\n"
                "        self.assertTrue(q.allow('u'))\n"
                "        self.assertFalse(q.allow('u'))\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
    ),
    EvalTask(
        task_id="rft_32_retry_backoff",
        category="debug",
        description="Fix exponential retry backoff helper with max_delay cap",
        prompt=(
            "Fix `src/retry.py` so `retry_call(fn, retries, base_delay, max_delay, sleep_fn)` "
            "attempts `fn()` up to `1 + retries` times, sleeps `min(max_delay, base_delay * 2**attempt)` "
            "ONLY between failed attempts (not after the final failure), and re-raises the last "
            "exception if all attempts fail. Run `tests/test_retry.py`."
        ),
        files={
            "src/__init__.py": "",
            "src/retry.py": (
                "def retry_call(fn, retries: int = 3, base_delay: float = 0.5, max_delay: float = 5.0, sleep_fn=None):\n"
                "    for attempt in range(retries):\n"
                "        try:\n"
                "            return fn()\n"
                "        except Exception:\n"
                "            if sleep_fn:\n"
                "                sleep_fn(base_delay * (2 ** attempt))\n"
                "    return None\n"
            ),
            "tests/test_retry.py": (
                "import unittest\n"
                "from src.retry import retry_call\n\n"
                "class TestRetry(unittest.TestCase):\n"
                "    def test_succeeds_on_last_retry_with_cap(self):\n"
                "        calls = [0]\n"
                "        sleeps = []\n"
                "        def flaky():\n"
                "            calls[0] += 1\n"
                "            if calls[0] < 4:\n"
                "                raise RuntimeError('boom')\n"
                "            return 'ok'\n"
                "        self.assertEqual(retry_call(flaky, retries=3, base_delay=1.0, max_delay=3.0, sleep_fn=sleeps.append), 'ok')\n"
                "        self.assertEqual(sleeps, [1.0, 2.0, 3.0])\n"
                "    def test_exhausted_raises_without_extra_sleep(self):\n"
                "        sleeps = []\n"
                "        with self.assertRaises(ValueError):\n"
                "            retry_call(lambda: (_ for _ in ()).throw(ValueError('x')), retries=2, base_delay=1.0, max_delay=10.0, sleep_fn=sleeps.append)\n"
                "        self.assertEqual(sleeps, [1.0, 2.0])\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
    ),
    EvalTask(
        task_id="rft_33_json_merge_patch",
        category="debug",
        description="Fix RFC 7396 JSON Merge Patch without mutating inputs",
        prompt=(
            "Fix `src/merge_patch.py` so `apply_merge_patch(target, patch)` implements RFC 7396: "
            "non-dict `patch` replaces `target`; dict `patch` merges recursively, deletes keys whose "
            "patch value is `None`, and NEVER mutates `target` or `patch`. Run `tests/test_merge_patch.py`."
        ),
        files={
            "src/__init__.py": "",
            "src/merge_patch.py": (
                "def apply_merge_patch(target, patch):\n"
                "    if isinstance(patch, dict) and isinstance(target, dict):\n"
                "        target.update(patch)\n"
                "        return target\n"
                "    return patch\n"
            ),
            "tests/test_merge_patch.py": (
                "import unittest\n"
                "from src.merge_patch import apply_merge_patch\n\n"
                "class TestMergePatch(unittest.TestCase):\n"
                "    def test_recursive_delete_and_immutability(self):\n"
                "        orig = {'a': {'b': 1, 'c': 2}, 'd': 3}\n"
                "        patch = {'a': {'b': None, 'e': 4}, 'd': None}\n"
                "        got = apply_merge_patch(orig, patch)\n"
                "        self.assertEqual(got, {'a': {'c': 2, 'e': 4}})\n"
                "        self.assertEqual(orig, {'a': {'b': 1, 'c': 2}, 'd': 3})\n"
                "    def test_non_dict_target(self):\n"
                "        self.assertEqual(apply_merge_patch([1, 2], {'a': 1, 'b': None}), {'a': 1})\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
    ),
    EvalTask(
        task_id="rft_34_query_string_parser",
        category="debug",
        description="Fix URL query string parser handling multi-values and percent decoding",
        prompt=(
            "Fix `src/qs.py` so `parse_qs_clean(query)` strips optional leading `?`, skips empty "
            "segments, percent-decodes keys and values (treating `+` as space), preserves repeated "
            "keys as lists of strings in order, and handles keys without `=` as `''`. Run tests."
        ),
        files={
            "src/__init__.py": "",
            "src/qs.py": (
                "def parse_qs_clean(query: str) -> dict[str, list[str]]:\n"
                "    out = {}\n"
                "    for part in query.split('&'):\n"
                "        k, v = part.split('=')\n"
                "        out[k] = [v]\n"
                "    return out\n"
            ),
            "tests/test_qs.py": (
                "import unittest\n"
                "from src.qs import parse_qs_clean\n\n"
                "class TestQS(unittest.TestCase):\n"
                "    def test_multi_percent_and_bare_key(self):\n"
                "        got = parse_qs_clean('?tag=a+b&tag=c%2Fd&&flag&empty=')\n"
                "        self.assertEqual(got, {'tag': ['a b', 'c/d'], 'flag': [''], 'empty': ['']})\n"
                "    def test_empty_query(self):\n"
                "        self.assertEqual(parse_qs_clean('?'), {})\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
    ),
    EvalTask(
        task_id="rft_35_safe_path_join",
        category="debug",
        description="Fix path traversal guard preventing prefix-collision bypass",
        prompt=(
            "Fix `src/safepath.py` so `safe_resolve(base_dir, user_path)` resolves `user_path` "
            "relative to `base_dir` and raises `ValueError` if `user_path` is absolute or escapes "
            "`base_dir` (including sibling prefix collisions like `/tmp/root2` vs `/tmp/root`). Run tests."
        ),
        files={
            "src/__init__.py": "",
            "src/safepath.py": (
                "from pathlib import Path\n\n"
                "def safe_resolve(base_dir: Path, user_path: str) -> Path:\n"
                "    base = Path(base_dir).resolve()\n"
                "    target = (base / user_path).resolve()\n"
                "    if not str(target).startswith(str(base)):\n"
                "        raise ValueError('escape')\n"
                "    return target\n"
            ),
            "tests/test_safepath.py": (
                "import tempfile, unittest\n"
                "from pathlib import Path\n"
                "from src.safepath import safe_resolve\n\n"
                "class TestSafePath(unittest.TestCase):\n"
                "    def test_blocks_prefix_collision_and_absolute(self):\n"
                "        with tempfile.TemporaryDirectory() as td:\n"
                "            root = Path(td) / 'root'\n"
                "            root.mkdir()\n"
                "            (Path(td) / 'root2').mkdir()\n"
                "            self.assertEqual(safe_resolve(root, 'sub/a.txt'), (root / 'sub/a.txt').resolve())\n"
                "            with self.assertRaises(ValueError):\n"
                "                safe_resolve(root, '../root2/secret.txt')\n"
                "            with self.assertRaises(ValueError):\n"
                "                safe_resolve(root, '/etc/passwd')\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
    ),
    EvalTask(
        task_id="rft_36_etl_pipeline_debug",
        category="debug",
        description="Fix 3-stage ETL pipeline (normalize, dedup, aggregate)",
        prompt=(
            "Debug and fix the 3-stage pipeline in `src/normalize.py`, `src/dedup.py`, and "
            "`src/aggregate.py` so `run_etl(rows)` trims/lowercases regions, keeps the LATEST "
            "record per `order_id` by `ts` (skipping cancelled orders AFTER dedup so a later "
            "cancellation overrides an earlier active order), and sums `amount` per region rounded "
            "to 2 decimals. Run `tests/test_etl.py`."
        ),
        files={
            "src/__init__.py": "",
            "src/normalize.py": (
                "def normalize_rows(rows):\n"
                "    return [dict(r, region=r['region'].strip()) for r in rows]\n"
            ),
            "src/dedup.py": (
                "def dedup_latest(rows):\n"
                "    seen = {}\n"
                "    for r in rows:\n"
                "        if r['order_id'] not in seen:\n"
                "            seen[r['order_id']] = r\n"
                "    return list(seen.values())\n"
            ),
            "src/aggregate.py": (
                "from src.normalize import normalize_rows\n"
                "from src.dedup import dedup_latest\n\n"
                "def run_etl(rows):\n"
                "    active = [r for r in normalize_rows(rows) if r['status'] != 'cancelled']\n"
                "    totals = {}\n"
                "    for r in dedup_latest(active):\n"
                "        totals[r['region']] = totals.get(r['region'], 0) + r['amount']\n"
                "    return totals\n"
            ),
            "tests/test_etl.py": (
                "import unittest\n"
                "from src.aggregate import run_etl\n\n"
                "class TestETL(unittest.TestCase):\n"
                "    def test_cancel_overrides_and_latest_wins(self):\n"
                "        rows = [\n"
                "            {'order_id': '1', 'ts': 10, 'region': ' US ', 'status': 'paid', 'amount': 10.1},\n"
                "            {'order_id': '1', 'ts': 20, 'region': 'us', 'status': 'cancelled', 'amount': 10.1},\n"
                "            {'order_id': '2', 'ts': 5, 'region': 'EU', 'status': 'paid', 'amount': 5.0},\n"
                "            {'order_id': '2', 'ts': 15, 'region': ' eu ', 'status': 'paid', 'amount': 7.25},\n"
                "            {'order_id': '3', 'ts': 12, 'region': 'us', 'status': 'paid', 'amount': 3.333},\n"
                "        ]\n"
                "        self.assertEqual(run_etl(rows), {'eu': 7.25, 'us': 3.33})\n"
            ),
        },
        verify_cmd=f"{PY} -m unittest discover -s tests -v",
    ),
]
