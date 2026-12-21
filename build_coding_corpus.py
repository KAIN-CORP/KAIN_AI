"""
Build Claude-Style Coding & Engineering Curriculum for KAIN 100M
================================================================
Adds practical multi-line Python, debugging, SQL, OOP, API, and CLI
instruction pairs, and merges with data/kain_unified_corpus.json
into data/kain_master_corpus.json.
"""

import json
from pathlib import Path
from typing import Dict, List

ROOT = Path(r"d:\KAIN CORP\KAIN_AI")
UNIFIED_FILE = ROOT / "data" / "kain_unified_corpus.json"
CODING_FILE = ROOT / "data" / "kain_coding_corpus.json"
MASTER_FILE = ROOT / "data" / "kain_master_corpus.json"

CODING_PAIRS: List[Dict[str, str]] = [
    # ── 1. Core Python Algorithms & Functions ──
    {
        "prompt": "Write a Python function to check if a number is prime.",
        "response": "Here is an efficient Python prime checker:\n\n```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n```"
    },
    {
        "prompt": "Write a Python function for binary search.",
        "response": "Here is an iterative binary search in O(log n) time:\n\n```python\ndef binary_search(arr: list, target) -> int:\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```"
    },
    {
        "prompt": "Write a Python function to generate Fibonacci numbers up to n.",
        "response": "Here is an iterative Fibonacci generator:\n\n```python\ndef fibonacci(n: int) -> list:\n    seq = []\n    a, b = 0, 1\n    for _ in range(n):\n        seq.append(a)\n        a, b = b, a + b\n    return seq\n```"
    },
    {
        "prompt": "Write a Python function to check if a string is a palindrome.",
        "response": "You can normalize the string and compare it to its reverse:\n\n```python\ndef is_palindrome(text: str) -> bool:\n    cleaned = ''.join(c.lower() for c in text if c.isalnum())\n    return cleaned == cleaned[::-1]\n```"
    },
    {
        "prompt": "Write a Python function to check if two strings are anagrams.",
        "response": "Using `collections.Counter` checks character frequencies in O(n) time:\n\n```python\nfrom collections import Counter\n\ndef are_anagrams(s1: str, s2: str) -> bool:\n    return Counter(s1.lower()) == Counter(s2.lower())\n```"
    },
    {
        "prompt": "Write a Python function to compute factorial recursively and iteratively.",
        "response": "Here is a clean iterative factorial function:\n\n```python\ndef factorial(n: int) -> int:\n    if n < 0:\n        raise ValueError('Negative numbers are not allowed')\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result\n```"
    },
    {
        "prompt": "Write a Python function to count word frequencies in a sentence.",
        "response": "Use a dictionary or `Counter` to count words cleanly:\n\n```python\nfrom collections import Counter\n\ndef word_count(text: str) -> dict:\n    words = text.lower().split()\n    return dict(Counter(words))\n```"
    },
    {
        "prompt": "Write a Python function to remove duplicates from a list while preserving order.",
        "response": "Using `dict.fromkeys()` preserves insertion order in Python 3.7+:\n\n```python\ndef deduplicate(items: list) -> list:\n    return list(dict.fromkeys(items))\n```"
    },
    {
        "prompt": "Write a Python function to flatten a nested list of lists.",
        "response": "You can flatten a 2D list with a list comprehension:\n\n```python\ndef flatten(nested: list) -> list:\n    return [item for sublist in nested for item in sublist]\n```"
    },
    {
        "prompt": "Write a Python function to merge two dictionaries.",
        "response": "In Python 3.9+, use the `|` operator:\n\n```python\ndef merge_dicts(d1: dict, d2: dict) -> dict:\n    return d1 | d2\n```\nFor older versions, use `{**d1, **d2}`."
    },
    {
        "prompt": "Write a Python function to sort a list of dictionaries by a key.",
        "response": "Pass a `lambda` key to `sorted()`:\n\n```python\ndef sort_by_key(records: list, key: str, reverse: bool = False) -> list:\n    return sorted(records, key=lambda item: item[key], reverse=reverse)\n```"
    },
    {
        "prompt": "Write a Python function to find the maximum and minimum in a list without built-ins.",
        "response": "Track the smallest and largest values in a single pass:\n\n```python\ndef find_min_max(nums: list) -> tuple:\n    low = high = nums[0]\n    for x in nums[1:]:\n        if x < low:\n            low = x\n        if x > high:\n            high = x\n    return low, high\n```"
    },
    {
        "prompt": "Write a Python function to implement quicksort.",
        "response": "Here is a clean recursive quicksort implementation:\n\n```python\ndef quicksort(arr: list) -> list:\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    mid = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + mid + quicksort(right)\n```"
    },
    {
        "prompt": "Write a Python function to compute the greatest common divisor (GCD).",
        "response": "Use Euclid's algorithm (or `math.gcd`):\n\n```python\ndef gcd(a: int, b: int) -> int:\n    while b:\n        a, b = b, a % b\n    return abs(a)\n```"
    },
    {
        "prompt": "Write a Python function to transpose a 2D matrix.",
        "response": "Use `zip(*matrix)` to transpose rows and columns:\n\n```python\ndef transpose(matrix: list) -> list:\n    return [list(row) for row in zip(*matrix)]\n```"
    },

    # ── 2. Data Structures & OOP ──
    {
        "prompt": "Write a Stack class in Python.",
        "response": "Here is a LIFO Stack class backed by a Python list:\n\n```python\nclass Stack:\n    def __init__(self):\n        self._items = []\n\n    def push(self, item):\n        self._items.append(item)\n\n    def pop(self):\n        if not self._items:\n            raise IndexError('pop from empty stack')\n        return self._items.pop()\n\n    def peek(self):\n        return self._items[-1] if self._items else None\n```"
    },
    {
        "prompt": "Write a Queue class in Python.",
        "response": "Use `collections.deque` for O(1) enqueue and dequeue:\n\n```python\nfrom collections import deque\n\nclass Queue:\n    def __init__(self):\n        self._q = deque()\n\n    def enqueue(self, item):\n        self._q.append(item)\n\n    def dequeue(self):\n        return self._q.popleft()\n```"
    },
    {
        "prompt": "Write a Python class for a BankAccount with deposit and withdraw.",
        "response": "Here is an encapsulated `BankAccount` class:\n\n```python\nclass BankAccount:\n    def __init__(self, owner: str, balance: float = 0.0):\n        self.owner = owner\n        self.balance = balance\n\n    def deposit(self, amount: float):\n        if amount > 0:\n            self.balance += amount\n\n    def withdraw(self, amount: float):\n        if amount > self.balance:\n            raise ValueError('Insufficient funds')\n        self.balance -= amount\n```"
    },
    {
        "prompt": "Write a Python decorator to measure function execution time.",
        "response": "Use `functools.wraps` and `time.perf_counter()`:\n\n```python\nimport time\nfrom functools import wraps\n\ndef timer(func):\n    @wraps(func)\n    def wrapper(*args, **kwargs):\n        t0 = time.perf_counter()\n        res = func(*args, **kwargs)\n        print(f'{func.__name__} took {time.perf_counter() - t0:.4f}s')\n        return res\n    return wrapper\n```"
    },

    # ── 3. Files, JSON, APIs, SQL & Error Handling ──
    {
        "prompt": "How do you read and write a JSON file in Python?",
        "response": "Use the `json` module with a `with open(...)` context manager:\n\n```python\nimport json\n\nwith open('data.json', 'w', encoding='utf-8') as f:\n    json.dump({'name': 'KAIN', 'active': True}, f, indent=2)\n\nwith open('data.json', 'r', encoding='utf-8') as f:\n    data = json.load(f)\n```"
    },
    {
        "prompt": "How do you read a CSV file in Python?",
        "response": "Use `csv.DictReader` to access rows by column name:\n\n```python\nimport csv\n\nwith open('users.csv', 'r', encoding='utf-8') as f:\n    reader = csv.DictReader(f)\n    rows = list(reader)\n```"
    },
    {
        "prompt": "How do you make a GET request and parse JSON in Python?",
        "response": "Using `urllib.request` from the standard library:\n\n```python\nimport json, urllib.request\n\nwith urllib.request.urlopen('https://api.example.com/data', timeout=10) as resp:\n    payload = json.loads(resp.read().decode('utf-8'))\n```"
    },
    {
        "prompt": "How do you query a SQLite database in Python?",
        "response": "Use `sqlite3` with parameterized queries to prevent SQL injection:\n\n```python\nimport sqlite3\n\nwith sqlite3.connect('app.db') as conn:\n    cur = conn.cursor()\n    cur.execute('SELECT id, name FROM users WHERE active = ?', (1,))\n    rows = cur.fetchall()\n```"
    },
    {
        "prompt": "How do you list all .py files in a directory recursively in Python?",
        "response": "Use `pathlib.Path.rglob()`:\n\n```python\nfrom pathlib import Path\n\npy_files = list(Path('.').rglob('*.py'))\n```"
    },
    {
        "prompt": "How do you handle exceptions safely in Python?",
        "response": "Catch specific exceptions in a `try/except` block and optionally use `finally`:\n\n```python\ntry:\n    value = int(user_input)\nexcept ValueError as e:\n    print(f'Invalid integer: {e}')\n```"
    },
    {
        "prompt": "Write a simple HTTP server in Python using aiohttp.",
        "response": "Here is a minimal async `aiohttp` server:\n\n```python\nfrom aiohttp import web\n\nasync def handle(request):\n    return web.json_response({'status': 'ok'})\n\napp = web.Application()\napp.router.add_get('/', handle)\nweb.run_app(app, port=8080)\n```"
    },

    # ── 4. Debugging & Code Review ──
    {
        "prompt": "Why is using a mutable default argument like def f(x=[]): a bug in Python?",
        "response": "Default arguments are evaluated once when the function is defined, not on each call. Use `None` instead:\n\n```python\ndef add_item(item, items=None):\n    if items is None:\n        items = []\n    items.append(item)\n    return items\n```"
    },
    {
        "prompt": "Fix this bug: for x in nums: if x % 2 == 0: nums.remove(x)",
        "response": "Modifying a list while iterating over it skips elements. Use a list comprehension instead:\n\n```python\nnums = [x for x in nums if x % 2 != 0]\n```"
    },
    {
        "prompt": "How do you fix a KeyError in Python?",
        "response": "A `KeyError` happens when accessing a missing dictionary key. Fix it by using `.get(key, default)` or checking `if key in d:` before accessing `d[key]`."
    },
    {
        "prompt": "How do you fix a ZeroDivisionError in Python?",
        "response": "Guard against a zero divisor before dividing:\n\n```python\ndef safe_divide(a: float, b: float) -> float:\n    if b == 0:\n        return 0.0\n    return a / b\n```"
    },
    {
        "prompt": "What is the difference between == and is in Python?",
        "response": "`==` checks whether two objects have equal values, while `is` checks whether two variables point to the exact same object in memory. Use `is None` for None checks."
    },
    {
        "prompt": "What is the difference between *args and **kwargs in Python?",
        "response": "`*args` collects extra positional arguments into a tuple, while `**kwargs` collects extra keyword arguments into a dictionary."
    },

    # ── 5. SQL & CLI Tasks ──
    {
        "prompt": "Write a SQL query to create a users table and insert a row.",
        "response": "```sql\nCREATE TABLE users (\n    id INTEGER PRIMARY KEY,\n    name TEXT NOT NULL,\n    email TEXT UNIQUE\n);\nINSERT INTO users (name, email) VALUES ('Alice', 'alice@example.com');\n```"
    },
    {
        "prompt": "Write a SQL query to count orders per user using GROUP BY.",
        "response": "```sql\nSELECT user_id, COUNT(*) AS order_count\nFROM orders\nGROUP BY user_id\nORDER BY order_count DESC;\n```"
    },
    {
        "prompt": "Write a SQL query to join users and orders tables.",
        "response": "```sql\nSELECT u.name, o.id AS order_id, o.total\nFROM users u\nINNER JOIN orders o ON u.id = o.user_id;\n```"
    },
    {
        "prompt": "How do you create and activate a Python virtual environment on Windows PowerShell?",
        "response": "Run these commands in PowerShell:\n\n```powershell\npython -m venv venv\n.\\venv\\Scripts\\Activate.ps1\npip install -r requirements.txt\n```"
    },
    {
        "prompt": "How do you create a new Git branch, commit changes, and push?",
        "response": "```bash\ngit checkout -b feature/my-change\ngit add .\ngit commit -m \"Implement feature\"\ngit push -u origin feature/my-change\n```"
    },
]


def main():
    CODING_FILE.write_text(json.dumps(CODING_PAIRS, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(CODING_PAIRS)} coding/engineering pairs -> {CODING_FILE}")

    merged: List[Dict[str, str]] = []
    seen = set()

    # Load unified 1,072 pairs + coding pairs
    for path in (UNIFIED_FILE, CODING_FILE):
        if path.exists():
            items = json.loads(path.read_text(encoding="utf-8"))
            for item in items:
                p = item.get("prompt", "").strip()
                r = item.get("response", "").strip()
                if p and r and p not in seen:
                    seen.add(p)
                    merged.append({"prompt": p, "response": r})

    MASTER_FILE.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Master corpus built: {len(merged)} unique pairs -> {MASTER_FILE}")


if __name__ == "__main__":
    main()
