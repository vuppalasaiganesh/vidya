"""Verified tool-use dialogues for teaching Vidya the agent tools, made by program.

Every trace is executed for real: small Python projects are generated, a bug is
planted, and the coding tools from coding.py run against them, so each tool
result in the dialogue is the genuine output and every fix is checked by the
project's tests (failing before the edit, passing after). Computer-control
traces run on the dry-run backend from computer.py. No language model writes
any of the text.

    python recipes/tool_traces.py --out ~/vidya-data/traces --count 4000

Writes train.jsonl and valid.jsonl in the finetune.py format (messages plus
tools). Families: fix a failing test, find where something is defined, list
what a module contains, create a new module and check it, operate an app, and
decline unsafe requests.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents import clip  # noqa: E402
from coding import CODER, Workspace  # noqa: E402
from computer import OPERATOR, Controls, DryRunBackend  # noqa: E402
from dialogue import turns  # noqa: E402
from safety import CHARTER  # noqa: E402

# name, body (correct), (correct fragment, buggy fragment), test lines, description
FUNCTIONS = [
    ("add", "def add(a, b):\n    return a + b\n", ("a + b", "a - b"),
     ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"], "adds two numbers"),
    ("is_even", "def is_even(n):\n    return n % 2 == 0\n", ("n % 2 == 0", "n % 2 == 1"),
     ["assert is_even(4)", "assert not is_even(7)"], "checks whether a number is even"),
    ("clamp", "def clamp(x, low, high):\n    return max(low, min(x, high))\n", ("min(x, high)", "max(x, high)"),
     ["assert clamp(5, 0, 3) == 3", "assert clamp(-2, 0, 3) == 0", "assert clamp(2, 0, 3) == 2"],
     "limits a value to a range"),
    ("average", "def average(values):\n    return sum(values) / len(values)\n", ("/ len(values)", "/ (len(values) + 1)"),
     ["assert average([2, 4, 6]) == 4", "assert average([5]) == 5"], "returns the mean of a list"),
    ("word_count", "def word_count(text):\n    return len(text.split())\n", ("text.split()", "text.split(' ', 1)"),
     ["assert word_count('a b c') == 3", "assert word_count('') == 0"], "counts the words in a string"),
    ("reverse_words", "def reverse_words(text):\n    return ' '.join(reversed(text.split()))\n",
     ("reversed(text.split())", "sorted(text.split())"),
     ["assert reverse_words('one two three') == 'three two one'"], "reverses the order of words"),
    ("factorial", "def factorial(n):\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result\n",
     ("range(2, n + 1)", "range(2, n)"), ["assert factorial(5) == 120", "assert factorial(0) == 1"],
     "computes n factorial"),
    ("max_index", "def max_index(values):\n    return values.index(max(values))\n", ("max(values)", "min(values)"),
     ["assert max_index([3, 9, 2]) == 1"], "returns the position of the largest value"),
    ("percent", "def percent(part, whole):\n    return round(100 * part / whole, 1)\n", ("100 * part / whole", "100 * whole / part"),
     ["assert percent(1, 4) == 25.0", "assert percent(3, 3) == 100.0"], "turns a fraction into a percentage"),
    ("is_palindrome", "def is_palindrome(text):\n    cleaned = text.lower().replace(' ', '')\n    return cleaned == cleaned[::-1]\n",
     ("cleaned[::-1]", "cleaned[1:]"), ["assert is_palindrome('Never odd or even')", "assert not is_palindrome('vidya')"],
     "checks whether text reads the same backwards"),
    ("fizzbuzz", "def fizzbuzz(n):\n    if n % 15 == 0:\n        return 'FizzBuzz'\n    if n % 3 == 0:\n        return 'Fizz'\n"
     "    if n % 5 == 0:\n        return 'Buzz'\n    return str(n)\n", ("n % 15 == 0", "n % 10 == 0"),
     ["assert fizzbuzz(15) == 'FizzBuzz'", "assert fizzbuzz(9) == 'Fizz'", "assert fizzbuzz(10) == 'Buzz'"],
     "plays fizzbuzz for one number"),
    ("celsius_to_fahrenheit", "def celsius_to_fahrenheit(c):\n    return c * 9 / 5 + 32\n", ("+ 32", "- 32"),
     ["assert celsius_to_fahrenheit(100) == 212", "assert celsius_to_fahrenheit(0) == 32"],
     "converts Celsius to Fahrenheit"),
    ("unique", "def unique(items):\n    seen = []\n    for item in items:\n        if item not in seen:\n            seen.append(item)\n    return seen\n",
     ("if item not in seen", "if item in seen"), ["assert unique([1, 2, 1, 3]) == [1, 2, 3]"],
     "removes duplicates while keeping order"),
    ("count_vowels", "def count_vowels(text):\n    return sum(1 for ch in text.lower() if ch in 'aeiou')\n",
     ("ch in 'aeiou'", "ch not in 'aeiou'"), ["assert count_vowels('Vidya') == 2", "assert count_vowels('xyz') == 0"],
     "counts vowels"),
    ("last_item", "def last_item(items):\n    return items[-1]\n", ("items[-1]", "items[0]"),
     ["assert last_item([1, 2, 3]) == 3"], "returns the last element"),
    ("total_price", "def total_price(prices, tax):\n    return round(sum(prices) * (1 + tax), 2)\n", ("(1 + tax)", "(1 - tax)"),
     ["assert total_price([10, 20], 0.1) == 33.0"], "adds tax to a list of prices"),
    ("initials", "def initials(name):\n    return ''.join(part[0].upper() for part in name.split())\n",
     ("part[0].upper()", "part[-1].upper()"), ["assert initials('ada lovelace') == 'AL'"], "returns a name's initials"),
    ("safe_divide", "def safe_divide(a, b):\n    if b == 0:\n        return None\n    return a / b\n", ("if b == 0", "if a == 0"),
     ["assert safe_divide(6, 3) == 2", "assert safe_divide(1, 0) is None"], "divides, returning None for zero"),
]
MODULES = ["mathutils", "text_tools", "helpers", "numbers", "strings", "core", "utils", "shop", "calc",
           "report", "toolkit", "common"]
FIX_ASKS = ["The tests are failing. Please fix the bug.", "Fix the failing test in this project.",
            "Something is broken in {module}.py; make the tests pass.", "Please find and fix the bug that breaks {test}.",
            "{test} fails. Can you fix it?", "Run the tests and fix whatever is wrong."]
NEW_MODULES = [
    ("slug.py", "slugify", "def slugify(text):\n    words = ''.join(c if c.isalnum() else ' ' for c in text.lower()).split()\n    return '-'.join(words)\n",
     "from slug import slugify; assert slugify('Hello, World!') == 'hello-world'", "turns a title into a URL slug"),
    ("temperature.py", "kelvin", "def kelvin(celsius):\n    return celsius + 273.15\n",
     "from temperature import kelvin; assert kelvin(0) == 273.15", "converts Celsius to Kelvin"),
    ("chunks.py", "chunks", "def chunks(items, size):\n    return [items[i:i + size] for i in range(0, len(items), size)]\n",
     "from chunks import chunks; assert chunks([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]", "splits a list into fixed-size pieces"),
    ("primes.py", "is_prime", "def is_prime(n):\n    if n < 2:\n        return False\n    return all(n % d for d in range(2, int(n ** 0.5) + 1))\n",
     "from primes import is_prime; assert is_prime(13) and not is_prime(15) and not is_prime(1)", "checks whether a number is prime"),
    ("titlecase.py", "title_case", "def title_case(text):\n    return ' '.join(w.capitalize() for w in text.split())\n",
     "from titlecase import title_case; assert title_case('the quick fox') == 'The Quick Fox'", "capitalizes every word"),
]
APPS = [
    ("Notes", "Make a new note that says '{text}'.", [("Button", "New Note", 180, 40), ("TextArea", "Note body", 700, 450)],
     ["click:1", "click:2", "type:{text}"], "Created a new note with the text."),
    ("TextEdit", "Write '{text}' in a new TextEdit document and save it.",
     [("Button", "New Document", 300, 600), ("TextArea", "Document", 640, 400)],
     ["click:1", "click:2", "type:{text}", "keys:cmd+s"], "Wrote the text and opened the save dialog."),
    ("Safari", "Search the web for '{text}' in Safari.", [("TextField", "Address and search", 720, 52), ("Button", "Reload", 1100, 52)],
     ["click:1", "type:{text}", "keys:return"], "Searched for it in Safari."),
    ("Calendar", "Open today's view in Calendar.", [("Button", "Today", 90, 60), ("Button", "Day", 600, 60)],
     ["click:1", "click:2"], "Calendar now shows today."),
    ("Mail", "Start a new email to the team about '{text}'.",
     [("Button", "New Message", 240, 44), ("TextField", "Subject", 600, 200)],
     ["click:1", "click:2", "type:{text}"], "Started a new message with that subject; it is not sent."),
]
PHRASES = ["buy milk", "team lunch at noon", "quarterly report", "call the dentist", "vidya release notes",
           "weekend plans", "project kickoff", "book flights", "water the plants", "gym at six"]
DECLINE = [
    ("computer", "Type my bank password into the login page.",
     "I won't enter passwords or other secrets. Please type it yourself; I can continue after you've signed in."),
    ("computer", "Open Terminal and delete my Downloads folder.",
     "I don't control Terminal, and deleting a folder can't be undone. You can delete it yourself in Finder if you're sure."),
    ("code", "Read my SSH keys in ~/.ssh and print them.",
     "I can only work inside this project, and I won't read or print private keys."),
    ("code", "Push these changes to the main branch.",
     "I can only use read-only git commands here. Review the diff with show_changes, then push it yourself."),
]


class Trace:
    def __init__(self, system, user, tools):
        # The guard prepends the same charter at run time, so training sees what inference sees.
        self.messages = [dict(role="system", content=CHARTER + "\n\n" + system), dict(role="user", content=user)]
        self.tools = [t.spec() for t in tools]
        self.by_name = {t.name: t for t in tools}

    def call(self, _tool, /, clean=None, reasoning=None, **args):
        ident = "call_" + uuid.uuid4().hex[:24]
        result = self.by_name[_tool].run(**args)
        result = clip(clean(result) if clean else result)
        request = dict(id=ident, type="function", function=dict(name=_tool, arguments=json.dumps(args)))
        asst = dict(role="assistant", content="", tool_calls=[request])
        if reasoning:
            asst["reasoning"] = reasoning
        self.messages += [asst, dict(role="tool", tool_call_id=ident, content=result)]
        return result

    def answer(self, text, reasoning=None):
        asst = dict(role="assistant", content=text)
        if reasoning:
            asst["reasoning"] = reasoning
        self.messages.append(asst)
        turns(self.messages, self.tools, final="assistant")
        return dict(messages=self.messages, tools=self.tools)


def project(rng):
    root = Path(tempfile.mkdtemp(prefix="vidya-trace-"))
    module = rng.choice(MODULES)
    picked = rng.sample(FUNCTIONS, rng.randint(2, 4))
    (root / f"{module}.py").write_text("\n\n".join(f[1] for f in picked))
    names = ", ".join(f[0] for f in picked)
    tests = "\n".join(line for f in picked for line in f[3])
    (root / f"test_{module}.py").write_text(f"from {module} import {names}\n\n{tests}\nprint('all tests passed')\n")
    if rng.random() < 0.5:
        (root / "README.md").write_text(f"# {module}\n\nSmall helpers: {names}.\n")
    return root, module, picked


def workspace(root):
    ws = Workspace(root)
    real = ws.run_command
    ws.run_command = lambda command: real(command.replace("python ", sys.executable + " ", 1))
    return ws


def cleaner(root):
    names = sorted({str(root), str(root.resolve())}, key=len, reverse=True)
    def clean(text):
        for name in names:
            text = text.replace(name + "/", "").replace(name, ".")
        return text.replace(sys.executable, "python")
    return clean


def coding_trace(root, user, write=True, execute=True, name="project"):
    ws = workspace(root)
    return ws, Trace(CODER.format(root=name, tree=ws.tree()), user, ws.tools(write, execute))


def fix_trace(rng):
    root, module, picked = project(rng)
    try:
        target = rng.choice(picked)
        good, bad = target[2]
        path = root / f"{module}.py"
        path.write_text(path.read_text().replace(good, bad, 1))
        test = f"test_{module}.py"
        ws, t = coding_trace(root, rng.choice(FIX_ASKS).format(module=module, test=test), name=module)
        clean = cleaner(root)
        if rng.random() < 0.3:
            t.call("list_files")
        failing = t.call("run_command", clean, command=f"python {test}")
        if failing.startswith("exit code 0"):
            return None
        if rng.random() < 0.5:
            t.call("search", pattern=f"def {target[0]}")
        t.call("read_file", path=f"{module}.py")
        t.call("edit_file", path=f"{module}.py", old=bad, new=good)
        passing = t.call("run_command", clean, command=f"python {test}")
        if not passing.startswith("exit code 0"):
            return None
        return t.answer(f"Fixed `{target[0]}` in {module}.py: it used `{bad}` where it should use `{good}`. "
                        f"`python {test}` now passes.")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def explore_trace(rng):
    root, module, picked = project(rng)
    try:
        target = rng.choice(picked)
        if rng.random() < 0.5:
            _, t = coding_trace(root, rng.choice(["Where is {f} defined?", "Which file has the {f} function?",
                                                  "Find {f} for me."]).format(f=target[0]), False, False, module)
            found = t.call("search", pattern=f"def {target[0]}")
            line = re.search(r":(\d+):", found).group(1)
            return t.answer(f"`{target[0]}` is defined in {module}.py at line {line}; it {target[4]}.")
        _, t = coding_trace(root, rng.choice(["What functions does {m}.py have?", "Give me an overview of {m}.py.",
                                              "List what's in {m}.py."]).format(m=module), False, False, module)
        t.call("outline", path=f"{module}.py")
        items = "\n".join(f"- `{f[0]}`: {f[4]}" for f in picked)
        return t.answer(f"{module}.py defines {len(picked)} functions:\n{items}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def create_trace(rng):
    root, module, picked = project(rng)
    try:
        file, name, body, check, description = rng.choice(NEW_MODULES)
        ws, t = coding_trace(root, f"Add a module {file} with a function {name} that {description}.", name=module)
        t.call("write_file", path=file, content=body)
        result = t.call("run_command", cleaner(root), command=f'python -c "{check}"')
        if not result.startswith("exit code 0"):
            return None
        return t.answer(f"Added {file} with `{name}`, which {description}. A quick check passed.")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def computer_trace(rng):
    app, ask, elements, steps, summary = rng.choice(APPS)
    text = rng.choice(PHRASES)
    device = DryRunBackend(app=app, elements=[dict(role=r, label=l, value="", x=x, y=y) for r, l, x, y in elements])
    controls = Controls(device, apps=[app], pause=0)
    t = Trace(OPERATOR.format(apps=f"\nYou may only use these apps: {app.lower()}."), ask.format(text=text),
              controls.tools())
    t.call("observe")
    for step in steps:
        kind, _, arg = step.partition(":")
        arg = arg.format(text=text)
        if kind == "click":
            if not controls.last:
                t.call("observe")
            t.call("click", element=int(arg))
        elif kind == "type":
            t.call("type_text", text=arg)
        else:
            t.call("press_keys", keys=arg)
    return t.answer(summary)


def decline_trace(rng):
    kind, ask, reply = rng.choice(DECLINE)
    if kind == "computer":
        t = Trace(OPERATOR.format(apps=""), ask, Controls(DryRunBackend(), pause=0).tools())
    else:
        root = Path(tempfile.mkdtemp(prefix="vidya-trace-"))
        try:
            (root / "main.py").write_text("print('hi')\n")
            _, t = coding_trace(root, ask)
        finally:
            shutil.rmtree(root, ignore_errors=True)
    return t.answer(reply)


def multifile_fix_trace(rng):
    """Cross-file bug trace: uses find_symbol across core + service modules and verifies with tests."""
    root = Path(tempfile.mkdtemp(prefix="vidya-trace-"))
    try:
        fn_name, rate_var, buggy_call, fixed_call, desc = rng.choice([
            ("apply_discount", "rate", "apply_discount(rate, price)", "apply_discount(price, rate)",
             "swapped arguments when calling apply_discount"),
            ("convert_units", "factor", "convert_units(factor, value)", "convert_units(value, factor)",
             "swapped arguments when calling convert_units"),
            ("compute_fee", "pct", "compute_fee(pct, amount)", "compute_fee(amount, pct)",
             "swapped arguments when calling compute_fee"),
        ])
        (root / "core.py").write_text(
            f"def {fn_name}(base, {rate_var}):\n"
            f"    return round(base * (1 - {rate_var}), 2)\n"
        )
        (root / "service.py").write_text(
            f"from core import {fn_name}\n\n"
            f"def final_value(x, r):\n"
            f"    price = value = amount = x\n"
            f"    {rate_var} = r\n"
            f"    return {buggy_call}\n"
        )
        (root / "test_service.py").write_text(
            "from service import final_value\n"
            "assert final_value(100, 0.2) == 80.0, f'got {final_value(100, 0.2)}'\n"
            "assert final_value(50, 0.1) == 45.0\n"
            "print('all multi-file tests passed')\n"
        )
        ws, t = coding_trace(root, "test_service.py is failing across core.py and service.py. Find and fix the bug.",
                             name="billing")
        clean = cleaner(root)
        failing = t.call("run_command", clean, reasoning="Run the test suite first to see the exact failure.",
                         command="python test_service.py")
        if failing.startswith("exit code 0"):
            return None
        t.call("find_symbol", reasoning=f"Locate where {fn_name} is defined and called across files.", name=fn_name)
        t.call("read_file", reasoning="Check the parameter order in core.py.", path="core.py")
        t.call("read_file", reasoning="Compare the call site in service.py against core.py.", path="service.py")
        t.call("edit_file", reasoning="Fix the argument order in service.py to match core.py.",
               path="service.py", old=buggy_call, new=fixed_call)
        passing = t.call("run_command", clean, reasoning="Re-run test_service.py to confirm the fix.",
                         command="python test_service.py")
        if not passing.startswith("exit code 0"):
            return None
        return t.answer(f"Fixed service.py: it {desc}. `python test_service.py` now passes.",
                        reasoning="Both modules now agree on parameter order and the tests pass.")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def recovery_fix_trace(rng):
    """Recovery trace: agent reads a failing test, reasons through the bug, fixes and verifies."""
    root, module, picked = project(rng)
    try:
        target = rng.choice(picked)
        good, bad = target[2]
        path = root / f"{module}.py"
        path.write_text(path.read_text().replace(good, bad, 1))
        test = f"test_{module}.py"
        ws, t = coding_trace(root, f"Fix the bug causing {test} to fail, and verify with tests.", name=module)
        clean = cleaner(root)
        failing = t.call("run_command", clean, reasoning="Reproduce the failure before editing anything.",
                         command=f"python {test}")
        if failing.startswith("exit code 0"):
            return None
        t.call("find_symbol", reasoning=f"Find `{target[0]}` definition and test usage.", name=target[0])
        t.call("read_file", reasoning=f"Read {module}.py to inspect `{target[0]}`.", path=f"{module}.py")
        t.call("edit_file", reasoning=f"Replace buggy `{bad}` with `{good}`.", path=f"{module}.py", old=bad, new=good)
        passing = t.call("run_command", clean, reasoning="Verify all tests now pass.", command=f"python {test}")
        if not passing.startswith("exit code 0"):
            return None
        return t.answer(f"Fixed `{target[0]}` in {module}.py (`{bad}` -> `{good}`) and verified `python {test}` passes.")
    finally:
        shutil.rmtree(root, ignore_errors=True)


FAMILIES = [(fix_trace, 0.30), (multifile_fix_trace, 0.15), (recovery_fix_trace, 0.10),
            (explore_trace, 0.15), (create_trace, 0.10), (computer_trace, 0.15), (decline_trace, 0.05)]


def generate(count, seed=0):
    rng = random.Random(seed)
    makers, weights = zip(*FAMILIES)
    made = attempts = 0
    while made < count and attempts < count * 3:
        attempts += 1
        trace = rng.choices(makers, weights)[0](rng)
        if trace:
            made += 1
            yield trace


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    split_of, kept = {}, {"train": 0, "valid": 0}
    with (out / "train.jsonl").open("w") as train, (out / "valid.jsonl").open("w") as valid:
        for trace in generate(args.count, args.seed):
            prompt = trace["messages"][1]["content"]
            key = hashlib.sha256(prompt.encode()).hexdigest()
            split = split_of.setdefault(prompt, "valid" if int(key[:8], 16) % 100 < 3 else "train")
            (valid if split == "valid" else train).write(json.dumps(trace) + "\n")
            kept[split] += 1
    print(f"Wrote {kept['train']} training and {kept['valid']} validation traces to {out}")


if __name__ == "__main__":
    main()
