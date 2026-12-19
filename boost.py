"""Inference-time helpers that make a small model more accurate.

An 8B model gets much closer to large models when the system around it does
part of the work in code instead of relying on one greedy reply:

| Helper | What it does | Helps with |
|---|---|---|
| `split_thinking`, `ThinkFilter` | Separate `<think>...</think>` reasoning from the answer | hard reasoning, maths, tool parsing |
| `compute` | Run a short, restricted Python program in an isolated interpreter | maths, numbers in research |
| `solve_math` | Several reasoning attempts plus programs, then a majority vote | school and hard maths |
| `self_consistent` | Sample several answers and keep the one most attempts agree on | any question with a short answer |
| `solve_code` | Write a function, write or take tests, run them, repair, keep the best | small coding tasks |
| `make_plan` | A short numbered plan before a long tool-using task | agents |
| `needs_facts` | Spot questions about specific facts that should be looked up | general knowledge |

Nothing here changes weights. Model-written programs run in a separate Python
process started with `-I`, an empty environment, a throwaway folder, CPU, memory
and file-size limits, and (for `compute`) an allowlist checked before running.

    python boost.py math BUNDLE "A train leaves at 3:40 pm and takes 2 h 35 min. When does it arrive?"
    python boost.py code BUNDLE "Write is_palindrome(s) that ignores case and punctuation"
    python boost.py compute "sum(i*i for i in range(1, 101))"
"""
import argparse
import ast
from collections import Counter
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"


# Thinking ----------------------------------------------------------------------
def split_thinking(text):
    """(thought, answer) from model text that may contain a <think> block.

    Handles a complete block, a block whose opening tag was part of the prompt
    (text starts inside the block), and an unterminated block (no answer yet).
    """
    text = text or ""
    if THINK_CLOSE in text:
        head, _, tail = text.partition(THINK_CLOSE)
        thought = head.split(THINK_OPEN, 1)[-1]
        return thought.strip(), tail.strip()
    if THINK_OPEN in text:
        before, _, thought = text.partition(THINK_OPEN)
        return thought.strip(), before.strip()
    return "", text.strip()


class ThinkFilter:
    """Streaming version of split_thinking: feed(piece) -> (thought_delta, answer_delta).

    Text is held back only while it could still be the start of a tag.
    `inside=True` starts in thinking mode, for prompts that already opened the block.
    """
    def __init__(self, inside=False):
        self.inside, self.buffer, self.started = inside, "", inside

    def feed(self, piece):
        self.buffer += piece or ""
        thought, answer = [], []
        while self.buffer:
            tag = THINK_CLOSE if self.inside else THINK_OPEN
            at = self.buffer.find(tag)
            if at >= 0:
                (thought if self.inside else answer).append(self.buffer[:at])
                self.buffer = self.buffer[at + len(tag):]
                self.inside = not self.inside
                self.started = True
                continue
            keep = 0
            for size in range(min(len(tag) - 1, len(self.buffer)), 0, -1):
                if self.buffer.endswith(tag[:size]):
                    keep = size
                    break
            out, self.buffer = self.buffer[:len(self.buffer) - keep], self.buffer[len(self.buffer) - keep:]
            (thought if self.inside else answer).append(out)
            break
        return "".join(thought), "".join(answer)

    def flush(self):
        rest, self.buffer = self.buffer, ""
        return (rest, "") if self.inside else ("", rest)


# Isolated execution -------------------------------------------------------------
def _limits(seconds, memory_mb, file_kb):
    def apply():
        try:
            import resource
        except ImportError:  # Windows: rely on the timeout
            return
        for name, value in (("RLIMIT_CPU", seconds + 1), ("RLIMIT_FSIZE", file_kb * 1024),
                            ("RLIMIT_AS", memory_mb * 1024 * 1024), ("RLIMIT_CORE", 0)):
            if hasattr(resource, name):
                try:
                    resource.setrlimit(getattr(resource, name), (value, value))
                except (ValueError, OSError):
                    pass  # macOS refuses some limits; the timeout still applies
    return apply


def run_isolated(program, timeout=10, stdin_text="", memory_mb=1024, file_kb=1024):
    """Run Python code in a separate isolated interpreter. Returns (exit code, output).

    `-I` ignores environment variables and user site-packages, the environment is
    empty, the working folder is deleted afterwards and resource limits cap CPU,
    memory and file sizes. Exit code 124 means it timed out.
    """
    with tempfile.TemporaryDirectory(prefix="vidya-run-") as tmp:
        path = Path(tmp) / "program.py"
        path.write_text(program, encoding="utf-8")
        env = {"PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
        try:
            done = subprocess.run([sys.executable, "-I", str(path)], cwd=tmp, env=env, input=stdin_text,
                                  capture_output=True, text=True, timeout=timeout,
                                  preexec_fn=_limits(timeout, memory_mb, file_kb) if os.name == "posix" else None)
        except subprocess.TimeoutExpired:
            return 124, f"Timed out after {timeout} s."
        output = (done.stdout + ("\n" + done.stderr if done.stderr else "")).strip()
        return done.returncode, output[-6000:]


MODULES = {"math", "cmath", "fractions", "decimal", "statistics", "itertools", "functools", "collections",
           "datetime", "string", "re", "heapq", "bisect", "operator", "random"}
BUILTINS = {"abs", "all", "any", "bin", "bool", "chr", "dict", "divmod", "enumerate", "filter", "float",
            "format", "frozenset", "hex", "int", "isinstance", "len", "list", "map", "max", "min", "next",
            "oct", "ord", "pow", "print", "range", "repr", "reversed", "round", "set", "slice", "sorted",
            "str", "sum", "tuple", "zip", "complex", "iter", "hash", "callable", "ValueError",
            "ZeroDivisionError", "ArithmeticError", "Exception", "StopIteration", "KeyError",
            "IndexError", "TypeError", "True", "False", "None"}
FORBIDDEN_NODES = (ast.ClassDef, ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await, ast.AsyncFor,
                   ast.AsyncWith, ast.With)

RUNNER = r'''
import builtins, sys
ALLOWED = set(%(modules)r)
SAFE = %(builtins)r
real_import = builtins.__import__
def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in ALLOWED:
        raise ImportError("module " + name + " is not available here")
    return real_import(name, globals, locals, fromlist, level)
table = {k: getattr(builtins, k) for k in SAFE if hasattr(builtins, k)}
table["__import__"] = guarded_import
source = sys.stdin.read()
import ast
tree = ast.parse(source)
last = None
if tree.body and isinstance(tree.body[-1], ast.Expr):
    last = ast.Expression(tree.body.pop().value)
scope = {"__builtins__": table, "__name__": "__vidya__"}
exec(compile(tree, "<compute>", "exec"), scope)
if last is not None:
    value = eval(compile(last, "<compute>", "eval"), scope)
    if value is not None:
        print(value)
'''


def check_program(code):
    """Reject code outside the compute allowlist. Returns the parsed tree."""
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Give a short Python program.")
    if len(code) > 6000:
        raise ValueError("Keep programs under 6000 characters.")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ValueError(f"Syntax error on line {exc.lineno}: {exc.msg}") from exc
    for node in ast.walk(tree):
        if isinstance(node, FORBIDDEN_NODES):
            raise ValueError(f"{type(node).__name__} is not allowed in compute.")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in MODULES:
                    raise ValueError(f"Only these modules are available: {', '.join(sorted(MODULES))}.")
        if isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] not in MODULES:
                raise ValueError(f"Only these modules are available: {', '.join(sorted(MODULES))}.")
        if isinstance(node, ast.Name) and (node.id.startswith("_") or node.id in {
                "open", "exec", "eval", "compile", "getattr", "setattr", "delattr", "globals", "locals",
                "vars", "input", "breakpoint", "help", "exit", "quit", "memoryview", "type", "object",
                "super", "dir", "__import__", "classmethod", "staticmethod", "property"}):
            raise ValueError(f"{node.id} is not available in compute.")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError("Attributes starting with _ are not allowed in compute.")
        if isinstance(node, ast.alias) and (node.asname or "").startswith("_"):
            raise ValueError("Names starting with _ are not allowed in compute.")
    return tree


def compute(code, timeout=5):
    """Run a short calculation program and return what it prints (or its last expression)."""
    check_program(code)
    runner = RUNNER % dict(modules=sorted(MODULES), builtins=sorted(BUILTINS))
    status, output = run_isolated(runner, timeout=timeout, stdin_text=code, memory_mb=512, file_kb=64)
    if status == 124:
        return output
    if status != 0:
        lines = [l for l in output.splitlines() if l.strip()]
        return "Error: " + (lines[-1] if lines else f"exit code {status}")
    return output[:4000] or "(no output; print the result)"


def compute_tool():
    from agents import Tool, schema
    return Tool("compute", "Run a short Python program for exact arithmetic, dates, counting or algebra. "
                "Print the result or end with an expression. Modules: " + ", ".join(sorted(MODULES)) + ".",
                schema(["code"], code=("string", "Python code")), compute, "read")


# Answers and voting -------------------------------------------------------------
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?")


def _boxed(text):
    at = text.rfind("\\boxed{")
    if at < 0:
        return None
    depth, start = 0, at + len("\\boxed{")
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            if depth == 0:
                return text[start:i]
            depth -= 1
    return None


def final_answer(text):
    """The final answer in a reasoning reply: \\boxed{}, 'Answer: x', '#### x', else the last number."""
    text = split_thinking(text)[1] or text or ""
    found = _boxed(text)
    if found is None:
        marks = re.findall(r"(?im)(?:final answer|answer)\s*(?:is|:|=)\s*\**\s*([^\n]+)", text)
        found = marks[-1] if marks else None
    if found is None and "####" in text:
        found = text.rsplit("####", 1)[1].strip().splitlines()[0] if text.rsplit("####", 1)[1].strip() else None
    if found is None:
        numbers = NUMBER.findall(text.replace("$", ""))
        found = numbers[-1] if numbers else None
    return normalize(found) if found is not None else None


def normalize(answer):
    """Canonical form so equal answers vote together: '1,000.0' == '1000', '$5' == '5', '0.5' == '1/2'."""
    text = str(answer).strip().strip("*").strip()
    text = re.sub(r"\\text\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", text)
    text = text.replace("$", "").replace("\\%", "%").replace("\\,", "").strip().rstrip(".").strip()
    plain = text.replace(",", "")
    match = re.fullmatch(r"(-?\d+(?:\.\d+)?)(?:/(\d+))?\s*(%|[a-zA-Z]{1,12}\.?)?", plain)
    if match:
        try:
            value = Fraction(match.group(1)) / (Fraction(match.group(2)) if match.group(2) else 1)
            unit = (match.group(3) or "").rstrip(".").lower()
            number = str(value.numerator) if value.denominator == 1 else repr(round(float(value), 9))
            return number + ("%" if unit == "%" else "")
        except (ValueError, ZeroDivisionError):
            pass
    lead = NUMBER.match(plain)
    if lead and len(plain) - lead.end() <= 16 and re.fullmatch(r"\s*[a-zA-Z ]*", plain[lead.end():]):
        return normalize(lead.group(0))  # "42 apples" -> "42"
    return re.sub(r"\s+", " ", text).lower()


def vote(answers, weights=None):
    """(winner, share of weight, counts) for a list of normalized answers; None answers are ignored."""
    weights = weights or [1.0] * len(answers)
    tally = Counter()
    first = {}
    for i, (answer, weight) in enumerate(zip(answers, weights)):
        if answer is None:
            continue
        tally[answer] += weight
        first.setdefault(answer, i)
    if not tally:
        return None, 0.0, {}
    winner = max(tally, key=lambda a: (tally[a], -first[a]))
    return winner, tally[winner] / sum(weights), dict(tally)


# Asking a brain -----------------------------------------------------------------
_LOCKS, _LOCKS_GUARD = {}, threading.Lock()


def ask(brain, system, user, temperature=None, event=None, history=()):
    """One plain reply (thinking removed) from a brain, optionally at another temperature."""
    event = event or threading.Event()
    messages = ([dict(role="system", content=system)] if system else []) + list(history) + \
        [dict(role="user", content=user)]
    old = getattr(brain, "temperature", None)
    with _LOCKS_GUARD:
        lock = _LOCKS.setdefault(id(brain), threading.RLock())
    with lock:  # the temperature swap must not leak into another thread's request
        if temperature is not None and old is not None:
            brain.temperature = temperature
        try:
            content, _, _ = brain.complete(messages, [], event)
        finally:
            if temperature is not None and old is not None:
                brain.temperature = old
    return split_thinking(content)[1] or content or ""


def self_consistent(brain, system, question, samples=5, extract=final_answer, temperature=0.7,
                    event=None, stop_early=3):
    """Sample up to `samples` replies and return the answer most of them agree on.

    Stops early when the first `stop_early` replies all agree.
    Returns dict(answer, agreement, replies, counts, text) where text is a reply with the winning answer.
    """
    event = event or threading.Event()
    replies, answers = [], []
    for i in range(max(1, samples)):
        if event.is_set():
            break
        reply = ask(brain, system, question, temperature=0.2 if i == 0 else temperature, event=event)
        replies.append(reply)
        answers.append(extract(reply))
        if stop_early and len(answers) == stop_early and len(set(answers)) == 1 and answers[0] is not None:
            break
    winner, share, counts = vote(answers)
    text = next((r for r, a in zip(replies, answers) if a == winner and winner is not None),
                replies[0] if replies else "")
    return dict(answer=winner, agreement=share, replies=replies, counts=counts, text=text)


# Maths -------------------------------------------------------------------------
MATH_SYSTEM = ("Solve the problem step by step. Check each calculation. End with one final line in the form "
               "'Answer: <value>' using just the number or expression, without units.")
PROGRAM_SYSTEM = ("Write a short Python program that computes the answer to the problem and prints only the "
                  "final value. Use exact arithmetic (fractions.Fraction) when division is involved. Allowed "
                  "modules: " + ", ".join(sorted(MODULES)) + ". Reply with one ```python code block and nothing else.")


def code_block(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text or "", re.S)
    if blocks:
        return max(blocks, key=len).strip()
    if "```" in (text or ""):
        return text.split("```", 1)[1].split("\n", 1)[-1].strip()
    return (text or "").strip()


def solve_math(brain, question, samples=4, programs=2, event=None, temperature=0.7, repair_programs=True):
    """Answer a maths question by verified majority vote over reasoning attempts and executed programs.

    Cleanly executed programs count 1.5 votes; failed programs get one repair turn;
    reasoning attempts with verified arithmetic errors are down-weighted.
    Returns dict(answer, agreement, text, votes, programs).
    """
    from verification import verify
    event = event or threading.Event()
    answers, weights, replies, ran = [], [], [], []
    for i in range(max(0, programs)):
        if event.is_set():
            break
        program = code_block(ask(brain, PROGRAM_SYSTEM, question, temperature=0.2 if i == 0 else temperature,
                                 event=event))
        try:
            output = compute(program)
        except ValueError as exc:
            output = f"Error: {exc}"
        if repair_programs and output.startswith("Error:") and not event.is_set():
            fix_prompt = (
                f"{question}\n\nYour previous Python program failed with:\n{output}\n"
                "Fix the Python program and print only the final value."
            )
            program = code_block(ask(brain, PROGRAM_SYSTEM, fix_prompt, temperature=0.2, event=event))
            try:
                output = compute(program)
            except ValueError as exc:
                output = f"Error: {exc}"
        ran.append(dict(program=program, output=output))
        lines = [l for l in output.splitlines() if l.strip()]
        ok = lines and not output.startswith(("Error", "Timed out", "(no output"))
        answers.append(normalize(lines[-1]) if ok else None)
        weights.append(1.5)
    for i in range(max(1, samples)):
        if event.is_set():
            break
        reply = ask(brain, MATH_SYSTEM, question, temperature=0.2 if i == 0 else temperature, event=event)
        replies.append(reply)
        answers.append(final_answer(reply))
        flagged = verify(reply, question=question).get("flagged", 0)
        weights.append(0.25 if flagged > 0 else 1.0)
        agreeing = [a for a in answers if a is not None]
        if len(agreeing) >= 3 and len(set(agreeing)) == 1 and len(agreeing) == len(answers):
            break  # unanimous so far: save time
    winner, share, counts = vote(answers, weights)
    text = next((r for r in replies if final_answer(r) == winner), replies[0] if replies else "")
    return dict(answer=winner, agreement=round(share, 3), text=text, votes=counts, programs=ran)


def math_tool(brain):
    from agents import Tool, schema
    def run(question):
        out = solve_math(brain, question)
        return (f"Answer: {out['answer']} (agreement {out['agreement']:.0%} across "
                f"{sum(1 for _ in out['votes'])} distinct answers)\nWorking:\n{out['text'][:2500]}")
    return Tool("solve_math", "Solve a maths word problem carefully with several checked attempts. "
                "Use for arithmetic, algebra, percentages, rates and probability.",
                schema(["question"], question=("string", "The full problem")), run, "read")


# Coding ------------------------------------------------------------------------
CODE_SYSTEM = ("You write correct, simple Python. Reply with one ```python block containing the complete "
               "solution (imports and helper functions included) and no tests or example usage.")
TEST_SYSTEM = ("Write 4 to 6 Python assert statements that check a correct solution to the task, including "
               "an edge case. Use only the function names from the task. Reply with one ```python block "
               "of assert lines only.")
HARNESS = r'''
import sys, traceback
solution = %(solution)r
tests = %(tests)r
scope = {"__name__": "__vidya_solution__"}
try:
    exec(compile(solution, "solution.py", "exec"), scope)
except Exception:
    print("SOLUTION ERROR"); traceback.print_exc(limit=2); print("PASSED 0 OF %(count)d"); sys.exit(1)
passed = 0
for i, test in enumerate(tests, 1):
    try:
        exec(compile(test, "test_%%d.py" %% i, "exec"), scope)
        passed += 1
    except Exception as exc:
        print("FAILED test %%d: %%s -> %%s: %%s" %% (i, test.strip()[:200], type(exc).__name__, str(exc)[:300]))
print("PASSED %%d OF %%d" %% (passed, len(tests)))
sys.exit(0 if passed == len(tests) else 1)
'''


def split_tests(text):
    """Top-level statements of a test snippet, each run separately so one failure does not hide others."""
    source = code_block(text)
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return [line for line in source.splitlines() if line.strip().startswith("assert")]
    lines = source.splitlines()
    setup, out = [], []
    for node in tree.body:
        chunk = "\n".join(lines[node.lineno - 1:node.end_lineno])
        if isinstance(node, ast.Assert):
            out.append("\n".join(setup + [chunk]))
        else:
            setup.append(chunk)  # imports and helper values shared by later asserts
    return out


def run_tests(solution, tests, timeout=10):
    """(passed, total, report) for a solution against a list of test statements."""
    program = HARNESS % dict(solution=solution, tests=list(tests), count=len(tests))
    status, output = run_isolated(program, timeout=timeout)
    match = re.search(r"PASSED (\d+) OF (\d+)", output)
    passed = int(match.group(1)) if match else 0
    return passed, len(tests), output if status else output.splitlines()[-1] if output else "ok"


def solve_code(brain, task, tests=None, samples=3, repairs=2, event=None, emit=None):
    """Write code for a small task, check it with tests, repair failures and keep the best attempt.

    `tests` is a string of assert statements; without it the model writes its own
    (shown in the result so a person can judge them). Returns dict(code, passed,
    total, tests, report, attempts).
    """
    event = event or threading.Event()
    emit = emit or (lambda item: None)
    own = tests is None
    cases = split_tests(tests) if tests else split_tests(ask(brain, TEST_SYSTEM, task, event=event))
    best = dict(code="", passed=-1, total=len(cases), report="")
    attempts = 0
    for sample in range(max(1, samples)):
        if event.is_set():
            break
        history = []
        prompt = task + ("\nThe solution must pass:\n" + "\n".join(cases) if cases and not own else "")
        for repair in range(repairs + 1):
            if event.is_set():
                break
            reply = ask(brain, CODE_SYSTEM, prompt, temperature=0.2 if sample == 0 else 0.7,
                        event=event, history=history)
            code = code_block(reply)
            attempts += 1
            passed, total, report = run_tests(code, cases) if cases else (0, 0, "no tests")
            emit(dict(type="result", tool="run_tests", text=f"attempt {attempts}: {passed}/{total}"))
            if passed > best["passed"]:
                best = dict(code=code, passed=passed, total=total, report=report)
            if cases and passed == total:
                return dict(best, tests=cases, own_tests=own, attempts=attempts)
            if not cases:
                return dict(best, tests=cases, own_tests=own, attempts=attempts)
            history += [dict(role="user", content=prompt), dict(role="assistant", content=f"```python\n{code}\n```")]
            prompt = (f"Running the tests gave:\n{report[-2000:]}\nFind the bug and reply with the full corrected "
                      "solution in one ```python block.")
    return dict(best, tests=cases, own_tests=own, attempts=attempts)


# Agents and knowledge ------------------------------------------------------------
PLANNER = ("Plan how to reach the goal with the available tools. Reply with a numbered list of 2 to 7 short "
           "steps, one line each, including how you will check the result. No other text.")


def make_plan(brain, goal, tools=(), event=None):
    """A short list of steps for a tool-using goal; [] when the brain gives nothing usable."""
    names = ", ".join(t.name for t in tools)[:1500]
    text = ask(brain, PLANNER, f"Goal: {goal}\nTools: {names}", temperature=0.2, event=event)
    steps = []
    for line in text.splitlines():
        match = re.match(r"\s*(?:\d+[.)]|[-*•])\s+(.+)", line)
        if match and match.group(1).strip():
            steps.append(match.group(1).strip()[:300])
    return steps[:7]


FACT_PATTERNS = re.compile(
    r"(?i)\b(who (is|was|were|invented|founded|wrote|won|discovered)|when (did|was|were|is)|what year|"
    r"how (many|much|tall|old|far|long ago)|population|capital of|founded|born|died|released|latest|"
    r"current|today|this (week|month|year)|price of|ceo of|president of|prime minister|record|"
    r"according to|statistics? (on|for)|version of)\b")


def needs_facts(question):
    """True for questions that depend on specific facts a small model often gets wrong."""
    question = question or ""
    capitals = len(re.findall(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-z]{2,}", question))
    return bool(FACT_PATTERNS.search(question)) or bool(re.search(r"\b(1[5-9]|20)\d\d\b", question)) \
        or capitals >= 2


# Command line ------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("math", "code", "ask"):
        s = sub.add_parser(name)
        s.add_argument("bundle", help="Export folder or http://host:port of a running chat.py")
        s.add_argument("question")
        s.add_argument("--samples", type=int, default=4)
    sub.choices["code"].add_argument("--tests", help="File with assert statements the solution must pass")
    sub.add_parser("compute").add_argument("code")
    args = p.parse_args()
    if args.command == "compute":
        print(compute(args.code))
        return
    from research import brain_for
    brain = brain_for(args.bundle)
    if args.command == "math":
        out = solve_math(brain, args.question, samples=args.samples)
        print(f"{out['text']}\n\nAnswer: {out['answer']} (agreement {out['agreement']:.0%}; votes {out['votes']})")
    elif args.command == "code":
        tests = Path(args.tests).read_text() if args.tests else None
        out = solve_code(brain, args.question, tests=tests, samples=args.samples)
        print(out["code"])
        print(f"\n# {out['passed']}/{out['total']} tests passed"
              + (" (tests written by Vidya: check them)" if out["own_tests"] else ""))
    else:
        out = self_consistent(brain, "Answer concisely. End with 'Answer: <short answer>'.", args.question,
                              samples=args.samples)
        print(f"{out['text']}\n\n(agreement {out['agreement']:.0%})")


if __name__ == "__main__":
    main()
