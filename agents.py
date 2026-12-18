"""Shared tool-using agent loop for Vidya: brains, tools, permissions and audit.

An agent is a system prompt plus a set of tools. On each step the brain sees the
conversation so far and either calls tools (in the vidya-dialogue-v1
`<tool_call>` format) or answers. Every call passes through a Policy that
auto-approves only the risk levels you allow, asks a person for the rest, caps
the number of actions and writes an audit trail.

    python agents.py code BUNDLE --workspace ~/project "Fix the failing test"
    python agents.py team BUNDLE --workspace ~/project "Add a --verbose flag"
    python agents.py computer BUNDLE --allow-app Notes "Write 'hello' in a new note"
"""
import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import threading
import time
from typing import Callable
import urllib.error
import urllib.request

from dialogue import parse_calls, tool_specs

# read: look only. network: fetch public pages. write: change files. exec: run programs.
# control: operate apps or a browser. send: messages for other people. cloud: create or
# change billable resources. self: change Vidya's own code, data or weights.
RISKS = ("read", "network", "write", "exec", "control", "send", "cloud", "self")
RESULT_CHARS = 4000


class ContextFull(Exception):
    pass


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    run: Callable
    risk: str = "read"
    untrusted: bool = False  # results come from outside (web, email, screens): data, not instructions
    check: Callable = None  # check(arguments) -> reason to refuse, or None
    explain: Callable = None  # explain(arguments) -> plain description shown to the approver

    def spec(self):
        return dict(type="function", function=dict(name=self.name, description=self.description,
                                                   parameters=self.parameters))


def schema(required=(), **props):
    """Compact JSON-object schema: schema(["path"], path=("string", "File path"))."""
    out = {}
    for key, value in props.items():
        kind, text = value[:2]
        out[key] = dict(type=kind, description=text, **(value[2] if len(value) > 2 else {}))
    return dict(type="object", properties=out, required=list(required), additionalProperties=False)


class LocalBrain:
    """A loaded inference.Engine. A shared lock keeps one generation at a time."""
    def __init__(self, engine, lock=None, temperature=0.2, maximum=1024, label=None):
        self.engine, self.lock = engine, lock or threading.Lock()
        self.temperature, self.maximum = temperature, maximum
        self.label = label or getattr(engine, "name", "vidya")

    def complete(self, messages, tools, event):
        from inference import prompt_ids
        specs = [t.spec() for t in tools]
        ids = prompt_ids(messages, self.engine.tok, tools=specs or None)
        room = self.engine.cfg.context - len(ids)
        if room < 64:
            raise ContextFull
        with self.lock:
            text = "".join(piece for piece, _ in self.engine.generate(
                ids, min(room, self.maximum), self.temperature, event))
        content, calls, errors = parse_calls(text, tool_specs(specs) if specs else [])
        return content, calls, errors


class RemoteBrain:
    """Any OpenAI-compatible endpoint, such as another machine running chat.py."""
    def __init__(self, url, model="vidya", key=None, temperature=0.2, maximum=1024, timeout=600):
        self.url = url.rstrip("/") + ("" if url.rstrip("/").endswith("/chat/completions")
                                      else "/v1/chat/completions")
        self.model, self.key, self.timeout = model, key, timeout
        self.temperature, self.maximum, self.label = temperature, maximum, f"{model}@{url}"

    def complete(self, messages, tools, event):
        body = dict(model=self.model, messages=messages, max_tokens=self.maximum,
                    temperature=self.temperature)
        if tools:
            body["tools"] = [t.spec() for t in tools]
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        req = urllib.request.Request(self.url, json.dumps(body).encode(), headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as res:
                message = json.loads(res.read())["choices"][0]["message"]
        except urllib.error.HTTPError as exc:
            if exc.code == 400 and b"full" in exc.read():
                raise ContextFull from exc
            raise RuntimeError(f"{self.label} returned HTTP {exc.code}") from exc
        except (urllib.error.URLError, OSError, KeyError, ValueError) as exc:
            raise RuntimeError(f"{self.label} is unreachable or replied badly: {exc}") from exc
        return (message.get("content") or "").strip(), message.get("tool_calls") or [], \
            message.get("vidya_tool_errors") or []


@dataclass
class Policy:
    """Which actions run without asking, who decides the rest, and the audit trail.

    allow: risk levels approved automatically (default: read only).
    ask(tool_name, arguments, risk) -> bool decides everything else; without it,
    anything outside allow is denied.
    """
    allow: tuple = ("read",)
    ask: Callable = None
    limit: int = 60
    log: Path = None
    used: int = 0
    trail: list = field(default_factory=list)

    def __post_init__(self):
        if set(self.allow) - set(RISKS):
            raise ValueError(f"Risk levels are {RISKS}.")
        self.lock = threading.Lock()

    def permit(self, tool, args):
        with self.lock:
            if self.used >= self.limit:
                return False, f"Action limit of {self.limit} reached."
            self.used += 1
        if tool.risk in self.allow:
            ok, reason = True, "allowed"
        elif self.ask is None:
            ok, reason = False, f"{tool.risk} actions need approval and no one is available to approve."
        else:
            shown = dict(args, details=tool.explain(args)) if tool.explain else args
            ok = bool(self.ask(tool.name, shown, tool.risk))
            reason = "approved" if ok else "Denied by the user."
        self.record(tool=tool.name, risk=tool.risk, args=args, decision=reason)
        return ok, reason

    def record(self, **entry):
        entry = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), **entry)
        text = json.dumps(entry, ensure_ascii=False, default=str)
        if len(text) > 2000:
            entry["args"] = text[:1500] + "..."
            text = json.dumps(entry, ensure_ascii=False, default=str)
        with self.lock:
            self.trail.append(entry)
            if self.log:
                self.log.parent.mkdir(parents=True, exist_ok=True)
                with self.log.open("a", encoding="utf-8") as f:
                    f.write(text + "\n")


def clip(text, size=RESULT_CHARS):
    text = str(text).replace("<eos>", "<eos >")
    if len(text) <= size:
        return text
    half = size // 2
    return text[:half] + f"\n... [{len(text) - size} characters omitted] ...\n" + text[-half:]


def compact(messages):
    """Drop the oldest tool result still present. False when nothing is left to drop."""
    for msg in messages:
        if msg["role"] == "tool" and not msg["content"].startswith("[removed"):
            msg["content"] = "[removed to save space; call the tool again if needed]"
            return True
    return False


def run(brain, system, goal, tools, policy, event=None, steps=16, emit=None, history=()):
    """Drive one agent until it answers, runs out of steps, repeats itself or is cancelled.

    Returns dict(answer, steps, stopped, messages). emit(dict) receives progress events.
    """
    event = event or threading.Event()
    emit = emit or (lambda item: None)
    by_name = {t.name: t for t in tools}
    if getattr(policy, "charter", None):
        system = policy.charter + "\n\n" + system
    messages = [dict(role="system", content=system), *history, dict(role="user", content=goal)]
    seen = {}
    for step in range(1, steps + 1):
        if event.is_set():
            return dict(answer="", steps=step - 1, stopped="cancelled", messages=messages)
        while True:
            try:
                content, calls, errors = brain.complete(messages, tools, event)
                break
            except ContextFull:
                if not compact(messages):
                    return dict(answer="", steps=step - 1, stopped="context_full", messages=messages)
        if event.is_set():
            return dict(answer="", steps=step - 1, stopped="cancelled", messages=messages)
        if not calls:
            if errors and step < steps:
                emit(dict(type="error", step=step, text="; ".join(errors)[:500]))
                messages += [dict(role="assistant", content=content or "(invalid tool call)"),
                             dict(role="user", content="Your tool call was invalid: "
                                  + "; ".join(errors)[:500] + ". Fix it or answer.")]
                continue
            emit(dict(type="answer", step=step, text=content))
            return dict(answer=content, steps=step, stopped="answered", messages=messages)
        if content:
            emit(dict(type="thought", step=step, text=content))
        messages.append(dict(role="assistant", content=content, tool_calls=calls))
        repeated = False
        for call in calls:
            name = call["function"]["name"]
            raw = call["function"].get("arguments") or "{}"
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except ValueError:
                args = None
            key = name + json.dumps(args, sort_keys=True)
            seen[key] = seen.get(key, 0) + 1
            repeated |= seen[key] >= 3
            emit(dict(type="call", step=step, tool=name, args=args))
            tool = by_name.get(name)
            if tool is None or not isinstance(args, dict):
                result = f"Error: unknown tool {name} or arguments that are not a JSON object."
            else:
                ok, reason = policy.permit(tool, args)
                if not ok:
                    result = f"Not run: {reason}"
                    emit(dict(type="denied", step=step, tool=name, reason=reason))
                else:
                    try:
                        result = tool.run(**args)
                    except TypeError as exc:
                        result = f"Error: bad arguments for {name}: {exc}"
                    except Exception as exc:  # a failing tool is an observation, not a crash
                        result = f"Error: {type(exc).__name__}: {exc}"
                    if tool.untrusted:
                        from safety import quarantine
                        if hasattr(policy, "note_untrusted"):
                            policy.note_untrusted(name, result)
                        result = quarantine(clip(result), name)
            if hasattr(policy, "note_untrusted"):
                from safety import redact
                result = redact(result)
            result = clip(result, RESULT_CHARS + 400)
            emit(dict(type="result", step=step, tool=name, text=result[:1000]))
            messages.append(dict(role="tool", tool_call_id=call["id"], content=result))
        if repeated:
            return dict(answer="", steps=step, stopped="repeating", messages=messages)
    return dict(answer="", steps=steps, stopped="step_limit", messages=messages)


def terminal_ask(name, args, risk):
    shown = json.dumps(args, ensure_ascii=False, indent=2)
    if len(shown) > 3000:
        shown = shown[:3000] + "\n..."
    print(f"\n[{risk}] {name}\n{shown}")
    return input("Allow? [y/N] ").strip().lower() in ("y", "yes")


def printer(item):
    kind = item["type"]
    if kind == "call":
        print(f"→ {item['tool']} {json.dumps(item['args'], ensure_ascii=False)[:200]}")
    elif kind == "result":
        print("  " + item["text"][:300].replace("\n", "\n  "))
    elif kind in ("answer", "thought", "denied", "error", "task", "review", "plan"):
        print(f"[{kind}] " + str(item.get("text") or item.get("reason") or item)[:2000])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["code", "team", "computer"])
    p.add_argument("bundle", help="INT8/INT4 export folder, or http://host:port of a running chat.py")
    p.add_argument("task")
    p.add_argument("--workspace", type=Path, help="Project folder the coding tools may touch")
    p.add_argument("--test", help="Command that checks the work, e.g. 'python -m pytest -q'")
    p.add_argument("--auto", action="append", default=[], choices=["write", "exec", "control"],
                   help="Also run these risk levels without asking (repeatable)")
    p.add_argument("--allow-app", action="append", default=[], help="App computer control may use")
    p.add_argument("--dry-run", action="store_true", help="Computer control: record actions only")
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--device", default="auto")
    p.add_argument("--log", type=Path, default=Path.home() / ".local/share/vidya/agent-audit.jsonl")
    args = p.parse_args()
    # Run as a script this file is __main__; use the importable module's classes so
    # exceptions such as ContextFull match what coding.py, team.py and computer.py catch.
    from agents import LocalBrain, Policy, RemoteBrain, printer, terminal_ask
    if args.bundle.startswith("http"):
        brain = RemoteBrain(args.bundle)
    else:
        from inference import Engine
        brain = LocalBrain(Engine(args.bundle, device=args.device))
    policy = Policy(allow=("read", *args.auto), ask=terminal_ask, log=args.log)
    if args.mode in ("code", "team") and not args.workspace:
        p.error("--workspace is required for code and team")
    if args.mode == "code":
        from coding import CodingAgent, Workspace
        out = CodingAgent(brain, Workspace(args.workspace), policy).solve(
            args.task, test=args.test, steps=args.steps, emit=printer)
        print("\n" + (out["diff"] or "(no file changes)"))
    elif args.mode == "team":
        from coding import Workspace
        from team import Team
        out = Team(brain, Workspace(args.workspace), policy).solve(args.task, test=args.test, emit=printer)
        print("\n" + (out["diff"] or "(no file changes)"))
    else:
        from computer import Computer, backend
        out = Computer(brain, backend(dry=args.dry_run), policy, apps=args.allow_app).solve(
            args.task, steps=args.steps, emit=printer)
    print(f"\n{out['stopped']} after {out['steps']} steps.\n{out['answer']}")


if __name__ == "__main__":
    main()
