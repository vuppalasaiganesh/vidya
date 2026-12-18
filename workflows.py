"""General-purpose agentic workflow engine for Vidya: DAG execution, branching, checkpoints, and resume.

Chains any Vidya tools (browser, remote browser, GitHub, documents, media/voice,
MCP, plugins, coding, or agent prompts) into repeatable multi-step pipelines:

    {
      "name": "repo_briefing",
      "steps": [
        {"id": "repo", "tool": "github_get_repo", "args": {"repo": "{{inputs.repo}}"}},
        {"id": "issues", "tool": "github_list_issues", "args": {"repo": "{{inputs.repo}}"}, "after": ["repo"]},
        {"id": "speak", "tool": "speak", "args": {"text": "Issues: {{issues.output}}"}, "after": ["issues"], "when": "{{inputs.voice}}"}
      ]
    }

Every tool call still passes through Vidya's Policy / Guard, so approvals,
budgets, secret redaction, and the STOP kill switch apply across the whole run.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import hashlib
import os
import tempfile
from dialogue import check
import json
from pathlib import Path
import re
import threading
import time

from agents import FAILED, Policy, Tool, run as agent_run, schema

TEMPLATE_VAR = re.compile(r"\{\{\s*([A-Za-z0-9_.-]+)\s*\}\}")


@dataclass
class Step:
    id: str
    tool: str = None
    prompt: str = None
    args: dict = field(default_factory=dict)
    after: list = field(default_factory=list)
    when: str = None
    retries: int = 0
    continue_on_error: bool = False


def render_template(value, context):
    """Recursively substitute {{path.to.value}} placeholders from context."""
    def lookup(expr):
        cur = context
        for part in expr.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                return ""
        return cur

    if isinstance(value, str):
        full = TEMPLATE_VAR.fullmatch(value.strip())
        if full:
            resolved = lookup(full.group(1))
            return resolved if resolved != "" else ""
        return TEMPLATE_VAR.sub(lambda m: str(lookup(m.group(1))), value)
    if isinstance(value, list):
        return [render_template(v, context) for v in value]
    if isinstance(value, dict):
        return {k: render_template(v, context) for k, v in value.items()}
    return value


def eval_condition(expr, context):
    if expr is None:
        return True
    val = render_template(expr, context)
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    return s not in ("", "false", "0", "none", "null", "no")


def waves(steps):
    """Topologically group steps into parallelizable execution waves."""
    done, pending, out = set(), list(steps), []
    by_id = {s.id for s in steps}
    if any(dep not in by_id for s in steps for dep in s.after):
        raise ValueError("Unknown workflow dependency")
    while pending:
        ready = [s for s in pending if all(dep in done for dep in s.after)]
        if not ready:
            raise ValueError(f"Workflow has a dependency cycle involving: {[s.id for s in pending]}")
        out.append(ready)
        done |= {s.id for s in ready}
        pending = [s for s in pending if s not in ready]
    return out


class Workflow:
    def __init__(self, name, steps, description=""):
        self.name = name
        self.description = description
        self.steps = [s if isinstance(s, Step) else Step(**s) for s in steps]
        ids = [s.id for s in self.steps]
        if any(bool(s.tool) == bool(s.prompt) for s in self.steps):
            raise ValueError("Each step needs exactly one tool or prompt")
        if any(not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", key)
               or key == "inputs" for key in ids):
            raise ValueError("Use simple step IDs other than inputs")
        if len(ids) != len(set(ids)):
            raise ValueError("Workflow step ids must be unique.")

    @classmethod
    def from_file(cls, path):
        data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        return cls(data["name"], data["steps"], description=data.get("description", ""))

    def run(self, tools, policy=None, inputs=None, brain=None, checkpoint=None, parallel=True, emit=None, *, reconcile=None):
        path = Path(checkpoint).expanduser() if checkpoint else None
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.is_symlink():
                raise ValueError("Use a private checkpoint file")
            with path.with_name(path.name+".lock").open("a") as handle:
                if os.name == "nt":
                    import msvcrt
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self._run(tools, policy, inputs, brain, path, parallel, emit, reconcile)
        return self._run(tools, policy, inputs, brain, None, parallel, emit, reconcile)

    def _run(self, tools, policy, inputs, brain, path, parallel, emit, reconcile):
        policy = policy or Policy(allow=("read",))
        emit = emit or (lambda item: None)
        by_name = {t.name: t for t in tools}
        if len(by_name) != len(tools):
            raise ValueError("Ambiguous workflow tool names")
        groups = waves(self.steps)
        if any(step.tool and step.tool not in by_name for step in self.steps):
            raise ValueError("Workflow references an unavailable tool")
        definition = dict(name=self.name, steps=[asdict(s) for s in self.steps], inputs=inputs or {},
                          tools=[(t.spec(), t.risk, t.untrusted) for t in tools])
        identity = hashlib.sha256(json.dumps(definition, sort_keys=True, allow_nan=False,
                                               default=str).encode()).hexdigest()
        results = {}
        if path and path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("identity") != identity:
                raise ValueError("Different workflow, inputs or tools. Review prior actions before starting fresh.")
            results = saved["results"]
            for key, rec in results.items():
                if rec.get("untrusted") and hasattr(policy, "note_untrusted"):
                    policy.note_untrusted(key, rec["output"])
        lock = threading.Lock()
        t0 = time.monotonic()

        def save(step, rec):
            with lock:
                results[step.id] = rec
                if path:
                    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                                     delete=False) as tmp:
                        try:
                            json.dump(dict(name=self.name, identity=identity, results=results), tmp, default=str)
                            tmp.flush()
                            os.fsync(tmp.fileno())
                        except BaseException:
                            Path(tmp.name).unlink(missing_ok=True)
                            raise
                    os.replace(tmp.name, path)
                    if os.name != "nt":
                        directory = os.open(path.parent, os.O_RDONLY)
                        try:
                            os.fsync(directory)
                        finally:
                            os.close(directory)
            return rec

        # Only an explicit host callback can resolve ambiguous outcomes. Never expose it as a tool.
        for step in self.steps:
            rec = results.get(step.id, {})
            if rec.get("status") in ("pending", "uncertain"):
                decision = reconcile(step.id, dict(rec)) if reconcile else None
                if decision == ("not_run", ""):
                    save(step, dict(status="retry", output=""))
                elif (isinstance(decision, tuple) and len(decision) == 2 and decision[0] == "completed"
                      and isinstance(decision[1], str)):
                    from safety import quarantine
                    if hasattr(policy, "note_untrusted"):
                        policy.note_untrusted(step.id, decision[1])
                    save(step, dict(status="ok", output=quarantine(decision[1], "reconciliation"),
                                    untrusted=True, reconciled=True))
                else:
                    raise ValueError(f"Review the outcome of {step.id} before resuming. Automatic replay blocked.")

        def check_stop():
            if hasattr(policy, "halted") and policy.halted():
                raise RuntimeError("Workflow paused by stop file")

        def readonly(step):
            return step.tool in by_name and by_name[step.tool].risk == "read"

        def exec_step(step):
            check_stop()
            with lock:
                if results.get(step.id, {}).get("status") in ("ok", "skipped"):
                    return
                ctx = {"inputs": dict(inputs or {}), **results}
            if any(ctx[dep]["status"] not in ("ok", "skipped") for dep in step.after):
                save(step, dict(status="blocked", output="", elapsed=0.))
                emit(dict(type="step_blocked", step=step.id))
                return
            if not eval_condition(step.when, ctx):
                save(step, dict(status="skipped", output="", elapsed=0.))
                emit(dict(type="step_skipped", step=step.id))
                return
            emit(dict(type="step_start", step=step.id, tool=step.tool))
            start = time.monotonic()
            retries = min(3, max(0, int(step.retries))) if readonly(step) else 0
            pending = untrusted = False
            for attempt in range(retries+1):
                check_stop()
                try:
                    if step.tool:
                        tool = by_name[step.tool]
                        args = render_template(step.args, ctx)
                        check(args, tool.parameters)
                        ok, reason = policy.permit(tool, args)
                        if not ok:
                            raise PermissionError(reason)
                        check_stop()
                        if not readonly(step):
                            save(step, dict(status="pending", output=""))
                            pending = True
                            check_stop()
                        out = tool.run(**args)
                        if FAILED.match(str(out)):
                            raise RuntimeError(str(out)[:300])
                        untrusted = tool.untrusted
                        if untrusted:
                            from safety import quarantine
                            if hasattr(policy, "note_untrusted"):
                                policy.note_untrusted(tool.name, str(out))
                            out = quarantine(str(out), step.tool)
                    elif step.prompt and brain is not None:
                        rendered = render_template(step.prompt, ctx)
                        save(step, dict(status="pending", output=""))
                        pending = True
                        res = agent_run(brain, f"Execute step {step.id} of workflow {self.name}.",
                                        rendered, tools, policy, steps=8, plan=True)
                        if res["stopped"] != "answered" or res["stats"]["failed"]:
                            raise RuntimeError("Agent step incomplete or tool failure unresolved")
                        out = res["answer"]
                    else:
                        raise ValueError("Provide a tool or a prompt with a brain")
                    break
                except Exception as exc:
                    if attempt < retries and isinstance(exc, (TimeoutError, ConnectionError)):
                        emit(dict(type="step_retry", step=step.id, attempt=attempt+2))
                        time.sleep(.2 * 2**attempt)
                        continue
                    error = f"{type(exc).__name__}: {exc}"
                    save(step, dict(status="uncertain" if pending else "error", output="", error=error,
                                    elapsed=round(time.monotonic()-start, 3)))
                    emit(dict(type="step_error", step=step.id, error=error))
                    if pending or not step.continue_on_error:
                        raise RuntimeError(f"Workflow stopped at {step.id}: {error}") from exc
                    return
            save(step, dict(status="ok", output=str(out), untrusted=untrusted,
                            elapsed=round(time.monotonic()-start, 3)))
            emit(dict(type="step_done", step=step.id, status="ok"))

        failed = None
        try:
            for wave in groups:
                if parallel and len(wave) > 1 and all(readonly(s) for s in wave):
                    with ThreadPoolExecutor(max_workers=min(4, len(wave))) as pool:
                        list(pool.map(exec_step, wave))
                else:
                    for step in wave:
                        exec_step(step)
        except Exception as exc:
            failed = str(exc)
        if not failed and any(r["status"] not in ("ok", "skipped") for r in results.values()):
            failed = "One or more steps failed or were blocked"
        return dict(name=self.name, ok=failed is None, error=failed,
                    elapsed=round(time.monotonic()-t0, 3), results=results)


def workflow_tool(tools, policy, brain=None):
    """Expose a `run_workflow` tool so an agent can execute a saved JSON workflow."""
    def _run(path, inputs_json="{}"):
        wf = Workflow.from_file(path)
        inputs = json.loads(inputs_json) if isinstance(inputs_json, str) else dict(inputs_json)
        out = wf.run(tools, policy=policy, inputs=inputs, brain=brain)
        return json.dumps(out, indent=2, default=str)[:8000]

    return Tool(
        "run_workflow",
        "Run a multi-step JSON workflow definition using Vidya's active tools.",
        schema(["path"], path=("string", "Path to workflow JSON file"),
               inputs_json=("string", "Optional JSON object of workflow inputs")),
        _run,
        "exec",
    )
