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
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import threading
import time

from agents import Policy, Tool, run as agent_run, schema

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
    while pending:
        ready = [s for s in pending if all(dep not in by_id or dep in done for dep in s.after)]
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
        if len(ids) != len(set(ids)):
            raise ValueError("Workflow step ids must be unique.")

    @classmethod
    def from_file(cls, path):
        data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        return cls(data["name"], data["steps"], description=data.get("description", ""))

    def run(self, tools, policy=None, inputs=None, brain=None, checkpoint=None, parallel=True, emit=None):
        policy = policy or Policy(allow=("read",))
        emit = emit or (lambda item: None)
        by_name = {t.name: t for t in tools}
        ckpt_path = Path(checkpoint).expanduser() if checkpoint else None
        results = {}
        if ckpt_path and ckpt_path.exists():
            saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
            results.update(saved.get("results", {}))
        lock = threading.Lock()
        t0 = time.monotonic()

        def save_checkpoint():
            if not ckpt_path:
                return
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            ckpt_path.write_text(json.dumps(dict(name=self.name, results=results), indent=2, default=str),
                                 encoding="utf-8")

        def exec_step(step):
            with lock:
                if step.id in results and results[step.id].get("status") in ("ok", "skipped"):
                    return results[step.id]
                ctx = {"inputs": dict(inputs or {}), **results}
            if not eval_condition(step.when, ctx):
                rec = dict(status="skipped", output="", elapsed=0.0)
                with lock:
                    results[step.id] = rec
                    save_checkpoint()
                emit(dict(type="step_skipped", step=step.id))
                return rec

            emit(dict(type="step_start", step=step.id, tool=step.tool))
            start = time.monotonic()
            last_err = None
            attempts = 1 + max(0, int(step.retries))
            for attempt in range(attempts):
                try:
                    if step.tool:
                        tool = by_name.get(step.tool)
                        if tool is None:
                            raise KeyError(f"Unknown workflow tool: {step.tool}")
                        args = render_template(step.args, ctx)
                        ok, reason = policy.permit(tool, args)
                        if not ok:
                            raise PermissionError(reason)
                        out = tool.run(**args)
                        if tool.untrusted:
                            from safety import quarantine
                            out = quarantine(str(out), step.tool)
                    elif step.prompt:
                        if brain is None:
                            raise RuntimeError(f"Step {step.id} requires a brain for prompt execution.")
                        rendered = render_template(step.prompt, ctx)
                        res = agent_run(brain, f"You are executing step {step.id} of workflow {self.name}.",
                                        rendered, tools, policy, steps=8)
                        out = res["answer"]
                    else:
                        raise ValueError(f"Step {step.id} must define either 'tool' or 'prompt'.")
                    rec = dict(status="ok", output=str(out), elapsed=round(time.monotonic() - start, 3))
                    with lock:
                        results[step.id] = rec
                        save_checkpoint()
                    emit(dict(type="step_done", step=step.id, status="ok"))
                    return rec
                except Exception as exc:
                    last_err = f"{type(exc).__name__}: {exc}"
                    if attempt + 1 < attempts:
                        continue
            rec = dict(status="error", output="", error=last_err, elapsed=round(time.monotonic() - start, 3))
            with lock:
                results[step.id] = rec
                save_checkpoint()
            emit(dict(type="step_error", step=step.id, error=last_err))
            if not step.continue_on_error:
                raise RuntimeError(f"Workflow {self.name} failed at step {step.id}: {last_err}")
            return rec

        failed = None
        try:
            for wave in waves(self.steps):
                if parallel and len(wave) > 1:
                    with ThreadPoolExecutor(max_workers=min(4, len(wave))) as pool:
                        list(pool.map(exec_step, wave))
                else:
                    for step in wave:
                        exec_step(step)
        except Exception as exc:
            failed = str(exc)

        return dict(
            name=self.name,
            ok=(failed is None),
            error=failed,
            elapsed=round(time.monotonic() - t0, 3),
            results=results,
        )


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
