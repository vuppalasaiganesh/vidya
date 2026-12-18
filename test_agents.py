"""Checks for the agent loop, coding engine, computer control and team.

A scripted engine replays fixed replies, so these verify tool plumbing,
permissions and safety limits, not how well a trained model plans.
"""
import json
import os
from http.server import ThreadingHTTPServer
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
import urllib.request

import torch

from agents import LocalBrain, Policy, RemoteBrain, Tool, clip, run, schema
from coding import CodingAgent, Workspace
from computer import Computer, Controls, DryRunBackend
from team import Team, parse_plan, parse_verdict, waves
from test_workflows import ByteTokenizer


def call(name, **args):
    return "<tool_call>" + json.dumps(dict(name=name, arguments=args)) + "</tool_call>"


class ScriptEngine:
    """Replies with the next scripted text on each generate call."""
    name, mode, device = "vidya-test", "int4", torch.device("cpu")

    def __init__(self, replies, context=200_000):
        self.tok = ByteTokenizer()
        self.cfg = SimpleNamespace(context=context)
        self.replies = list(replies)
        self.prompts = []

    def generate(self, ids, maximum, temperature, cancelled, top_p=1.0, seed=None):
        self.prompts.append(bytes(i for i in ids if i < 256).decode(errors="replace"))
        yield (self.replies.pop(0) if self.replies else "Done."), "stop"


class RoleBrain:
    """Answers by role, recognised from the system prompt, for team tests."""
    def __init__(self, scripts):
        self.scripts = {k: list(v) for k, v in scripts.items()}
        self.label = "roles"

    def complete(self, messages, tools, event):
        system = messages[0]["content"]
        for role, replies in self.scripts.items():
            if role in system and replies:
                text = replies.pop(0)
                break
        else:
            text = "Done."
        from dialogue import parse_calls, tool_specs
        specs = tool_specs([t.spec() for t in tools]) if tools else []
        return parse_calls(text, specs)


def project():
    tmp = tempfile.TemporaryDirectory()
    root = Path(tmp.name)
    (root / "app.py").write_text("def add(a, b):\n    return a - b\n")
    (root / "test_app.py").write_text("from app import add\nassert add(2, 3) == 5, 'add is wrong'\n")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("secret")
    return tmp, root


class LoopChecks(unittest.TestCase):
    def test_tool_call_then_answer(self):
        engine = ScriptEngine([call("echo", text="hi"), "It said hi."])
        tool = Tool("echo", "Echo text", schema(["text"], text=("string", "Text")), lambda text: text.upper())
        events = []
        out = run(LocalBrain(engine), "Be useful.", "Say hi", [tool], Policy(), emit=events.append)
        self.assertEqual(out["answer"], "It said hi.")
        self.assertEqual(out["stopped"], "answered")
        self.assertIn('"content": "HI"', engine.prompts[1])
        self.assertEqual([e["type"] for e in events], ["call", "result", "answer"])

    def test_invalid_call_gets_feedback(self):
        engine = ScriptEngine([call("missing"), "Recovered."])
        out = run(LocalBrain(engine), "s", "g", [Tool("x", "", schema(), lambda: "")], Policy())
        self.assertEqual(out["answer"], "Recovered.")
        self.assertIn("invalid", engine.prompts[1])

    def test_repeats_and_limits_stop(self):
        engine = ScriptEngine([call("x")] * 5)
        out = run(LocalBrain(engine), "s", "g", [Tool("x", "", schema(), lambda: "same")], Policy())
        self.assertEqual(out["stopped"], "repeating")
        engine = ScriptEngine([call("x", n=i) for i in range(10)])
        tool = Tool("x", "", schema(n=("integer", "n")), lambda n: str(n))
        self.assertEqual(run(LocalBrain(engine), "s", "g", [tool], Policy(), steps=3)["stopped"], "step_limit")

    def test_policy(self):
        tool = Tool("w", "", schema(), lambda: "wrote", "write")
        self.assertFalse(Policy().permit(tool, {})[0])
        asked = []
        policy = Policy(ask=lambda *a: asked.append(a) or True, limit=2)
        self.assertTrue(policy.permit(tool, {})[0])
        self.assertTrue(Policy(allow=("read", "write")).permit(tool, {})[0])
        policy.permit(tool, {})
        self.assertEqual(policy.permit(tool, {}), (False, "Action limit of 2 reached."))
        self.assertEqual(len(asked), 2)
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "audit.jsonl"
            Policy(log=log).permit(tool, {"a": 1})
            self.assertEqual(json.loads(log.read_text())["decision"].split()[0], "write")
        with self.assertRaises(ValueError):
            Policy(allow=("everything",))

    def test_denied_action_is_reported_not_run(self):
        ran = []
        tool = Tool("w", "", schema(), lambda: ran.append(1) or "wrote", "write")
        engine = ScriptEngine([call("w"), "ok"])
        run(LocalBrain(engine), "s", "g", [tool], Policy())
        self.assertFalse(ran)
        self.assertIn("Not run", engine.prompts[1])

    def test_context_compaction(self):
        engine = ScriptEngine([call("big", n=1), call("big", n=2), "fine"], context=8000)
        tool = Tool("big", "", schema(n=("integer", "n")), lambda n: "x" * 3900)
        out = run(LocalBrain(engine), "s", "g", [tool], Policy())
        self.assertEqual(out["answer"], "fine")
        self.assertIn("[shortened to save space", engine.prompts[-1])

    def test_clip_and_remote_url(self):
        self.assertIn("omitted", clip("a" * 10000, 100))
        self.assertNotIn("<eos>", clip("x<eos>y"))
        self.assertTrue(RemoteBrain("http://127.0.0.1:8766").url.endswith("/v1/chat/completions"))


class WorkspaceChecks(unittest.TestCase):
    def setUp(self):
        self.tmp, self.root = project()
        self.ws = Workspace(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_paths_stay_inside(self):
        for bad in ("../x", "/etc/passwd", ".git/config", ""):
            with self.assertRaises(ValueError):
                self.ws.read_file(bad)
        os.symlink("/etc", self.root / "link")
        with self.assertRaises(ValueError):
            self.ws.read_file("link/hosts")
        self.assertNotIn("link", self.ws.list_files())
        self.assertNotIn(".git", self.ws.list_files())

    def test_read_search_outline(self):
        self.assertIn("    2     return a - b", self.ws.read_file("app.py"))
        self.assertIn("app.py:2:", self.ws.search(r"a - b"))
        self.assertIn("def add(a, b)", self.ws.outline("app.py"))
        with self.assertRaises(ValueError):
            self.ws.search("(")

    def test_edit_diff_undo(self):
        with self.assertRaises(ValueError):
            self.ws.edit_file("app.py", "missing", "x")
        self.ws.edit_file("app.py", "a - b", "a + b")
        self.ws.write_file("new/util.py", "X = 1\n")
        diff = self.ws.diff()
        self.assertIn("+    return a + b", diff)
        self.assertIn("--- /dev/null", diff)
        self.ws.undo()
        self.assertIn("a - b", (self.root / "app.py").read_text())
        self.assertFalse((self.root / "new/util.py").exists())

    def test_commands(self):
        self.assertTrue(self.ws.run_command(f"{sys.executable} -c \"print('ok')\"").startswith("exit code 0"))
        for bad in ("rm -rf /", "curl http://example.com", "git push", "bash -c ls"):
            with self.assertRaises(ValueError):
                self.ws.run_command(bad)
        os.environ["VIDYA_TEST_TOKEN"] = "hidden"
        try:
            out = self.ws.run_command(sys.executable + " -c \"import os; print(os.environ.get('VIDYA_TEST_TOKEN'))\"")
        finally:
            del os.environ["VIDYA_TEST_TOKEN"]
        self.assertIn("None", out)


class CodingChecks(unittest.TestCase):
    def test_fix_with_repair_round(self):
        tmp, root = project()
        with tmp:
            engine = ScriptEngine([
                call("read_file", path="app.py"),
                call("edit_file", path="app.py", old="a - b", new="a * b"),
                "Changed add.",
                call("edit_file", path="app.py", old="a * b", new="a + b"),
                "Fixed add to use +.",
            ])
            policy = Policy(allow=("read", "write", "exec"))
            out = CodingAgent(LocalBrain(engine), Workspace(root), policy).solve(
                "Fix add", test=f"{sys.executable} test_app.py")
            self.assertEqual(out["answer"], "Fixed add to use +.")
            self.assertTrue(out["check"].startswith("exit code 0"))
            self.assertIn("+    return a + b", out["diff"])
            self.assertIn("still fails", engine.prompts[3])

    def test_read_only_has_no_write_tools(self):
        tmp, root = project()
        with tmp:
            engine = ScriptEngine([call("edit_file", path="app.py", old="a - b", new="a + b"), "Looked."])
            out = CodingAgent(LocalBrain(engine), Workspace(root), Policy(allow=RISKS_ALL)).solve(
                "Explain", write=False, execute=False)
            self.assertEqual(out["diff"], "")
            self.assertNotIn('"name":"edit_file"', engine.prompts[0])


RISKS_ALL = ("read", "write", "exec", "control")


class ComputerChecks(unittest.TestCase):
    def test_observe_click_type(self):
        device = DryRunBackend()
        engine = ScriptEngine([call("observe"), call("click", element=1), call("type_text", text="hello"),
                               "Wrote hello in a new note."])
        computer = Computer(LocalBrain(engine), device, Policy(allow=RISKS_ALL), apps=["Notes"])
        computer.controls.pause = 0
        out = computer.solve("Write hello")
        self.assertEqual(out["answer"], "Wrote hello in a new note.")
        self.assertEqual(device.actions, [("click", 200, 40, "left", False), ("type", "hello")])
        self.assertIn("[1] Button 'New Note' at (200,40)", engine.prompts[1])

    def test_allowlist_and_blocked_apps(self):
        controls = Controls(DryRunBackend(app="Mail"), apps=["Notes"], pause=0)
        with self.assertRaises(PermissionError):
            controls.type_text("x")
        controls = Controls(DryRunBackend(app="Terminal"), pause=0)
        with self.assertRaises(PermissionError):
            controls.press_keys("return")
        with self.assertRaises(PermissionError):
            Controls(DryRunBackend(), apps=["Notes"], pause=0).open_app("Safari")

    def test_control_needs_approval_by_default(self):
        device = DryRunBackend()
        engine = ScriptEngine([call("click", x=5, y=5), "Could not click."])
        Computer(LocalBrain(engine), device, Policy()).solve("click")
        self.assertEqual(device.actions, [])

    def test_stop_corner_ends_run(self):
        device = DryRunBackend()
        device.mouse = lambda: (0, 0)
        engine = ScriptEngine([call("click", x=5, y=5), call("click", x=6, y=6), "never"])
        computer = Computer(LocalBrain(engine), device, Policy(allow=RISKS_ALL))
        out = computer.solve("click twice")
        self.assertEqual(out["stopped"], "cancelled")
        self.assertEqual(device.actions, [])


class TeamChecks(unittest.TestCase):
    def test_plan_parsing(self):
        plan = parse_plan('Plan: [{"id": 1, "role": "researcher", "task": "find add", "after": []},'
                          ' {"id": 2, "role": "coder", "task": "fix", "after": [1, 9]},'
                          ' {"id": 3, "role": "boss", "task": "x"}]', "goal", "pytest")
        self.assertEqual([t["role"] for t in plan], ["researcher", "coder", "tester"])
        self.assertEqual(plan[1]["after"], [1])
        self.assertEqual(parse_plan("no json", "goal")[0], dict(id=1, role="coder", task="goal", after=[]))
        self.assertEqual([[t["id"] for t in w] for w in waves(plan)], [[1], [2], [3]])
        cyclic = [dict(id=1, after=[2]), dict(id=2, after=[1])]
        self.assertEqual(len(waves(cyclic)), 2)

    def test_verdicts(self):
        self.assertEqual(parse_verdict('{"approve": true}'), (True, []))
        self.assertEqual(parse_verdict('{"approve": false, "issues": ["bug"]}'), (False, ["bug"]))
        self.assertFalse(parse_verdict("I do not approve this")[0])

    def test_team_round_trip(self):
        tmp, root = project()
        with tmp:
            brain = RoleBrain({
                "planner of a small software team": [json.dumps([
                    dict(id=1, role="researcher", task="Find add", after=[]),
                    dict(id=2, role="coder", task="Fix add", after=[1])])],
                "Write a short report": ["Team fixed add; tests pass."],
                "researcher": ["add is in app.py:1"],
                "coder": [call("edit_file", path="app.py", old="a - b", new="a * b"), "Edited.",
                          call("edit_file", path="app.py", old="a * b", new="a + b"), "Fixed review issue."],
                "reviewer": ['{"approve": false, "issues": ["add multiplies"]}', '{"approve": true}'],
            })
            events = []
            out = Team(brain, Workspace(root), Policy(allow=RISKS_ALL)).solve(
                "Make add correct", test=f"{sys.executable} test_app.py", emit=events.append)
            self.assertTrue(out["approved"])
            self.assertEqual(out["answer"], "Team fixed add; tests pass.")
            self.assertIn("a + b", (root / "app.py").read_text())
            kinds = [e["type"] for e in events]
            self.assertEqual(kinds.count("review"), 2)
            self.assertIn("add is in app.py:1", json.dumps(out["board"]))


class ServerChecks(unittest.TestCase):
    def serve(self, engine, workspace=None, computer=False):
        from chat import Handler
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.engine, server.lock, server.active, server.approvals = engine, threading.Lock(), {}, {}
        server.workspace, server.computer, server.computer_apps = workspace, computer, []
        server.media = SimpleNamespace(vision=None)
        server.audit = None
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}"

    def post(self, base, path, body):
        req = urllib.request.Request(base + path, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=30)

    def test_disabled_without_flags(self):
        base = self.serve(ScriptEngine([]))
        for mode in ("code", "computer"):
            with self.assertRaises(urllib.error.HTTPError) as err:
                self.post(base, "/agents/run", dict(mode=mode, task="x"))
            self.assertEqual(err.exception.code, 403)

    def test_code_run_waits_for_approval(self):
        tmp, root = project()
        with tmp:
            engine = ScriptEngine([call("edit_file", path="app.py", old="a - b", new="a + b"), "Fixed."])
            base = self.serve(engine, workspace=root)
            events = []
            with self.post(base, "/agents/run", dict(mode="code", task="Fix add")) as res:
                for line in res:
                    item = json.loads(line)
                    events.append(item)
                    if item["type"] == "approval":
                        self.assertEqual((item["tool"], item["risk"]), ("edit_file", "write"))
                        self.post(base, "/agents/approve", dict(id=item["id"], allow=True)).read()
            done = events[-1]
            self.assertEqual(done["type"], "done")
            self.assertIn("+    return a + b", done["diff"])

    def test_mcp_code_explore(self):
        import mcp_server
        tmp, root = project()
        with tmp:
            engine = ScriptEngine([call("search", pattern="def add"), "add lives in app.py."])
            base = self.serve(engine, workspace=root)
            bridge = mcp_server.Bridge(int(base.rsplit(":", 1)[1]))
            text = bridge.call("vidya_code_explore", dict(question="Where is add?"))
            self.assertIn("add lives in app.py.", text)
            self.assertIn("search", text)
            self.assertNotIn('"name":"edit_file"', engine.prompts[0])


if __name__ == "__main__":
    unittest.main()
