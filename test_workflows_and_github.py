"""Validation tests for workflows.py, github_connector.py, and cli.py (no torch required)."""
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from contextlib import redirect_stdout

from agents import Policy, Tool, schema
import cli
from github_connector import GitHubConnector
from safety import Guard
from workflows import Step, Workflow, render_template

NO_STOP = Path("/nonexistent/STOP")


class WorkflowChecks(unittest.TestCase):
    def test_dag_templates_branching_and_checkpoint_resume(self):
        calls = []
        tools = [
            Tool("fetch", "Fetch value", schema(["key"], key=("string", "Key")),
                 lambda key: (calls.append(("fetch", key)), f"val-{key}")[1], "read"),
            Tool("upper", "Uppercase", schema(["text"], text=("string", "Text")),
                 lambda text: (calls.append(("upper", text)), text.upper())[1], "read"),
        ]
        wf = Workflow("demo", [
            Step("a", tool="fetch", args={"key": "{{inputs.k}}"}),
            Step("b", tool="upper", args={"text": "{{a.output}}"}, after=["a"]),
            Step("skipped", tool="upper", args={"text": "nope"}, after=["b"], when="{{inputs.run_extra}}"),
        ])
        ckpt = Path(tempfile.mkdtemp()) / "ckpt.json"
        out1 = wf.run(tools, policy=Policy(allow=("read",)), inputs={"k": "42", "run_extra": ""}, checkpoint=ckpt)
        self.assertTrue(out1["ok"])
        self.assertEqual(out1["results"]["b"]["output"], "VAL-42")
        self.assertEqual(out1["results"]["skipped"]["status"], "skipped")
        self.assertEqual(len(calls), 2)

        # Resume from checkpoint: completed steps are NOT re-executed.
        out2 = wf.run(tools, policy=Policy(allow=("read",)), inputs={"k": "42", "run_extra": ""}, checkpoint=ckpt)
        self.assertTrue(out2["ok"])
        self.assertEqual(len(calls), 2)

    def test_template_rendering(self):
        self.assertEqual(render_template("hi {{a.x}}", {"a": {"x": "vidya"}}), "hi vidya")


class GitHubConnectorChecks(unittest.TestCase):
    def setUp(self):
        class MockGH(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _json(self, code, obj):
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(obj).encode())

            def do_GET(self):
                if self.path == "/user":
                    return self._json(200, {"login": "tester"})
                if self.path == "/repos/org/vidya":
                    return self._json(200, {"full_name": "org/vidya", "private": False, "default_branch": "main",
                                            "language": "Python", "stargazers_count": 5, "open_issues_count": 1,
                                            "description": "Local AI", "html_url": "https://github.com/org/vidya"})
                if self.path.startswith("/repos/org/vidya/contents/README.md"):
                    b64 = base64.b64encode(b"# Vidya\nHello").decode()
                    return self._json(200, {"encoding": "base64", "content": b64})
                return self._json(404, {"message": "Not Found"})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                if self.path == "/repos/org/vidya/issues":
                    return self._json(201, {"number": 7, "html_url": "https://github.com/org/vidya/issues/7",
                                            "title": body["title"]})
                return self._json(404, {"message": "Not Found"})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), MockGH)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.gh = GitHubConnector(token="gh_test_token", api_base=f"http://127.0.0.1:{self.server.server_port}",
                                  default_owner="org")

    def test_read_and_send_guards(self):
        self.assertTrue(self.gh.health()["ok"])
        self.assertIn('"full_name": "org/vidya"', self.gh.get_repo("vidya"))
        self.assertIn("# Vidya", self.gh.read_file("vidya", "README.md"))
        by = {t.name: t for t in self.gh.tools()}
        self.assertEqual(by["github_read_file"].risk, "read")
        self.assertTrue(by["github_read_file"].untrusted)
        self.assertEqual(by["github_create_issue"].risk, "send")

        g = Guard(stop_file=NO_STOP, allow=("read",), ask=lambda *a: False)
        ok, _ = g.permit(by["github_create_issue"], {"repo": "org/vidya", "title": "Bug"})
        self.assertFalse(ok)
        self.assertIn("#7", self.gh.create_issue("vidya", "Bug", "Details"))


class CliChecks(unittest.TestCase):
    def test_doctor_and_docs_cli(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.main(["doctor"])
        self.assertEqual(code, 0)
        report = json.loads(buf.getvalue())
        self.assertIn("python", report)
        self.assertIn("ffmpeg", report)

        tmp = Path(tempfile.mkdtemp())
        note = tmp / "hello.md"
        note.write_text("# Hi\nVidya CLI works.")
        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            code2 = cli.main(["docs", "read", str(note)])
        self.assertEqual(code2, 0)
        self.assertIn("Vidya CLI works.", buf2.getvalue())


if __name__ == "__main__":
    unittest.main()
