"""Deferred checks with temporary workspaces, mock commands and a fake desktop."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from agents import Policy
from coding import CodingAgent, Workspace
from computer import Controls, DryRunBackend
from team import Team, batches, parse_verdict


class TaskChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ws = Workspace(self.root)

    def test_impact(self):
        for path, text in {"lib/core.py": "from . import api", "lib/api.py": "from .core import f",
                           "tests/test_api.py": "import lib.api", "js/tool.ts": "export const x=1",
                           "js/tool.spec.ts": "import { x } from './tool' "}.items():
            file = self.root/path
            file.parent.mkdir(exist_ok=True)
            file.write_text(text)
        self.assertIn("tests/test_api.py", self.ws.change_impact("lib/core.py"))
        self.assertNotIn("tests/test_api.py", self.ws.change_impact("lib/core.py", depth=1))
        self.assertIn("tool.spec.ts", self.ws.change_impact("js/tool.ts"))

    def test_last_repair_rechecked(self):
        self.ws.run_command = Mock(side_effect=["exit code 1\nfailed", "exit code 0\nOK"])
        result = dict(answer="Edited", messages=[], stopped="answered", steps=1)
        with patch("coding.run", return_value=result):
            out = CodingAgent(None, self.ws, Policy(allow=("read","exec"))).solve(
                "fix", test="pytest", repairs=1)
        self.assertEqual(self.ws.run_command.call_count, 2)
        self.assertEqual(out["check"], "exit code 0\nOK")

    def test_control_refresh(self):
        device = DryRunBackend()
        controls = Controls(device, apps=["Notes", "Mail"], pause=0)
        self.assertIn("New Note", controls.wait_for_control("New Note", 0))
        device.elements[0]["x"] += 10
        with self.assertRaises(PermissionError):
            controls.click(element=1)
        controls.observe()
        device.app = "Mail"
        with self.assertRaises(PermissionError):
            controls.type_text("example")
        self.assertEqual(device.actions, [])

    def test_no_parallel_writes(self):
        roles = ["researcher","reviewer","coder","tester","researcher"]
        brains = {role: object() for role in roles}
        groups = list(batches([dict(role=r) for r in roles], brains.get))
        self.assertEqual([len(group) for group in groups], [2,1,1,1])
        self.assertFalse(parse_verdict("This is disapproved")[0])

    def test_required_check_gate(self):
        self.ws.run_command = Mock(return_value="exit code 1\nfailed")
        team = Team(None, self.ws, Policy(allow=("read","exec")))
        scripted = dict(steps=1, answer='{"approve":true}', stopped="answered")
        with patch("team.run", return_value=scripted):
            result = team.solve("edit", test="pytest", rounds=1)
        self.assertFalse(result["approved"])
        self.assertEqual(result["stopped"], "review_open")
        self.assertFalse(result["checks"][0]["passed"])
