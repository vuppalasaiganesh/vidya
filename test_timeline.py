"""Deferred synthetic coverage for timeline fusion, scene state and task recovery."""
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
import torch

from agents import Policy, Tool, run, schema
from multimodal import TimelinePrefix
from workflows import Step, Workflow
from world import Scene, regions, update


class FusionChecks(TestCase):
    def test_joint_gradients_and_budget(self):
        net = TimelinePrefix(32, hidden=32)
        frames = torch.randn(1, 3, 3, 128, 128, requires_grad=True)
        audio = torch.randn(1, 1, 16000, requires_grad=True)
        text = torch.randn(1, 6, 32, requires_grad=True)
        out = net(frames, audio, text, [0, .2, .9])
        self.assertEqual(tuple(out.shape), (1, 12, 32))
        out[..., 0].sum().backward()
        for x in (frames, audio, text):
            self.assertGreater(x.grad.abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            net(frames, audio, text, [0, .3, .2])
        with self.assertRaises(ValueError):
            net(frames, audio, text, [0, .2, 1.5])
        self.assertEqual(net(None, audio, text).size(1), 16)
        self.assertEqual(net(torch.randn(1, 16, 3, 128, 128), None, text).size(1), 64)


class TrackingChecks(TestCase):
    def test_fixed_camera(self):
        empty = np.zeros((128, 128, 3))
        frame = empty.copy()
        frame[32:64, 32:64] = 255
        self.assertEqual(regions(frame, empty), [dict(label="region", box=[.375, .375, .25, .25])])

    def test_restart_occlusion_and_expiry(self):
        obj = dict(label="cup", box=[.3, .5, .1, .1])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"scene.sqlite"
            scene = Scene(path)
            first = scene.observe(1, [obj])
            scene.close()
            scene = Scene(path)
            self.addCleanup(scene.close)
            self.assertTrue(scene.observe(2, [])["tracks"][0]["missing"])
            self.assertEqual(scene.observe(3, [obj])["events"], [dict(id=1, change="returned")])
            with self.assertRaises(RuntimeError):
                scene.commit(first, update(first, 4, []))
            self.assertEqual(scene.observe(10, [obj])["tracks"][0]["id"], 2)
            with self.assertRaises(ValueError):
                scene.observe(9, [])

    def test_one_to_one_assignment(self):
        obj = dict(label="book", box=[.3, .5, .1, .1])
        current = update(update({}, 0, [obj]), .1, [obj, obj])
        self.assertEqual([t["id"] for t in current["tracks"]], [1, 2])


class RecoveryChecks(TestCase):
    def test_uncertain_write_requires_human_resolution(self):
        write = Mock(side_effect=TimeoutError())
        tools = [Tool("change", "", schema(), write, "write")]
        flow = Workflow("demo", [Step("send", tool="change", retries=3)])
        with tempfile.TemporaryDirectory() as tmp:
            opts = dict(policy=Policy(allow=("write",)), checkpoint=Path(tmp)/"resume.json")
            result = flow.run(tools, **opts)
            self.assertFalse(result["ok"])
            self.assertEqual(result["results"]["send"]["status"], "uncertain")
            with self.assertRaises(ValueError):
                flow.run(tools, **opts)
            result = flow.run(tools, reconcile=lambda *_: ("completed", "confirmed"), **opts)
            self.assertTrue(result["ok"])
            with self.assertRaises(ValueError):
                flow.run(tools, inputs={"other": True}, **opts)
            write.assert_called_once()

    def test_failure_blocks_dependents(self):
        first = Mock(side_effect=ValueError("invalid"))
        second = Mock()
        tools = [Tool("a", "", schema(), first), Tool("b", "", schema(), second)]
        flow = Workflow("demo", [Step("a", tool="a", retries=3, continue_on_error=True),
                                 Step("b", tool="b", after=["a"])])
        result = flow.run(tools)
        self.assertFalse(result["ok"])
        self.assertEqual(result["results"]["b"]["status"], "blocked")
        first.assert_called_once()
        second.assert_not_called()

    def test_replan_and_correct_without_actions(self):
        brain = Mock()
        calls = [dict(id=str(i), function=dict(name=name, arguments="{}"))
                 for i, name in enumerate(("lookup", "change"))]
        brain.complete.side_effect = [
            ("1. Look up\n2. Change", [], []), ("", calls, []),
            ("Report missing input", [], []), ("Done", [], []), ("Change skipped", [], [])]
        change = Mock()
        tools = [Tool("lookup", "", schema(), Mock(side_effect=ValueError("absent"))),
                 Tool("change", "", schema(), change, "write")]
        events = []
        result = run(brain, "system", "task", tools, Policy(allow=("read", "write")),
                     steps=4, plan=True, emit=events.append)
        change.assert_not_called()
        self.assertIn("Change skipped", result["answer"])
        self.assertEqual(sum(e["type"] == "replan" for e in events), 1)
        for i in (0, 2, 4):
            self.assertEqual(brain.complete.call_args_list[i].args[1], [])
