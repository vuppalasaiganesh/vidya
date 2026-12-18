"""Deferred coverage for phased editing, spatial relations and packed decoding."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from corpus import CONFIGS
from export import pack
from inference import Engine
from missions import DurableWorkspace, journal, run_phases
from safety import Guard
from speculation import Lookup
from world import update


class MissionChecks(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/"workspace"
        self.root.mkdir()
        self.file = self.root/"file.txt"
        self.file.write_bytes(b"before\r\n")
        self.path = Path(tmp.name)/"journal.sqlite"

    def test_restart_and_restore(self):
        with journal(self.root, self.path) as db:
            ws = DurableWorkspace(self.root, db)
            ws.write_file("file.txt", "first")
            ws.edit_file("file.txt", "first", "second")
            ws.write_file("created.txt", "new")
            self.assertFalse({"run_command","undo"} & {t.name for t in ws.tools()})
        with journal(self.root, self.path) as db:
            ws = DurableWorkspace(self.root, db)
            ws.rollback()
            self.assertEqual(self.file.read_bytes(), b"before\r\n")
            self.assertFalse((self.root/"created.txt").exists())

    def test_preserve_external_edit(self):
        with journal(self.root, self.path) as db:
            ws = DurableWorkspace(self.root, db)
            ws.write_file("file.txt", "first")
            ws.write_file("new.txt", "second")
            self.file.write_text("other edit")
            with self.assertRaises(ValueError):
                ws.rollback()
            self.assertEqual(self.file.read_text(), "other edit")
            self.assertTrue((self.root/"new.txt").exists())

    def test_phases(self):
        goals = ["Inspect", "Summarize"]
        policy = Guard(stop_file=self.root/"STOP")
        ok = dict(answer="ok", stopped="answered", stats={})
        with journal(self.root, self.path) as db, patch("missions.CodingAgent.solve") as solve:
            ws = DurableWorkspace(self.root, db)
            solve.side_effect = [ok, dict(answer="", stopped="step_limit", stats={}), ok]
            self.assertEqual(run_phases(ws, None, goals, policy), "review")
            with self.assertRaises(ValueError):
                run_phases(ws, None, goals, policy)
            self.assertEqual(run_phases(ws, None, goals, policy, retry=True), "reported")
            self.assertEqual(run_phases(ws, None, goals, policy), "reported")
            self.assertEqual(solve.call_count, 3)
            with self.assertRaises(ValueError):
                run_phases(ws, None, ["Other"], policy)


class SpatialChecks(TestCase):
    def test_projection_and_motion(self):
        camera = dict(cx=.5, cy=.5, fx=1, fy=1)
        def objects(x):
            return [dict(label="cup", box=[x,.5,.1,.1], depth_m=2),
                    dict(label="book", box=[.5,.5,.1,.1], depth_m=2)]
        state = update({}, 1, objects(.25), camera)
        self.assertEqual(state["relations"][0]["meters"], .5)
        state = update(state, 2, objects(.35), camera)
        self.assertIn("approaching in image", state["relations"][0]["relations"])
        self.assertNotIn("meters", update({}, 1, objects(.25))["relations"][0])
        self.assertEqual(update(state, 3, [])["relations"], [])


class ScalingChecks(TestCase):
    def test_shapes(self):
        for base in ("13b", "31b"):
            for suffix in ("", "-long", "-moe", "-adaptive", "-adaptive-long"):
                c = CONFIGS[base+suffix]
                self.assertLess(abs(c.parameters()/1e9-int(base[:-1])), 1)
                self.assertEqual(c.width % c.heads, 0)
                self.assertEqual(c.heads % c.kv_heads, 0)
                self.assertEqual(c.hidden % 64, 0)

    def test_export_tiles(self):
        weight = torch.randn(19,128)
        for mode in ("int4","int8"):
            tiled = pack(weight, mode, tile_elements=192)
            original = pack(weight, mode)
            for key in original:
                self.assertTrue(torch.equal(tiled[key], original[key]))

    def test_rejection(self):
        lookup = Lookup([1,2,3,4,5,6,1,2], 4)
        self.assertEqual(lookup.append(3, 3), [4,5,6])
        self.assertEqual(lookup.verify([4,5,6], [4,9,1,3]), [4,9])
        self.assertEqual(lookup.accepted, 1)

    def test_greedy_parity(self):
        # A synthetic target with repeated prefixes and a deliberate mismatch.
        prompt = [1,2,3,4,5,6,1,2]
        values = [3,4,8,1,2,3,4,5,6,0]
        def decode(width):
            engine = Engine.__new__(Engine)
            engine.speculate = width
            engine.cfg = SimpleNamespace(context=32)
            engine.eos = 0
            engine.tok = SimpleNamespace(decode=lambda ids: "".join(map(str,ids)))
            def forward(ids, cache, start, capacity, project_logits=True, all_logits=False):
                self.assertLessEqual(start+len(ids), capacity)
                rows = [torch.eye(10)[values[max(0,i+1-len(prompt))]] for i in range(start,start+len(ids))]
                return torch.stack(rows) if all_logits else rows[-1]
            engine.forward = forward
            stats = {}
            output = list(engine.generate(prompt, len(values), 0, Event(), decode_stats=stats))
            return output, stats
        normal, _ = decode(0)
        speculative, stats = decode(4)
        self.assertEqual(speculative, normal)
        self.assertGreater(stats["accepted"], 0)
