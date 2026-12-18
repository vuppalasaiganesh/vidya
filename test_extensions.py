"""Deferred regression cases for the optional extensions."""
import base64
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

import torch

from computer import Controls, DryRunBackend
from continuous import RollingMedia, inline
from deductions import prove, solve
from knowledge import Library
from memory_sync import sync
from sparse_context import Layout, LIMIT


class SparseChecks(TestCase):
    def test_chunk_boundaries_and_eviction(self):
        # Position numbers stand in for both K and V. Compare with a dense reference mask.
        buf = None
        for start, end in [(0, 500), (500, 510), (510, 540), (540, 541), (541, 950)]:
            layout = Layout(start, end, 1024, "cpu", window=12, stride=17)
            if buf is None:
                buf = torch.empty(2, 1, layout.size, 1)
            x = torch.arange(start, end).float().reshape(1, -1, 1)
            keys, _ = layout.write(buf, x, x)
            for i in (start, end-1):
                visible = keys[0,layout.mask[i-start],0].tolist()
                self.assertEqual(sorted(visible), [j for j in range(i+1) if j>i-12 or j%17==0])
        self.assertEqual(Layout(LIMIT-1, LIMIT, LIMIT, "cpu").size, 3072)

    def test_invalid_range(self):
        with self.assertRaises(ValueError):
            Layout(0, 513, LIMIT, "cpu")


class DeductionChecks(TestCase):
    def test_linear(self):
        self.assertIn("x = 2, y = 1", solve("2*x+y=5; x-y=1"))
        self.assertIn("1/3", solve("3*x=1"))
        self.assertIn("Inconsistent", solve("x=1;x=2"))
        self.assertIn("free", solve("a+b=1"))
        for expr in ("x*y=1", "x/0=0", "open(x)=1", "x**2=2"):
            with self.assertRaises(ValueError):
                solve(expr)

    def test_logic(self):
        self.assertIn("Entailed", prove("p; ~p | q |- q"))
        self.assertIn("Counterexample", prove("p | q |- p"))
        self.assertIn("Inconsistent", prove("a; ~a |- b"))
        with self.assertRaises(ValueError):
            prove("call(x) |- x")


class StreamChecks(TestCase):
    def test_timeline(self):
        stream = RollingMedia()
        frames, audio = inline({"pcm":base64.b64encode(bytes(32000)).decode(),
                                "rgb":[base64.b64encode(bytes(128*128*3)).decode()]}, "cpu")
        stream.push(0, frames, audio, [.5])
        stream.push(2, frames, audio, [.25])
        imgs, sound, times = stream.window()
        self.assertEqual(imgs.size(1), 2)
        self.assertEqual(sound.size(-1), 48000)
        self.assertEqual(times, [.5, 2.25])
        with self.assertRaises(ValueError):
            stream.push(1, frames)
        stream.push(20)
        with self.assertRaises(ValueError):
            stream.window()


class SyncChecks(TestCase):
    def test_concurrent_edits(self):
        try:
            from cryptography.fernet import Fernet, InvalidToken
        except ImportError:
            self.skipTest("Optional sync dependency missing")
        with TemporaryDirectory() as folder:
            root = Path(folder)
            shared = root/"shared"
            shared.mkdir()
            cipher = Fernet(Fernet.generate_key())
            a, b = Library(root/"a"), Library(root/"b")
            a.save("memory", "Style", "Concise answers")
            a.save("document", "Private", "Keep local")
            sync(a, shared, "demo", cipher)
            with self.assertRaises(InvalidToken):
                sync(b, shared, "demo", Fernet(Fernet.generate_key()))
            self.assertEqual(sync(b, shared, "demo", cipher)["changed"], 1)
            self.assertEqual(len(b.items()), 1)
            a.save("memory", "Style", "Short")
            b.save("memory", "Style", "Long")
            sync(a, shared, "demo", cipher)
            self.assertEqual(sync(b, shared, "demo", cipher)["conflicts"], ["Style"])
            sync(b, shared, "demo", cipher, keep=["Style"])
            self.assertEqual(sync(a, shared, "demo", cipher)["changed"], 1)
            b.delete(b.items()[0]["id"])
            sync(b, shared, "demo", cipher)
            self.assertEqual(sync(a, shared, "demo", cipher)["conflicts"], ["Style"])
            self.assertEqual(sync(a, shared, "demo", cipher, accept_deletes=True)["changed"], 1)


class AppChecks(TestCase):
    def test_menu_requires_fresh_observation_and_allowed_app(self):
        device = DryRunBackend(app="Notes")
        device.window_titles = Mock()
        device.menu = Mock()
        self.assertEqual(Controls(device).native_tools(), [])
        controls = Controls(device, ["Notes"], pause=0)
        controls.observe()
        controls.invoke_menu("zoom_in")
        device.menu.assert_called_once()
        with self.assertRaises(PermissionError):
            controls.invoke_menu("zoom_in")
