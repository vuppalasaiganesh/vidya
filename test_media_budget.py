"""Deferred offline unit tests for media_budget.py and Senses GPU memory management.

All checks mock CUDA memory snapshots and clocks so they run without a physical
NVIDIA GPU or downloaded media weights.
"""
from io import BytesIO
import json
from pathlib import Path
import shutil
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from media_budget import (
    GIB,
    MIB,
    MediaBudgetManager,
    MediaBusyError,
    clamp_dimensions,
    estimate_vidya_8b_bytes,
    probe_gpu_memory,
)
from senses import LocalVideoGen, Senses


def _make_textured_png(width=128, height=128):
    y, x = np.mgrid[0:height, 0:width]
    checker = (((x // 8) + (y // 8)) % 2) * 80
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :, 0] = np.clip(60 + checker + (x * 40 // max(1, width)), 0, 255)
    arr[:, :, 1] = np.clip(110 + (80 - checker) + (y * 40 // max(1, height)), 0, 255)
    arr[:, :, 2] = np.clip(150 + checker // 2, 0, 255)
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


class Vidya8BFootprintAndProbeChecks(unittest.TestCase):
    def test_vidya_8b_footprint_estimates(self):
        int4_4k = estimate_vidya_8b_bytes("int4", context_tokens=4096, resident=True)
        int4_8k = estimate_vidya_8b_bytes("int4", context_tokens=8192, resident=True)
        int8_4k = estimate_vidya_8b_bytes("int8", context_tokens=4096, resident=True)
        fp16_4k = estimate_vidya_8b_bytes("fp16", context_tokens=4096, resident=True)
        cpu_only = estimate_vidya_8b_bytes("int4", context_tokens=4096, resident=False)

        self.assertGreater(int4_4k, int(5.0 * GIB))
        self.assertLess(int4_4k, int(5.8 * GIB))
        self.assertGreater(int4_8k, int4_4k)
        self.assertGreater(int8_4k, int(8.5 * GIB))
        self.assertGreater(fp16_4k, int(16.0 * GIB))
        self.assertEqual(cpu_only, 0)
        with self.assertRaises(ValueError):
            estimate_vidya_8b_bytes("int2")

    def test_probe_8gb_and_12gb_laptop_gpus_with_reclaimable_pool(self):
        # 8 GB RTX laptop GPU with Vidya 8B INT4 already loaded on CUDA
        snap_8 = probe_gpu_memory(
            probe_fn=lambda: dict(
                backend="cuda",
                device_name="NVIDIA GeForce RTX 4060 Laptop GPU",
                total_bytes=8192 * MIB,
                free_bytes=2300 * MIB,
                allocated_bytes=5200 * MIB,
                reserved_bytes=5600 * MIB,
            )
        )
        self.assertEqual(snap_8["backend"], "cuda")
        self.assertEqual(snap_8["reclaimable_cache_bytes"], 400 * MIB)
        self.assertEqual(snap_8["reserve_bytes"], 640 * MIB)
        # 2300 + 400 - 640 = 2060 MiB usable -> ultra_low tier
        self.assertEqual(snap_8["usable_mib"], 2060)
        self.assertEqual(snap_8["tier"], "ultra_low")

        # 12 GB RTX laptop GPU with Vidya 8B INT4 already loaded on CUDA
        snap_12 = probe_gpu_memory(
            probe_fn=lambda: dict(
                backend="cuda",
                device_name="NVIDIA GeForce RTX 4080 Laptop GPU",
                total_bytes=12288 * MIB,
                free_bytes=6400 * MIB,
                allocated_bytes=5200 * MIB,
                reserved_bytes=5500 * MIB,
            )
        )
        self.assertEqual(snap_12["reserve_bytes"], 768 * MIB)
        # 6400 + 300 - 768 = 5932 MiB usable -> 12gb tier
        self.assertEqual(snap_12["usable_mib"], 5932)
        self.assertEqual(snap_12["tier"], "12gb")

    def test_simulated_offline_laptop_profiles(self):
        sim_8 = probe_gpu_memory(profile="8gb")
        sim_8_cpu_llm = probe_gpu_memory(profile="8gb", vidya_resident=False)
        sim_12 = probe_gpu_memory(profile="12gb")

        self.assertEqual(sim_8["backend"], "simulated")
        self.assertEqual(sim_8["tier"], "ultra_low")
        self.assertGreater(sim_8_cpu_llm["usable_mib"], 7000)
        self.assertEqual(sim_8_cpu_llm["tier"], "8gb")
        self.assertEqual(sim_12["tier"], "12gb")
        self.assertGreater(sim_12["usable_mib"], 5500)


class OverlapPreventionChecks(unittest.TestCase):
    def test_reject_overlapping_heavy_jobs_across_threads(self):
        mgr = MediaBudgetManager(profile="8gb", on_busy="reject", cache_clear_fn=lambda: None)
        entered = threading.Event()
        release = threading.Event()
        errors = []

        def holder():
            with mgr.heavy_job("video"):
                entered.set()
                release.wait(timeout=2.0)

        t = threading.Thread(target=holder)
        t.start()
        self.assertTrue(entered.wait(timeout=2.0))
        try:
            with self.assertRaises(MediaBusyError):
                with mgr.heavy_job("image"):
                    pass
            self.assertEqual(mgr.active_job["kind"], "video")
        finally:
            release.set()
            t.join(timeout=2.0)
        self.assertIsNone(mgr.active_job)
        self.assertEqual(mgr.max_concurrent_seen, 1)
        self.assertEqual(errors, [])

    def test_wait_mode_serializes_jobs_and_times_out_when_blocked(self):
        mgr = MediaBudgetManager(profile="12gb", on_busy="wait", busy_timeout=2.0, cache_clear_fn=lambda: None)
        order = []
        entered = threading.Event()
        release = threading.Event()

        def first():
            with mgr.heavy_job("image"):
                order.append("first_start")
                entered.set()
                release.wait(timeout=2.0)
                order.append("first_end")

        def second():
            entered.wait(timeout=2.0)
            with mgr.heavy_job("video"):
                order.append("second_start")
                order.append("second_end")

        t1 = threading.Thread(target=first)
        t2 = threading.Thread(target=second)
        t1.start()
        t2.start()
        self.assertTrue(entered.wait(timeout=2.0))
        # Explicit short timeout from a third caller should raise MediaBusyError
        with self.assertRaises(MediaBusyError):
            with mgr.heavy_job("vision", blocking=True, timeout=0.05):
                pass
        release.set()
        t1.join(timeout=2.0)
        t2.join(timeout=2.0)
        self.assertEqual(order, ["first_start", "first_end", "second_start", "second_end"])
        self.assertEqual(mgr.max_concurrent_seen, 1)

    def test_same_thread_reentrancy_for_nested_media_steps(self):
        mgr = MediaBudgetManager(profile="8gb", on_busy="reject", cache_clear_fn=lambda: None)
        with mgr.heavy_job("video"):
            with mgr.heavy_job("image"):
                self.assertEqual(mgr.active_job["depth"], 2)
        self.assertIsNone(mgr.active_job)


class IdleReleaseAndLruEvictionChecks(unittest.TestCase):
    def test_idle_ttl_release_unloads_only_stale_models(self):
        now = [100.0]
        cleared = []
        loaded = dict(tts=True, vision=True, image=True)

        mgr = MediaBudgetManager(
            profile="12gb",
            idle_timeout=60.0,
            clock=lambda: now[0],
            cache_clear_fn=lambda: cleared.append(True),
        )
        for name in ("tts", "vision", "image"):
            mgr.register_model(
                name,
                is_loaded=lambda n=name: loaded[n],
                unload=lambda n=name: loaded.__setitem__(n, False),
                estimated_mib=500,
            )

        now[0] = 140.0
        mgr.touch_model("image")
        now[0] = 165.0  # tts & vision idle 65s >= 60s; image idle 25s < 60s
        released = mgr.release_idle()
        self.assertEqual(set(released), {"tts", "vision"})
        self.assertTrue(loaded["image"])
        self.assertFalse(loaded["tts"])
        self.assertFalse(loaded["vision"])
        self.assertTrue(cleared)

    def test_pre_job_lru_eviction_and_ultra_low_eager_unload(self):
        now = [10.0]
        loaded = dict(tts=True, vision=True, image=True, video=False)
        eviction_order = []

        mgr = MediaBudgetManager(
            profile="8gb",
            vidya_resident=True,
            idle_timeout=300.0,
            clock=lambda: now[0],
            cache_clear_fn=lambda: None,
        )
        for name, est in (("tts", 320), ("vision", 950), ("image", 2400), ("video", 5600)):
            def _unload(n=name):
                loaded[n] = False
                eviction_order.append(n)
            mgr.register_model(name, is_loaded=lambda n=name: loaded[n], unload=_unload, estimated_mib=est)

        now[0] = 15.0
        mgr.touch_model("vision")
        now[0] = 20.0
        mgr.touch_model("image")
        # tts is oldest (10.0), then vision (15.0), then image (20.0).
        with mgr.heavy_job("video"):
            loaded["video"] = True
            self.assertEqual(eviction_order[:3], ["tts", "vision", "image"])
        # ultra_low tier eagerly unloads heavy video pipeline after the job finishes.
        self.assertFalse(loaded["video"])


class LowMemorySettingsAndSensesChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_clamp_dimensions_preserves_aspect_and_alignment(self):
        self.assertEqual(clamp_dimensions(768, 512, 640, 384), (576, 384))
        self.assertEqual(clamp_dimensions(1024, 1024, 512, 512), (512, 512))
        self.assertEqual(clamp_dimensions(256, 128, 512, 320), (256, 128))
        # Enforce min_size=256 floor for Stable Diffusion Artist
        w, h = clamp_dimensions(1024, 256, 512, 512, min_size=256)
        self.assertGreaterEqual(h, 256)
        self.assertEqual((w % 8, h % 8), (0, 0))

    def test_senses_draw_clamps_for_8gb_recovers_oom_and_keeps_safety(self):
        seen_calls = []

        class OomOncePainter:
            def __init__(self):
                self.pipe = object()

            def render(self, prompt, width=768, height=768, seed=None, negative_prompt=None):
                seen_calls.append((width, height))
                if len(seen_calls) == 1:
                    raise RuntimeError("CUDA out of memory. Tried to allocate 1.20 GiB")
                return _make_textured_png(width, height)

        fake_media = SimpleNamespace(
            vision="local",
            model=object(),
            processor=object(),
            describe=lambda *a, **k: (_ for _ in ()).throw(AssertionError("VLM should be skipped on 8 GB")),
        )
        budget = MediaBudgetManager(profile="8gb", vidya_resident=True, cache_clear_fn=lambda: None)
        painter = OomOncePainter()
        s = Senses([self.tmp], media=fake_media, painter=painter, out=self.tmp / "out", budget=budget)

        # Safety checks still block raw & misspelled prohibited prompts BEFORE touching painter
        self.assertIn("Refused", s.draw("deepfake of a celebrity"))
        self.assertIn("Refused", s.draw("make a deepfke of a teen"))
        self.assertEqual(seen_calls, [])

        # Path sandbox remains intact
        outside = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, outside, True)
        secret = outside / "secret.png"
        secret.write_bytes(b"x")
        with self.assertRaises(ValueError):
            s.path(secret)

        # 1024x1024 request on 8 GB laptop GPU clamps to 512x512, skips VLM, recovers from OOM
        res = s.draw("a sunrise over alpine mountains", width=1024, height=1024, seed=7)
        self.assertTrue(res.startswith("Saved image to "))
        self.assertEqual(seen_calls, [(512, 512), (512, 512)])
        self.assertEqual(budget.oom_events, 1)
        self.assertTrue(s.last_report["budget"]["oom_recovered"])
        self.assertTrue(s.last_report["budget"]["skip_vlm_critique"])
        # Idle vision companion was evicted and heavy painter eagerly unloaded on ultra_low tier
        self.assertIsNone(fake_media.model)
        self.assertIsNone(painter.pipe)

    def test_senses_video_8gb_storyboard_fallback_and_12gb_clamping(self):
        # 1. 8 GB budget with Vidya 8B resident -> prefer_storyboard when painter + ffmpeg exist
        vg_called = []

        class NeverCalledVideoGen:
            pipe = None
            def render_to_file(self, *a, **k):
                vg_called.append(True)

        drawn = []

        class StubPainter:
            def render(self, prompt, width=768, height=512, seed=None, negative_prompt=None):
                drawn.append((width, height))
                return _make_textured_png(width, height)

        b8 = MediaBudgetManager(profile="8gb", vidya_resident=True, cache_clear_fn=lambda: None)
        s8 = Senses([self.tmp], painter=StubPainter(), video_gen=NeverCalledVideoGen(),
                    out=self.tmp / "out8", budget=b8)
        self.assertIn("Refused", s8.generate_video("deepfake video of someone", seconds=4))
        with patch("senses.shutil.which", return_value="/usr/bin/ffmpeg"), \
             patch("senses._h264_encoder_args", return_value=["-c:v", "libx264"]), \
             patch("senses.subprocess.run", side_effect=lambda cmd, **kw: Path(cmd[-1]).write_bytes(b"MP4")):
            res8 = s8.generate_video("a fox crossing snow", seconds=8, fps=16, width=1024, height=576)
        self.assertTrue(res8.startswith("Saved generated video to "))
        self.assertEqual(vg_called, [])
        self.assertTrue(s8.last_report["budget"]["prefer_storyboard"])
        self.assertTrue(all(w <= 512 and h <= 320 for w, h in drawn))

        # 2. 12 GB budget -> clamps video diffusion to <= 640x384, <= 12 fps, keeps full 12s story
        b12 = MediaBudgetManager(profile="12gb", vidya_resident=True, cache_clear_fn=lambda: None)
        vg12 = LocalVideoGen(self.tmp / "wan", device="cpu")
        captured = []

        def fake_story(story, out_file, fps=16, image=None, width=768, height=512, audio_file=None, steps=None):
            captured.append(dict(seconds=story["seconds"], fps=fps, width=width, height=height, steps=steps,
                                 offload=vg12.offload))
            Path(out_file).write_bytes(b"MP4")
            return Path(out_file)

        s12 = Senses([self.tmp], video_gen=vg12, out=self.tmp / "out12", budget=b12)
        with patch.object(vg12, "render_story", side_effect=fake_story):
            res12 = s12.generate_video("a fox in snow then crossing a stream finally resting",
                                       seconds=12, fps=24, width=1024, height=576)
        self.assertTrue(res12.startswith("Saved generated video to "))
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0]["seconds"], 12)
        self.assertLessEqual(captured[0]["width"], 640)
        self.assertLessEqual(captured[0]["height"], 384)
        self.assertLessEqual(captured[0]["fps"], 12)
        self.assertEqual(captured[0]["offload"], "model")
        status = json.loads(s12.memory_status())
        self.assertEqual(status["memory"]["tier"], "12gb")


if __name__ == "__main__":
    unittest.main()
