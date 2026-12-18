"""Tests for audio & video generation efficiency upgrades (offline & CI-safe)."""
from io import BytesIO
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
import wave

import numpy as np
from PIL import Image
import torch

from agents import Policy
from inference import prompt_ids
from model import Config, Mixture, Vidya
import multimodal
import senses
from senses import (
    LocalVideoGen,
    Senses,
    _align_video_frames,
    _audio_duration_seconds,
    _frame_to_rgb24,
    _kokoro_lang,
    _prepare_waveform,
    encode_frames_mp4,
)
from test_workflows import ByteTokenizer
from voice import VoiceAgent


def _write_wav(path, audio, rate=24000):
    arr = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm = (arr * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())


class AudioGenerationEfficiencyChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.media = self.tmp / "media"
        self.out = self.tmp / "out"
        self.media.mkdir()

    def test_kokoro_pipeline_cached_lru_speech_cache_and_silence_trim(self):
        created = []
        synth_calls = []

        class FakeKPipeline:
            def __init__(self, lang_code="a"):
                self.lang_code = lang_code
                created.append(lang_code)

            def __call__(self, text, voice=None, speed=1.0):
                synth_calls.append((self.lang_code, text, voice, speed))
                # Pad 0.5s dead silence on both ends around a 0.2s tone.
                tone = np.sin(np.linspace(0, 20 * np.pi, 4800, dtype=np.float32)) * 0.25
                padded = np.concatenate([np.zeros(12000, dtype=np.float32), tone, np.zeros(12000, dtype=np.float32)])
                yield ("g", "p", padded)

        subtypes = []
        def fake_sf_write(path, data, rate, subtype=None):
            subtypes.append(subtype)
            _write_wav(path, data, rate)

        fake_kokoro = SimpleNamespace(KPipeline=FakeKPipeline)
        fake_sf = SimpleNamespace(write=fake_sf_write)
        s = Senses([self.media], out=self.out)
        with patch.dict(sys.modules, {"kokoro": fake_kokoro, "soundfile": fake_sf}):
            r1 = s.speak("Hello Vidya", voice="af_heart")
            r2 = s.speak("Another line", voice="am_adam")
            r3 = s.speak("Hello Vidya", voice="af_heart")  # exact LRU cache hit
            r4 = s.speak("Bonjour", voice="ff_siwis")  # French voice -> lang_code "f"

        self.assertEqual(created, ["a", "f"])
        self.assertEqual(len(synth_calls), 3)  # r3 hit _speech_cache
        self.assertEqual(subtypes, ["PCM_16", "PCM_16", "PCM_16"])
        p1 = Path(r1.removeprefix("Saved speech to "))
        p3 = Path(r3.removeprefix("Saved speech to "))
        self.assertNotEqual(p1, p3)
        self.assertEqual(p1.read_bytes(), p3.read_bytes())
        # Trimmed audio is much shorter than original 1.2s (0.2s tone + 0.08s pad ~ 0.28s).
        dur = _audio_duration_seconds(p1)
        self.assertGreater(dur, 0.2)
        self.assertLess(dur, 0.5)
        self.assertEqual(_kokoro_lang("bf_emma"), "b")
        self.assertEqual(_kokoro_lang("unknown"), "a")
        s.unload_models()
        self.assertEqual(s._tts_pipelines, {})

    def test_prepare_waveform_rejects_silent_and_normalizes(self):
        with self.assertRaises(ValueError):
            _prepare_waveform(np.zeros(100, dtype=np.float32))
        wave_in = np.concatenate([np.zeros(5000), np.full(1000, 0.2), np.zeros(5000)])
        out = _prepare_waveform(wave_in, sample_rate=24000, pad_ms=20)
        self.assertAlmostEqual(float(np.max(np.abs(out))), 0.4, places=3)
        self.assertLess(len(out), 3000)

    def test_speak_stream_and_voice_agent_overlapped_pipeline(self):
        class FakeKPipeline:
            def __init__(self, lang_code="a"):
                pass

            def __call__(self, text, voice=None, speed=1.0):
                for idx in range(3):
                    yield (f"g{idx}", f"p{idx}", np.full(1200, 0.3, dtype=np.float32))

        s = Senses([self.media], out=self.out)
        with patch.dict(sys.modules, {"kokoro": SimpleNamespace(KPipeline=FakeKPipeline)}):
            chunks = list(s.speak_stream("One. Two. Three."))
        self.assertEqual(len(chunks), 3)
        self.assertTrue(all(rate == 24000 and len(arr) > 0 for rate, arr in chunks))

        # VoiceAgent play=True pipelines multi-sentence replies and honors cancel_event.
        synthesized, played = [], []
        def fake_speak(text, voice=None, play=False):
            synthesized.append((text, play))
            f = self.out / f"chunk-{len(synthesized)}.wav"
            _write_wav(f, np.full(800, 0.2, dtype=np.float32))
            return f"Saved speech to {f}"

        va = VoiceAgent(None, [], Policy(allow=("read",)), s, play=True)
        with patch.object(s, "speak", side_effect=fake_speak), \
             patch("voice._play_audio", side_effect=lambda p: played.append(p.name) or True):
            res = va.speak_reply("First sentence. Second sentence! Third sentence?")
        self.assertTrue(res.startswith("Saved speech to "))
        self.assertEqual([t for t, _ in synthesized], ["First sentence.", "Second sentence!", "Third sentence?"])
        self.assertTrue(all(p is False for _, p in synthesized))
        self.assertEqual(len(played), 3)


class VideoGenerationEfficiencyChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.media = self.tmp / "media"
        self.out = self.tmp / "out"
        self.media.mkdir()

    def test_align_video_frames_and_local_video_gen_memory_opts(self):
        class WanPipeline:
            pass
        class PlainPipeline:
            pass

        self.assertEqual(_align_video_frames(64, WanPipeline()), 65)
        self.assertEqual(_align_video_frames(48, WanPipeline()), 49)
        self.assertEqual(_align_video_frames(16, WanPipeline()), 17)
        self.assertEqual(_align_video_frames(64, PlainPipeline()), 64)

        called = []
        received_kwargs = {}
        class FakeWanPipeline:
            def enable_vae_tiling(self):
                called.append("vae_tiling")
            def enable_vae_slicing(self):
                called.append("vae_slicing")
            def enable_attention_slicing(self, mode):
                called.append(("attn_slicing", mode))
            def to(self, dev):
                called.append(("to", dev.type))
                return self
            def __call__(self, **kw):
                received_kwargs.update(kw)
                frame = np.zeros((64, 64, 3), dtype=np.uint8)
                return SimpleNamespace(frames=[[frame] * 4])

        buf = BytesIO()
        Image.new("RGB", (1200, 900), (10, 20, 30)).save(buf, format="PNG")
        fake_diffusers = SimpleNamespace(
            DiffusionPipeline=SimpleNamespace(from_pretrained=lambda *a, **k: FakeWanPipeline())
        )
        vg = LocalVideoGen(self.tmp / "wan", device="cpu", steps=12)
        out_mp4 = self.out / "out.mp4"
        self.out.mkdir(parents=True, exist_ok=True)
        with patch.dict(sys.modules, {"diffusers": fake_diffusers}), \
             patch("senses.encode_frames_mp4", side_effect=lambda frames, out, fps, audio_file=None: Path(out).write_bytes(b"MP4") or Path(out)):
            vg.render_to_file("A river", out_mp4, seconds=2, fps=16, image=buf.getvalue(),
                              width=256, height=128, seed=7)
        self.assertIn("vae_tiling", called)
        self.assertIn("vae_slicing", called)
        self.assertEqual(received_kwargs["num_frames"], 33)  # aligned 4k+1 for Wan
        self.assertEqual(received_kwargs["num_inference_steps"], 12)
        self.assertEqual(received_kwargs["image"].size, (256, 128))  # pre-resized from 1200x900
        vg.unload()
        self.assertIsNone(vg.pipe)

    def test_encode_frames_mp4_single_pass_pipe_mocked(self):
        frames = [Image.new("RGB", (64, 48), (i * 20, 10, 10)) for i in range(4)]
        written = bytearray()
        fake_proc = MagicMock()
        fake_proc.stdin = MagicMock()
        fake_proc.stdin.write.side_effect = lambda b: written.extend(b)
        fake_proc.stderr = BytesIO(b"")
        fake_proc.returncode = 0
        cmds = []
        def fake_popen(cmd, **kw):
            cmds.append(cmd)
            return fake_proc

        audio = self.tmp / "narr.wav"
        _write_wav(audio, np.full(2400, 0.2, dtype=np.float32))
        with patch("senses.shutil.which", return_value="/usr/bin/ffmpeg"), \
             patch("senses._h264_encoder_args", return_value=["-c:v", "libx264", "-preset", "veryfast"]), \
             patch("senses.subprocess.Popen", side_effect=fake_popen):
            encode_frames_mp4(frames, self.tmp / "vid.mp4", fps=16, audio_file=audio)
        self.assertEqual(len(written), 4 * 64 * 48 * 3)
        self.assertIn("pipe:0", cmds[0])
        self.assertIn(str(audio), cmds[0])
        self.assertIn("+faststart", cmds[0])

    @unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
    def test_encode_frames_mp4_and_storyboard_real_ffmpeg(self):
        self.out.mkdir(parents=True, exist_ok=True)
        # 1. Single-pass rawvideo + WAV narration mux via real ffmpeg
        frames = [np.full((64, 128, 3), i * 15, dtype=np.uint8) for i in range(16)]
        audio = self.tmp / "voice.wav"
        _write_wav(audio, np.sin(np.linspace(0, 40 * np.pi, 24000, dtype=np.float32)) * 0.2, rate=24000)
        mp4 = self.out / "pipe.mp4"
        encode_frames_mp4(frames, mp4, fps=16, audio_file=audio)
        self.assertTrue(mp4.exists() and mp4.stat().st_size > 500)

        # 2. Storyboard single-image + multi-image without -loop 1, auto-extending for narration & cleaning temp wav
        img1 = self.media / "s1.png"
        img2 = self.media / "s2.png"
        Image.new("RGB", (256, 128), (30, 80, 140)).save(img1)
        Image.new("RGB", (256, 128), (140, 60, 40)).save(img2)
        s = Senses([self.media], out=self.out)
        long_wav = self.out / "speech-temp.wav"
        _write_wav(long_wav, np.sin(np.linspace(0, 50 * np.pi, 24000 * 3, dtype=np.float32)) * 0.2, rate=24000)

        with patch.object(s, "speak", return_value=f"Saved speech to {long_wav}"):
            res = s.generate_video("Two scenes", seconds=1, fps=12, image_paths=[str(img1), str(img2)],
                                   narration="Three seconds of narration.", width=256, height=128)
        out_vid = Path(res.removeprefix("Saved generated video to "))
        self.assertTrue(out_vid.exists() and out_vid.stat().st_size > 1000)
        self.assertFalse(long_wav.exists())  # temporary narration file cleaned up
        self.assertGreaterEqual(s._probe_duration(out_vid), 2.5)  # auto-extended from 1s to ~3s

    def test_storyboard_command_omits_loop_and_single_pass_frames_and_dedupe(self):
        img = self.media / "frame.png"
        Image.new("RGB", (256, 128), (10, 20, 30)).save(img)
        s = Senses([self.media], out=self.out)
        ran_cmds = []
        with patch("senses.shutil.which", return_value="/usr/bin/ffmpeg"), \
             patch("senses._h264_encoder_args", return_value=["-c:v", "libx264", "-preset", "veryfast"]), \
             patch("senses.subprocess.run", side_effect=lambda cmd, **kw: ran_cmds.append(cmd)):
            s.generate_video("Still zoom", seconds=2, fps=16, image_path=str(img), width=256, height=128)
        self.assertNotIn("-loop", ran_cmds[0])
        self.assertIn("+faststart", ran_cmds[0])

        # Single-pass batch frame extraction + _probe_duration cache
        vid = self.media / "clip.mp4"
        vid.write_bytes(b"0" * 100)
        probe_calls = []
        def fake_run(cmd, **kw):
            if cmd[0] == "ffprobe":
                probe_calls.append(cmd)
                return SimpleNamespace(stdout=json.dumps({"format": {"duration": "20.0"}}), stderr="")
            out_pat = Path(cmd[-1])
            for i in range(1, 5):
                Image.new("RGB", (32, 32), (i * 40, 0, 0)).save(out_pat.parent / f"batch_{i:03d}.jpg")
            return SimpleNamespace(stdout="", stderr="")

        with patch("senses.shutil.which", return_value="/usr/bin/ffmpeg"), \
             patch("senses.subprocess.run", side_effect=fake_run):
            dur1, shots1, tmp1 = s.frames(vid, 4, mode="uniform")
            shutil.rmtree(tmp1, ignore_errors=True)
            dur2, shots2, tmp2 = s.frames(vid, 4, mode="uniform")
            shutil.rmtree(tmp2, ignore_errors=True)
        self.assertEqual((dur1, dur2, len(shots1), len(shots2)), (20.0, 20.0, 4, 4))
        self.assertEqual(len(probe_calls), 1)  # second call hit _duration_cache

        # Opt-in dedupe skips static consecutive frames while dedupe=False keeps all frames
        seen = []
        media = SimpleNamespace(speech=None, describe=lambda raw, q: (seen.append(1), {"text": "scene"})[1])
        s2 = Senses([self.media], media=media, out=self.out)
        def static_frames(video, count, **kw):
            tdir = Path(tempfile.mkdtemp())
            shots = []
            for i in range(count):
                f = tdir / f"{i}.png"
                color = (50, 50, 50) if i < 3 else (220, 220, 220)
                Image.new("RGB", (32, 32), color).save(f)
                shots.append((float(i), f))
            return 4.0, shots, tdir

        with patch.object(s2, "frames", side_effect=static_frames):
            out_dedupe = s2.watch_video(str(vid), frames=4, dedupe=True)
        self.assertEqual(len(seen), 2)  # frames 1 & 2 skipped as unchanged
        self.assertIn("unchanged from previous frame", out_dedupe)


class _DecodeByteTokenizer(ByteTokenizer):
    def decode(self, ids):
        return bytes(i for i in ids if 0 <= i < 256).decode("utf-8", errors="replace")


class MultimodalKVCacheChecks(unittest.TestCase):
    def test_kv_cached_answer_matches_uncached_dense_and_moe(self):
        tok = _DecodeByteTokenizer()
        for cfg in (
            Config(vocab=257, width=32, layers=2, heads=4, kv_heads=2, hidden=64, context=128, qk_norm=True),
            Config(vocab=257, width=32, layers=2, heads=4, kv_heads=2, hidden=64, context=128, qk_norm=False),
            Mixture(vocab=257, width=32, layers=2, heads=4, kv_heads=2, hidden=64, context=128, experts=4, top_k=2),
        ):
            torch.manual_seed(0)
            net = Vidya(cfg).eval()
            encoder = multimodal.MediaPrefix(cfg.width, hidden=32).eval()
            with torch.inference_mode():
                prefix = encoder(torch.randn(1, 2, 3, 128, 128), torch.randn(1, 1, 16000))
                cached_text = multimodal.answer(net, prefix, tok, "What?", limit=12)
                # Reference uncached greedy decoding
                ids = prompt_ids([dict(role="user", content="What?")], tok)
                ref = []
                for _ in range(12):
                    seq = torch.tensor([ids + ref])
                    token = net(seq, prefix=prefix, last_only=True)[0, -1].argmax().item()
                    if token == tok.token_to_id("<eos>"):
                        break
                    ref.append(token)
                self.assertEqual(cached_text, tok.decode(ref))


if __name__ == "__main__":
    unittest.main()
