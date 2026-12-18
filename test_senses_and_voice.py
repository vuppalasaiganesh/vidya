"""Validation tests for upgraded senses.py (frame-by-frame video, image/video gen) and voice.py."""
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agents import Policy
from senses import Senses
from voice import VoiceAgent, naturalize_for_speech, split_sentences


class _FakeMedia:
    speech = True

    def __init__(self):
        self.seen_frames = 0

    def describe(self, raw, question):
        self.seen_frames += 1
        return {"text": f"Frame {self.seen_frames}: {question[:20]}"}

    def transcribe(self, raw):
        return {"text": "Hello from the video soundtrack."}


class _FakeVideoGen:
    def render(self, prompt, seconds=4, fps=16, image=None, width=768, height=512):
        return b"FAKE_MP4_" + prompt.encode("utf-8")[:16]


class _FakeBrain:
    def __init__(self, replies):
        self.replies = list(replies)

    def complete(self, messages, tools, event):
        return self.replies.pop(0), [], []


class SensesAndVoiceChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.allowed = self.tmp / "media"
        self.out = self.tmp / "out"
        self.allowed.mkdir()

    def test_frame_by_frame_video_and_inspect_frame(self):
        vid = self.allowed / "demo.mp4"
        vid.write_bytes(b"0000")
        media = _FakeMedia()
        s = Senses([self.allowed], media=media, out=self.out)

        def fake_frames(video, count, mode="uniform", start_sec=0.0, end_sec=None):
            tdir = Path(tempfile.mkdtemp())
            shots = []
            for i in range(count):
                f = tdir / f"{i}.jpg"
                f.write_bytes(b"JPG")
                shots.append((i * 2.5, f))
            return 10.0, shots, tdir

        with patch.object(s, "frames", side_effect=fake_frames), \
             patch.object(s, "audio_samples", return_value=b"\x00" * 1600):
            out = s.watch_video(str(vid), question="What is shown?", frames=4, mode="scene")
        self.assertIn("mode=scene", out)
        self.assertIn("[00:00.0]", out)
        self.assertIn("[00:07.5]", out)
        self.assertIn("Hello from the video soundtrack.", out)
        self.assertEqual(media.seen_frames, 4)

    def test_generate_video_and_safety_screen(self):
        s = Senses([self.allowed], video_gen=_FakeVideoGen(), out=self.out)
        self.assertIn("Refused", s.generate_video("deepfake of a celebrity"))
        res = s.generate_video("A sunrise over Utah mountains", seconds=4)
        self.assertTrue(res.startswith("Saved generated video to "))
        saved = Path(res.removeprefix("Saved generated video to ").strip())
        self.assertTrue(saved.exists())
        self.assertTrue(saved.read_bytes().startswith(b"FAKE_MP4_"))

    def test_voice_naturalization_and_agent_loop(self):
        raw = "## Status\n- Check `app.py`\n```python\nprint(1)\n```\nSee [docs](https://example.com) at https://example.com/x."
        clean = naturalize_for_speech(raw)
        self.assertNotIn("```", clean)
        self.assertNotIn("https://", clean)
        self.assertIn("app.py", clean)
        self.assertIn("docs", clean)
        self.assertGreaterEqual(len(split_sentences("First sentence. Second sentence!")), 2)

        spoken_log = []
        s = Senses([self.allowed], out=self.out)
        with patch.object(s, "speak", side_effect=lambda txt, voice=None, play=False: (spoken_log.append(txt), "ok")[1]):
            va = VoiceAgent(_FakeBrain(["All systems are green."]), [], Policy(allow=("read",)), s, play=False)
            r1 = va.turn("How is Vidya?")
            self.assertEqual(r1["answer"], "All systems are green.")
            r2 = va.turn("goodbye")
            self.assertEqual(r2["stopped"], "goodbye")
        self.assertEqual(spoken_log, ["All systems are green.", "Goodbye."])


if __name__ == "__main__":
    unittest.main()
