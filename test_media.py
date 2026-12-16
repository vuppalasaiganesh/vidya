"""Deferred checks for the optional local media companions."""
from io import BytesIO
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from local_media import LocalMedia, picture, samples


class MediaChecks(unittest.TestCase):
    def test_audio_bounds(self):
        for raw in (b"", bytes(6401), bytes(3840004),
                    np.full(1600, np.nan, dtype="<f4").tobytes()):
            with self.assertRaises(ValueError):
                samples(raw)
        self.assertEqual(samples(bytes(6400)).shape, (1600,))

    def test_transcript(self):
        media = LocalMedia()
        media.speech = "fixture"
        media.recognizer = SimpleNamespace(transcribe=lambda *a, **kw: (
            [SimpleNamespace(text="Local"), SimpleNamespace(text=" draft")],
            SimpleNamespace(language="en")))
        self.assertEqual(media.transcribe(bytes(6400))["text"], "Local draft")

    def test_picture(self):
        stream = BytesIO()
        Image.new("RGBA", (1800, 900)).save(stream, format="PNG")
        image = picture(stream.getvalue())
        self.assertEqual(image.size, (1536, 768))
        self.assertEqual(image.mode, "RGB")
        with self.assertRaises(ValueError):
            picture(b"invalid")

    def test_optional_models(self):
        media = LocalMedia()
        with self.assertRaises(ValueError):
            media.transcribe(bytes(6400))
        with self.assertRaises(ValueError):
            media.describe(b"", "What is visible?")
