"""Deferred device and retrieval checks. No model download required."""
import tempfile
import unittest
import numpy as np
import torch

from documents import pdf_pages
from export import pack, unpack
from gpu_backend import AcceleratorMatrix
from inference import Matrix
from knowledge import Library


class Encoder:
    fingerprint = "fixture"

    def vector(self, text):
        return np.array([1, 0] if text in ("car", "automobile") else [0, 1], dtype="<f4")


class DeviceChecks(unittest.TestCase):
    def test_semantic_page_and_removal(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = Library(tmp)
            item = lib.save("document", "guide.pdf", "fruit\nautomobile",
                            [(1, "fruit"), (3, "automobile")])
            self.assertFalse(lib.search("car", "document"))
            lib = Library(tmp, Encoder())
            lib.reindex()
            self.assertEqual(lib.search("car", "document")[0]["page"], 3)
            lib.delete(item)
            with lib.connect() as db:
                self.assertEqual(db.execute("SELECT count(*) FROM vectors").fetchone()[0], 0)
            self.assertFalse(lib.search("car", "document"))

    def test_invalid_pdf(self):
        with self.assertRaises(ValueError):
            pdf_pages("bm90IHBkZg==")

    def compare(self, device):
        for precision in ("int4", "int8"):
            w = torch.randn(80, 128)
            parts = pack(w, precision)
            source = Matrix(parts, w.shape, precision, None)
            dense = unpack(parts, precision, w.shape).half().to(device)
            x = torch.randn(4, 128).half().to(device)
            ids = torch.tensor([0, 79, 2], device=device)
            for expanded in (False, True):
                mat = AcceleratorMatrix(source, device, expanded)
                torch.testing.assert_close(mat.embed(ids), dense[ids])
                torch.testing.assert_close(mat(x), torch.nn.functional.linear(x, dense),
                                           atol=0.04, rtol=0.005)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_cuda(self):
        self.compare("cuda")

    @unittest.skipUnless(torch.backends.mps.is_available(), "Requires Apple Metal")
    def test_metal(self):
        self.compare("mps")
