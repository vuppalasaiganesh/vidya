"""Deferred Studio checks. No network, microphone, camera or weights required."""
from importlib.util import find_spec
from io import BytesIO
from threading import Event
from unittest import TestCase, skipUnless
from unittest.mock import patch
from zipfile import ZipFile

from publish import render
from reports import candidates, passage


class StudioChecks(TestCase):
    def test_sources(self):
        urls = ["https://example.org/page#section", "https://example.org/page#end",
                "https://example.org/other", "https://python.org/guide"]
        with patch("reports.lookup", return_value=[dict(url=u) for u in urls]):
            ranked = candidates(["topic"], Event(), lambda progress: None)
            self.assertEqual(ranked, ["https://python.org/guide", "https://example.org/page",
                                      "https://example.org/other"])
        self.assertIn("frequency", passage("x "*350+"frequency", "frequency", 200))

    def test_cancel_before_lookup(self):
        event = Event()
        event.set()
        with patch("reports.lookup") as lookup:
            self.assertEqual(candidates(["topic"], event, print), [])
            lookup.assert_not_called()

    def test_render_limits(self):
        self.assertEqual(render("md", "Note", "Text"), b"# Note\n\nText\n")
        for fmt, text in (("html","a"), ("pdf",""), ("docx","bad\x00"), ("md","x"*60001)):
            with self.assertRaises(ValueError):
                render(fmt, "Title", text)

    @skipUnless(find_spec("openpyxl"), "Install requirements-documents.txt")
    def test_literal_cells(self):
        from openpyxl import load_workbook
        data = render("xlsx", "Table", "| Key | Value |\n| --- | --- |\n| test | =1+1 |")
        cell = load_workbook(BytesIO(data)).active["B2"]
        self.assertEqual((cell.data_type, cell.value), ("s", "=1+1"))

    @skipUnless(find_spec("docx") and find_spec("pptx") and find_spec("reportlab"),
                "Install requirements-documents.txt")
    def test_office_and_pdf(self):
        for fmt, name in [("docx","word/document.xml"), ("pptx","ppt/slides/slide2.xml")]:
            with ZipFile(BytesIO(render(fmt, "Title", "## Findings\n- Evidence"))) as z:
                self.assertIn(b"Evidence", z.read(name))
        self.assertTrue(render("pdf", "Title", "A & B < C").startswith(b"%PDF"))
