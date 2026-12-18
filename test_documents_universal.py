"""Validation tests for universal document parsing in documents.py (no torch required)."""
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from documents import DocumentReader, extract_document


def _make_zip(path, entries):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            zf.writestr(name, content)


class UniversalDocumentChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_docx_xlsx_pptx_epub_html_csv_json_md(self):
        docx = self.tmp / "memo.docx"
        _make_zip(docx, {
            "word/document.xml":
                '<?xml version="1.0"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                '<w:body><w:p><w:r><w:t>Vidya Roadmap</w:t></w:r></w:p>'
                '<w:p><w:r><w:t>Ship remote browser and voice.</w:t></w:r></w:p></w:body></w:document>'
        })
        self.assertIn("Vidya Roadmap", extract_document(docx)["text"])
        self.assertIn("Ship remote browser", extract_document(docx)["text"])

        xlsx = self.tmp / "budget.xlsx"
        _make_zip(xlsx, {
            "xl/sharedStrings.xml":
                '<?xml version="1.0"?><sst><si><t>Item</t></si><si><t>GPU</t></si></sst>',
            "xl/worksheets/sheet1.xml":
                '<?xml version="1.0"?><worksheet><sheetData>'
                '<row><c t="s"><v>0</v></c><c t="inlineStr"><is><t>Cost</t></is></c></row>'
                '<row><c t="s"><v>1</v></c><c><v>1200</v></c></row>'
                '</sheetData></worksheet>',
        })
        xdoc = extract_document(xlsx)
        self.assertIn("Item | Cost", xdoc["text"])
        self.assertIn("GPU | 1200", xdoc["text"])

        pptx = self.tmp / "deck.pptx"
        _make_zip(pptx, {
            "ppt/slides/slide1.xml":
                '<?xml version="1.0"?><p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                '<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Frontier Vision</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>'
        })
        self.assertIn("Frontier Vision", extract_document(pptx)["text"])

        epub = self.tmp / "book.epub"
        _make_zip(epub, {"OEBPS/ch1.xhtml": "<html><body><h1>Chapter One</h1><p>Neural engines.</p></body></html>"})
        self.assertIn("Neural engines.", extract_document(epub)["text"])

        html = self.tmp / "page.html"
        html.write_text("<html><script>bad()</script><body><h2>Title</h2><p>Clean text</p></body></html>")
        htxt = extract_document(html)["text"]
        self.assertIn("Clean text", htxt)
        self.assertNotIn("bad()", htxt)

        csv_f = self.tmp / "data.csv"
        csv_f.write_text("name,score\nvidya,99\n")
        self.assertIn("vidya | 99", extract_document(csv_f)["text"])

        js_f = self.tmp / "cfg.json"
        js_f.write_text(json.dumps({"mode": "frontier"}))
        self.assertIn('"mode": "frontier"', extract_document(js_f)["text"])

        reader = DocumentReader([self.tmp])
        self.assertIn("memo.docx", reader.list_documents())
        self.assertIn("memo.docx", reader.search_documents("remote browser"))
        self.assertIn("chars 0-", reader.read_document(str(docx)))

        outside = Path(tempfile.mktemp(suffix=".txt"))
        outside.write_text("secret")
        self.addCleanup(lambda: outside.unlink(missing_ok=True))
        with self.assertRaises(ValueError):
            reader.read_document(str(outside))


if __name__ == "__main__":
    unittest.main()
