"""Universal document reader (PDF, Word, Excel, PowerPoint, HTML, Markdown, CSV, JSON, EPUB, code)
plus page-aware text extraction and local vector ranking.

Zero-dependency stdlib parsers handle .docx, .xlsx, .pptx, .odt, .epub, .csv,
.tsv, .html, .xml, .json, .md, and plain text/code out of the box; .pdf uses
pypdf when installed.
"""
import base64
import csv
from html.parser import HTMLParser
import heapq
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

from agents import Tool, schema

MAX_DOC_BYTES = 20_000_000
MAX_DOC_CHARS = 1_000_000

TEXT_EXTENSIONS = {
    ".txt", ".md", ".markdown", ".rst", ".tex", ".log", ".ini", ".cfg", ".conf",
    ".toml", ".yaml", ".yml", ".env", ".sql", ".sh", ".bash", ".zsh",
    ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".kt", ".go", ".rs",
    ".c", ".cpp", ".cc", ".h", ".hpp", ".cs", ".rb", ".php", ".swift", ".css",
}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | {
    ".pdf", ".docx", ".xlsx", ".pptx", ".odt", ".rtf", ".epub",
    ".csv", ".tsv", ".json", ".jsonl", ".html", ".htm", ".xml",
}


class _HTMLTextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self._skip = 0
        self._parts = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript"):
            self._skip += 1
        elif tag in ("p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section"):
            self._parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self._parts.append(data)

    def text(self):
        return re.sub(r"\n{3,}", "\n\n", "".join(self._parts)).strip()


def _strip_html(raw_html):
    parser = _HTMLTextExtractor()
    parser.feed(raw_html)
    return parser.text()


def _read_docx(raw):
    with zipfile.ZipFile(BytesIO(raw)) as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    paragraphs = []
    for p in root.iter():
        if p.tag.endswith("}p") or p.tag == "p":
            texts = [t.text for t in p.iter() if (t.tag.endswith("}t") or t.tag == "t") and t.text]
            if texts:
                paragraphs.append("".join(texts))
    return "\n".join(paragraphs)


def _read_odt(raw):
    with zipfile.ZipFile(BytesIO(raw)) as zf:
        root = ET.fromstring(zf.read("content.xml"))
    lines = []
    for el in root.iter():
        if el.tag.endswith("}p") or el.tag.endswith("}h"):
            text = "".join(el.itertext()).strip()
            if text:
                lines.append(text)
    return "\n".join(lines)


def _read_pptx(raw):
    slides = []
    with zipfile.ZipFile(BytesIO(raw)) as zf:
        names = sorted(
            (n for n in zf.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
            key=lambda s: int(re.search(r"(\d+)\.xml$", s).group(1)),
        )
        for idx, name in enumerate(names, 1):
            root = ET.fromstring(zf.read(name))
            texts = [t.text.strip() for t in root.iter()
                     if (t.tag.endswith("}t") or t.tag == "t") and t.text and t.text.strip()]
            if texts:
                slides.append(f"--- Slide {idx} ---\n" + "\n".join(texts))
    return "\n\n".join(slides)


def _read_xlsx(raw):
    with zipfile.ZipFile(BytesIO(raw)) as zf:
        shared = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sroot.iter():
                if si.tag.endswith("}si") or si.tag == "si":
                    shared.append("".join(t.text or "" for t in si.iter() if t.tag.endswith("}t") or t.tag == "t"))
        sheet_names = sorted(
            (n for n in zf.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)),
            key=lambda s: int(re.search(r"(\d+)\.xml$", s).group(1)),
        )
        out = []
        for idx, sname in enumerate(sheet_names, 1):
            root = ET.fromstring(zf.read(sname))
            rows = []
            for row in root.iter():
                if not (row.tag.endswith("}row") or row.tag == "row"):
                    continue
                vals = []
                for cell in row:
                    if not (cell.tag.endswith("}c") or cell.tag == "c"):
                        continue
                    ctype = cell.attrib.get("t", "")
                    v_el = next((c for c in cell if c.tag.endswith("}v") or c.tag == "v"), None)
                    is_el = next((c for c in cell if c.tag.endswith("}is") or c.tag == "is"), None)
                    if ctype == "s" and v_el is not None and v_el.text and v_el.text.isdigit():
                        sidx = int(v_el.text)
                        vals.append(shared[sidx] if sidx < len(shared) else "")
                    elif ctype == "inlineStr" and is_el is not None:
                        vals.append("".join(is_el.itertext()))
                    elif v_el is not None and v_el.text is not None:
                        vals.append(v_el.text)
                    else:
                        vals.append("")
                if any(v.strip() for v in vals):
                    rows.append(" | ".join(vals))
            if rows:
                out.append(f"--- Sheet {idx} ---\n" + "\n".join(rows))
    return "\n\n".join(out)


def _read_epub(raw):
    chapters = []
    with zipfile.ZipFile(BytesIO(raw)) as zf:
        html_files = sorted(n for n in zf.namelist() if n.lower().endswith((".xhtml", ".html", ".htm")))
        for name in html_files:
            text = _strip_html(zf.read(name).decode("utf-8", errors="replace"))
            if text:
                chapters.append(text)
    return "\n\n".join(chapters)


def _read_rtf(raw):
    text = raw.decode("latin-1", errors="replace")
    text = re.sub(r"\\'[0-9a-fA-F]{2}", " ", text)
    text = re.sub(r"\\par[d]?", "\n", text)
    text = re.sub(r"\\[a-zA-Z]+-?\d* ?", "", text)
    text = text.replace("{", "").replace("}", "")
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _read_csv(raw, delimiter=","):
    reader = csv.reader(StringIO(raw.decode("utf-8", errors="replace")), delimiter=delimiter)
    return "\n".join(" | ".join(row) for row in reader if any(c.strip() for c in row))


def extract_document(path_or_bytes, filename=None):
    """Extract readable text from any supported document format. Returns dict(format, text, chars)."""
    if isinstance(path_or_bytes, (str, Path)):
        p = Path(path_or_bytes).expanduser().resolve()
        if not p.is_file():
            raise ValueError(f"{p} is not a file.")
        if p.stat().st_size > MAX_DOC_BYTES:
            raise ValueError(f"{p.name} exceeds the {MAX_DOC_BYTES // 1_000_000} MB document limit.")
        raw = p.read_bytes()
        ext = p.suffix.lower()
        name = p.name
    else:
        raw = bytes(path_or_bytes)
        if len(raw) > MAX_DOC_BYTES:
            raise ValueError(f"Document exceeds the {MAX_DOC_BYTES // 1_000_000} MB limit.")
        ext = Path(filename or "file.txt").suffix.lower()
        name = filename or "document"

    if ext == ".pdf":
        pages = pdf_pages(base64.b64encode(raw).decode("ascii"))
        text = "\n\n".join(f"--- Page {num} ---\n{body}" for num, body in pages)
    elif ext == ".docx":
        text = _read_docx(raw)
    elif ext == ".odt":
        text = _read_odt(raw)
    elif ext == ".pptx":
        text = _read_pptx(raw)
    elif ext == ".xlsx":
        text = _read_xlsx(raw)
    elif ext == ".epub":
        text = _read_epub(raw)
    elif ext == ".rtf":
        text = _read_rtf(raw)
    elif ext == ".csv":
        text = _read_csv(raw, ",")
    elif ext == ".tsv":
        text = _read_csv(raw, "\t")
    elif ext in (".html", ".htm"):
        text = _strip_html(raw.decode("utf-8", errors="replace"))
    elif ext == ".xml":
        root = ET.fromstring(raw)
        text = "\n".join(t.strip() for t in root.itertext() if t and t.strip())
    elif ext == ".json":
        obj = json.loads(raw.decode("utf-8"))
        text = json.dumps(obj, indent=2, ensure_ascii=False)
    elif ext == ".jsonl":
        lines = [json.dumps(json.loads(l), ensure_ascii=False) for l in raw.decode("utf-8").splitlines() if l.strip()]
        text = "\n".join(lines)
    else:
        text = raw.decode("utf-8", errors="replace")

    text = text.replace("\0", "").strip()[:MAX_DOC_CHARS]
    return dict(name=name, format=ext.lstrip(".") or "txt", text=text, chars=len(text))


class DocumentReader:
    """Bounded universal document reader exposing agent tools over allowed folders."""

    def __init__(self, folders):
        self.folders = [Path(f).expanduser().resolve() for f in folders]

    def _resolve(self, path):
        p = Path(path).expanduser().resolve()
        if not any(p.is_relative_to(f) for f in self.folders):
            raise ValueError("That document is outside the folders Vidya may read.")
        if not p.is_file():
            raise ValueError(f"{p} is not a file.")
        return p

    def list_documents(self, limit=50):
        rows = []
        for root in self.folders:
            if not root.exists():
                continue
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                    rows.append(f"{p} ({p.suffix.lstrip('.')}, {p.stat().st_size} bytes)")
                    if len(rows) >= max(1, min(int(limit), 200)):
                        break
        return "\n".join(rows) or "No supported documents found."

    def read_document(self, path, start=0, length=8000):
        doc = extract_document(self._resolve(path))
        s = max(0, int(start))
        n = max(200, min(int(length), 24000))
        chunk = doc["text"][s:s + n]
        header = f"[{doc['name']} | {doc['format']} | chars {s}-{s + len(chunk)} of {doc['chars']}]"
        return f"{header}\n{chunk}"

    def search_documents(self, query, limit=8):
        rx = re.compile(re.escape(str(query).strip()), re.I)
        hits = []
        for root in self.folders:
            if not root.exists():
                continue
            for p in sorted(root.rglob("*")):
                if not (p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS):
                    continue
                try:
                    doc = extract_document(p)
                except Exception:
                    continue
                m = rx.search(doc["text"])
                if m:
                    lo = max(0, m.start() - 120)
                    hi = min(len(doc["text"]), m.end() + 240)
                    snippet = doc["text"][lo:hi].replace("\n", " ")
                    hits.append(f"{p.name}: ...{snippet}...")
                    if len(hits) >= max(1, min(int(limit), 20)):
                        return "\n".join(hits)
        return "\n".join(hits) or f"No matches for {query!r}."

    def tools(self):
        return [
            Tool("list_documents", "List readable documents (Word, Excel, PowerPoint, PDF, Markdown, CSV, JSON, code) in allowed folders.",
                 schema(limit=("integer", "Max files to list")), self.list_documents, "read"),
            Tool("read_document", "Read text from any supported document (.docx, .xlsx, .pptx, .pdf, .odt, .epub, .csv, .html, .md, .json, code).",
                 schema(["path"], path=("string", "File path"), start=("integer", "Character offset"),
                        length=("integer", "Characters to read (max 24000)")),
                 self.read_document, "read", untrusted=True),
            Tool("search_documents", "Search across all supported documents in allowed folders for a keyword or phrase.",
                 schema(["query"], query=("string", "Search query"), limit=("integer", "Max matches")),
                 self.search_documents, "read", untrusted=True),
        ]


def pdf_pages(payload):
    from pypdf import PdfReader
    if not isinstance(payload, str):
        raise ValueError("Expected base64 PDF data.")
    try:
        raw = base64.b64decode(payload, validate=True)
        if len(raw) > 4_000_000 or not raw.startswith(b"%PDF-"):
            raise ValueError
        reader = PdfReader(BytesIO(raw))
        if reader.is_encrypted or len(reader.pages) > 250:
            raise ValueError
        pages = []
        size = 0
        for number, page in enumerate(reader.pages, 1):
            text = (page.extract_text() or "").replace("\0", "").strip()
            size += len(text)+1
            if size > 1_000_000:
                raise ValueError
            if text:
                pages.append((number, text))
    except Exception as exc:
        raise ValueError("Use an unencrypted readable PDF up to 4 MB, 250 pages and 1M characters.") from exc
    if not pages:
        raise ValueError("No extractable text. Scanned pages require OCR first.")
    return pages


def nearest(db, encoder, query, limit, kind="document", vectors_for_turn=None):
    rows = db.execute("""SELECT v.item AS id, v.part, v.embedding
                         FROM vectors v JOIN items i ON i.id=v.item
                         WHERE v.model=? AND i.kind=?""", (encoder.fingerprint, kind))
    first = rows.fetchone()
    if first is None:
        return []
    from itertools import chain
    cache = {} if vectors_for_turn is None else vectors_for_turn
    key = encoder.fingerprint, query
    if key not in cache:
        cache[key] = encoder.vector(query)
    target = cache[key]
    scored = ((float(np.dot(target, np.frombuffer(row["embedding"], dtype="<f4"))),
               row["id"], row["part"]) for row in chain((first,), rows))
    result = []
    for score, item, part in heapq.nlargest(limit, scored):
        row = db.execute("""SELECT i.id,i.kind,i.title,p.part,p.body AS text
                          FROM passages p JOIN items i ON p.item=i.id
                          WHERE p.item=? AND p.part=?""", (item, part)).fetchone()
        if row:
            result.append(dict(row, similarity=score))
    return result


def combine(lexical, semantic, limit):
    # Reciprocal rank fusion keeps exact matches competitive with dense retrieval.
    scores, entries = {}, {}
    for ranking in (lexical, semantic):
        for rank, row in enumerate(ranking, 1):
            key = row["id"], row["part"]
            entries[key] = row
            scores[key] = scores.get(key, 0) + 1/(20+rank)
    return [entries[key] for key in sorted(scores, key=scores.get, reverse=True)[:limit]]
