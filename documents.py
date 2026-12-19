"""Universal document reader (PDF, Word, Excel, PowerPoint, HTML, Markdown, CSV, JSON, EPUB, code)
plus page-aware text extraction and local vector ranking.

Zero-dependency stdlib parsers handle .docx, .xlsx, .pptx, .odt, .epub, .csv,
.tsv, .html, .xml, .json, .md, and plain text/code out of the box; .pdf uses
pypdf when installed.
"""
import base64
from collections import Counter
import csv
import difflib
from email import message_from_bytes, policy as email_policy
from html.parser import HTMLParser
import heapq
from io import BytesIO, StringIO
import json
import math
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
    ".ipynb", ".svg", ".eml",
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


def _local_tag(tag):
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _read_docx(raw):
    with zipfile.ZipFile(BytesIO(raw)) as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    body = next((el for el in root.iter() if _local_tag(el.tag) == "body"), root)
    blocks = []

    def _p_text(p_el):
        return "".join(t.text for t in p_el.iter() if _local_tag(t.tag) == "t" and t.text).strip()

    for child in body:
        tag = _local_tag(child.tag)
        if tag == "p":
            txt = _p_text(child)
            if not txt:
                continue
            prefix = ""
            ppr = next((c for c in child if _local_tag(c.tag) == "pPr"), None)
            if ppr is not None:
                pstyle = next((c for c in ppr if _local_tag(c.tag) == "pStyle"), None)
                if pstyle is not None:
                    val = next((v for k, v in pstyle.attrib.items() if _local_tag(k) == "val"), "")
                    low = val.lower()
                    if low == "title":
                        prefix = "# "
                    else:
                        m = re.match(r"heading\s*([1-6])", low)
                        if m:
                            prefix = "#" * int(m.group(1)) + " "
            blocks.append(prefix + txt)
        elif tag == "tbl":
            table_lines = []
            for tr in child:
                if _local_tag(tr.tag) != "tr":
                    continue
                row_cells = []
                for tc in tr:
                    if _local_tag(tc.tag) != "tc":
                        continue
                    cell_parts = [_p_text(p) for p in tc.iter() if _local_tag(p.tag) == "p"]
                    cell_txt = " ".join(part for part in cell_parts if part)
                    row_cells.append(cell_txt)
                if any(c.strip() for c in row_cells):
                    table_lines.append(" | ".join(row_cells))
            if table_lines:
                blocks.append("\n".join(table_lines))
    return "\n".join(blocks)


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
        all_names = set(zf.namelist())
        names = sorted(
            (n for n in all_names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
            key=lambda s: int(re.search(r"(\d+)\.xml$", s).group(1)),
        )
        for idx, name in enumerate(names, 1):
            slide_num = int(re.search(r"(\d+)\.xml$", name).group(1))
            root = ET.fromstring(zf.read(name))
            texts = [t.text.strip() for t in root.iter()
                     if _local_tag(t.tag) == "t" and t.text and t.text.strip()]
            notes_path = f"ppt/notesSlides/notesSlide{slide_num}.xml"
            notes_texts = []
            if notes_path in all_names:
                try:
                    nroot = ET.fromstring(zf.read(notes_path))
                    notes_texts = [t.text.strip() for t in nroot.iter()
                                   if _local_tag(t.tag) == "t" and t.text and t.text.strip()
                                   and t.text.strip() != str(slide_num)]
                except ET.ParseError:
                    notes_texts = []
            if texts or notes_texts:
                section = f"--- Slide {idx} ---\n" + "\n".join(texts)
                if notes_texts:
                    section += "\n[Speaker Notes]\n" + "\n".join(notes_texts)
                slides.append(section)
    return "\n\n".join(slides)


def _excel_col_index(cell_ref):
    m = re.match(r"([A-Za-z]+)", str(cell_ref or ""))
    if not m:
        return None
    idx = 0
    for ch in m.group(1).upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _xlsx_sheets(raw):
    sheets = []
    with zipfile.ZipFile(BytesIO(raw)) as zf:
        names_set = set(zf.namelist())
        shared = []
        if "xl/sharedStrings.xml" in names_set:
            sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sroot.iter():
                if _local_tag(si.tag) == "si":
                    shared.append("".join(t.text or "" for t in si.iter() if _local_tag(t.tag) == "t"))
        display_names = []
        if "xl/workbook.xml" in names_set:
            try:
                wroot = ET.fromstring(zf.read("xl/workbook.xml"))
                for sh in wroot.iter():
                    if _local_tag(sh.tag) == "sheet" and sh.attrib.get("name"):
                        display_names.append(sh.attrib["name"])
            except ET.ParseError:
                display_names = []
        sheet_files = sorted(
            (n for n in names_set if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)),
            key=lambda s: int(re.search(r"(\d+)\.xml$", s).group(1)),
        )
        for idx, sname in enumerate(sheet_files, 1):
            label = display_names[idx - 1] if idx - 1 < len(display_names) else f"Sheet {idx}"
            root = ET.fromstring(zf.read(sname))
            rows = []
            max_cols = 0
            for row in root.iter():
                if _local_tag(row.tag) != "row":
                    continue
                vals = []
                for cell in row:
                    if _local_tag(cell.tag) != "c":
                        continue
                    col_idx = _excel_col_index(cell.attrib.get("r", ""))
                    if col_idx is not None:
                        while len(vals) < col_idx:
                            vals.append("")
                    ctype = cell.attrib.get("t", "")
                    v_el = next((c for c in cell if _local_tag(c.tag) == "v"), None)
                    is_el = next((c for c in cell if _local_tag(c.tag) == "is"), None)
                    if ctype == "s" and v_el is not None and v_el.text and v_el.text.isdigit():
                        sidx = int(v_el.text)
                        val = shared[sidx] if sidx < len(shared) else ""
                    elif ctype == "inlineStr" and is_el is not None:
                        val = "".join(is_el.itertext())
                    elif v_el is not None and v_el.text is not None:
                        val = v_el.text
                    else:
                        val = ""
                    if col_idx is not None and col_idx < len(vals):
                        vals[col_idx] = val
                    else:
                        vals.append(val)
                if any(v.strip() for v in vals):
                    max_cols = max(max_cols, len(vals))
                    rows.append(vals)
            if rows:
                norm_rows = [r + [""] * (max_cols - len(r)) for r in rows]
                sheets.append((label, norm_rows))
    return sheets


def _read_xlsx(raw):
    out = []
    for label, rows in _xlsx_sheets(raw):
        out.append(f"--- {label} ---\n" + "\n".join(" | ".join(r) for r in rows))
    return "\n\n".join(out)


def _read_ipynb(raw):
    nb = json.loads(raw.decode("utf-8", errors="replace"))
    cells = nb.get("cells") or []
    parts = []
    for idx, cell in enumerate(cells, 1):
        ctype = cell.get("cell_type", "code")
        src = cell.get("source", "")
        src_text = "".join(src) if isinstance(src, list) else str(src)
        block = [f"[Cell {idx} | {ctype}]"]
        if src_text.strip():
            block.append(src_text.rstrip())
        outputs = cell.get("outputs") or []
        out_lines = []
        for out in outputs:
            otype = out.get("output_type", "")
            if otype == "stream":
                txt = "".join(out.get("text", [])) if isinstance(out.get("text"), list) else str(out.get("text", ""))
                if txt.strip():
                    out_lines.append(txt.strip())
            elif otype in ("execute_result", "display_data"):
                data = out.get("data") or {}
                txt = data.get("text/plain", "")
                txt = "".join(txt) if isinstance(txt, list) else str(txt)
                if txt.strip():
                    out_lines.append(txt.strip())
            elif otype == "error":
                ename = out.get("ename", "Error")
                evalue = out.get("evalue", "")
                out_lines.append(f"{ename}: {evalue}")
        if out_lines:
            block.append("[Output]\n" + "\n".join(out_lines)[:2000])
        parts.append("\n".join(block))
    return "\n\n".join(parts)


def _read_svg(raw):
    root = ET.fromstring(raw)
    vb = root.attrib.get("viewBox") or f"{root.attrib.get('width', '?')}x{root.attrib.get('height', '?')}"
    titles = []
    descs = []
    labels = []
    shapes = Counter()
    shape_tags = {"rect", "circle", "ellipse", "line", "polyline", "polygon", "path"}
    for el in root.iter():
        tag = _local_tag(el.tag).lower()
        if tag in shape_tags:
            shapes[tag] += 1
        elif tag == "title":
            txt = "".join(el.itertext()).strip()
            if txt:
                titles.append(txt)
        elif tag == "desc":
            txt = "".join(el.itertext()).strip()
            if txt:
                descs.append(txt)
        elif tag == "text":
            txt = " ".join("".join(el.itertext()).split())
            if txt:
                labels.append(txt)
    lines = [f"[SVG Graphic | viewBox={vb}]"]
    if titles:
        lines.append("Title: " + " | ".join(titles))
    if descs:
        lines.append("Description: " + " | ".join(descs))
    if shapes:
        lines.append("Shapes: " + ", ".join(f"{k}={v}" for k, v in sorted(shapes.items())))
    if labels:
        lines.append("Text labels:\n" + "\n".join(labels))
    return "\n".join(lines)


def _read_eml(raw):
    msg = message_from_bytes(raw, policy=email_policy.default)
    headers = []
    for key in ("From", "To", "Cc", "Date", "Subject"):
        val = msg.get(key)
        if val:
            headers.append(f"{key}: {val}")
    bodies = []
    attachments = []
    if msg.is_multipart():
        for part in msg.walk():
            if part.is_multipart():
                continue
            disp = (part.get_content_disposition() or "").lower()
            fname = part.get_filename()
            ctype = part.get_content_type()
            payload = part.get_payload(decode=True) or b""
            if disp == "attachment" or fname:
                attachments.append(f"{fname or 'unnamed'} ({ctype}, {len(payload)} bytes)")
            elif ctype == "text/plain":
                bodies.append(payload.decode(part.get_content_charset() or "utf-8", errors="replace").strip())
            elif ctype == "text/html" and not bodies:
                bodies.append(_strip_html(payload.decode(part.get_content_charset() or "utf-8", errors="replace")))
    else:
        payload = msg.get_payload(decode=True) or b""
        text = payload.decode(msg.get_content_charset() or "utf-8", errors="replace")
        bodies.append(_strip_html(text) if msg.get_content_type() == "text/html" else text.strip())
    parts = ["\n".join(headers)]
    if bodies:
        parts.append("\n\n".join(b for b in bodies if b))
    if attachments:
        parts.append("Attachments: " + "; ".join(attachments))
    return "\n\n".join(p for p in parts if p)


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
    elif ext == ".ipynb":
        text = _read_ipynb(raw)
    elif ext == ".svg":
        text = _read_svg(raw)
    elif ext == ".eml":
        text = _read_eml(raw)
    else:
        text = raw.decode("utf-8", errors="replace")

    text = text.replace("\0", "").strip()[:MAX_DOC_CHARS]
    return dict(name=name, format=ext.lstrip(".") or "txt", text=text, chars=len(text))


class _HTMLTableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables = []
        self._in_table = 0
        self._cur_rows = []
        self._cur_row = None
        self._cur_cell = None

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t == "table":
            self._in_table += 1
            if self._in_table == 1:
                self._cur_rows = []
        elif self._in_table == 1 and t == "tr":
            self._cur_row = []
        elif self._in_table == 1 and t in ("td", "th") and self._cur_row is not None:
            self._cur_cell = []

    def handle_endtag(self, tag):
        t = tag.lower()
        if self._in_table == 1 and t in ("td", "th") and self._cur_cell is not None:
            self._cur_row.append(" ".join("".join(self._cur_cell).split()))
            self._cur_cell = None
        elif self._in_table == 1 and t == "tr" and self._cur_row is not None:
            if any(c.strip() for c in self._cur_row):
                self._cur_rows.append(self._cur_row)
            self._cur_row = None
        elif t == "table" and self._in_table:
            if self._in_table == 1 and self._cur_rows:
                self.tables.append(self._cur_rows)
            self._in_table -= 1

    def handle_data(self, data):
        if self._cur_cell is not None:
            self._cur_cell.append(data)


def _normalize_table(name, raw_rows):
    cleaned = [[str(c).strip() for c in row] for row in raw_rows if any(str(c).strip() for c in row)]
    if not cleaned:
        return None
    width = max(len(r) for r in cleaned)
    padded = [r + [""] * (width - len(r)) for r in cleaned]
    headers = [h or f"col_{i + 1}" for i, h in enumerate(padded[0])]
    # Ensure unique header names
    seen = {}
    uniq_headers = []
    for h in headers:
        if h in seen:
            seen[h] += 1
            uniq_headers.append(f"{h}_{seen[h]}")
        else:
            seen[h] = 1
            uniq_headers.append(h)
    data_rows = padded[1:]
    return dict(name=name, headers=uniq_headers, rows=data_rows,
                row_count=len(data_rows), col_count=len(uniq_headers))


def _load_raw(path_or_bytes, filename=None):
    if isinstance(path_or_bytes, (str, Path)):
        p = Path(path_or_bytes).expanduser().resolve()
        if not p.is_file():
            raise ValueError(f"{p} is not a file.")
        if p.stat().st_size > MAX_DOC_BYTES:
            raise ValueError(f"{p.name} exceeds the {MAX_DOC_BYTES // 1_000_000} MB document limit.")
        return p.read_bytes(), p.suffix.lower(), p.name
    raw = bytes(path_or_bytes)
    if len(raw) > MAX_DOC_BYTES:
        raise ValueError(f"Document exceeds the {MAX_DOC_BYTES // 1_000_000} MB limit.")
    ext = Path(filename or "file.txt").suffix.lower()
    return raw, ext, filename or "document"


def extract_tables(path_or_bytes, filename=None):
    """Extract structured tables from CSV, TSV, XLSX, JSON/JSONL, HTML, DOCX, or Markdown pipe tables."""
    raw, ext, name = _load_raw(path_or_bytes, filename=filename)
    tables = []
    if ext in (".csv", ".tsv"):
        delim = "\t" if ext == ".tsv" else ","
        rows = list(csv.reader(StringIO(raw.decode("utf-8", errors="replace")), delimiter=delim))
        t = _normalize_table(name, rows)
        if t:
            tables.append(t)
    elif ext == ".xlsx":
        for label, rows in _xlsx_sheets(raw):
            t = _normalize_table(label, rows)
            if t:
                tables.append(t)
    elif ext in (".json", ".jsonl"):
        if ext == ".jsonl":
            records = [json.loads(l) for l in raw.decode("utf-8", errors="replace").splitlines() if l.strip()]
        else:
            obj = json.loads(raw.decode("utf-8", errors="replace"))
            if isinstance(obj, list):
                records = obj
            elif isinstance(obj, dict):
                list_val = next((v for v in obj.values() if isinstance(v, list) and v and isinstance(v[0], dict)), None)
                records = list_val if list_val is not None else [obj]
            else:
                records = []
        dict_recs = [r for r in records if isinstance(r, dict)]
        if dict_recs:
            cols = list(dict.fromkeys(k for r in dict_recs for k in r.keys()))
            rows = [cols] + [[str(r.get(c, "")) for c in cols] for r in dict_recs]
            t = _normalize_table(name, rows)
            if t:
                tables.append(t)
    elif ext in (".html", ".htm"):
        parser = _HTMLTableParser()
        parser.feed(raw.decode("utf-8", errors="replace"))
        for idx, rows in enumerate(parser.tables, 1):
            t = _normalize_table(f"table_{idx}", rows)
            if t:
                tables.append(t)
    elif ext == ".docx":
        with zipfile.ZipFile(BytesIO(raw)) as zf:
            root = ET.fromstring(zf.read("word/document.xml"))
        tbl_idx = 0
        for el in root.iter():
            if _local_tag(el.tag) != "tbl":
                continue
            tbl_idx += 1
            rows = []
            for tr in el:
                if _local_tag(tr.tag) != "tr":
                    continue
                rc = []
                for tc in tr:
                    if _local_tag(tc.tag) != "tc":
                        continue
                    rc.append(" ".join("".join(t.text or "" for t in tc.iter() if _local_tag(t.tag) == "t").split()))
                if any(c.strip() for c in rc):
                    rows.append(rc)
            t = _normalize_table(f"table_{tbl_idx}", rows)
            if t:
                tables.append(t)
    else:
        # Markdown / plain-text pipe table extraction
        text = extract_document(raw, filename=name)["text"]
        cur = []
        idx = 0
        for line in text.splitlines():
            s = line.strip()
            if "|" in s and len([p for p in s.strip("|").split("|")]) >= 2:
                parts = [p.strip() for p in s.strip("|").split("|")]
                if all(re.fullmatch(r":?-{2,}:?", p) for p in parts if p):
                    continue
                cur.append(parts)
            else:
                if len(cur) >= 2:
                    idx += 1
                    t = _normalize_table(f"table_{idx}", cur)
                    if t:
                        tables.append(t)
                cur = []
        if len(cur) >= 2:
            idx += 1
            t = _normalize_table(f"table_{idx}", cur)
            if t:
                tables.append(t)
    return tables


def _try_float(value):
    s = str(value or "").strip()
    if not s:
        return None
    s = s.replace(",", "")
    is_pct = s.endswith("%")
    if is_pct:
        s = s[:-1].strip()
    if s.startswith(("$", "€", "£")):
        s = s[1:].strip()
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


_DATE_RX = re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?$")


def analyze_dataset(path_or_bytes, filename=None, table_index=0):
    """Profile a structured table: column types, stats, trends, IQR outliers, and Pearson correlations."""
    tables = extract_tables(path_or_bytes, filename=filename)
    if not tables:
        raise ValueError("No structured tables found in this document.")
    if not 0 <= int(table_index) < len(tables):
        raise ValueError(f"table_index must be between 0 and {len(tables) - 1}.")
    tbl = tables[int(table_index)]
    headers = tbl["headers"]
    rows = tbl["rows"]
    n_rows = len(rows)

    col_profiles = {}
    numeric_series = {}
    outliers = {}

    for ci, col in enumerate(headers):
        raw_vals = [r[ci].strip() if ci < len(r) else "" for r in rows]
        non_empty = [v for v in raw_vals if v != "" and v.lower() not in ("na", "n/a", "null", "none", "nan")]
        missing = n_rows - len(non_empty)
        nums = [(idx, _try_float(v)) for idx, v in enumerate(raw_vals)]
        valid_nums = [(idx, v) for idx, v in nums if v is not None]
        if non_empty and len(valid_nums) >= max(1, int(0.7 * len(non_empty))):
            vals = np.array([v for _, v in valid_nums], dtype=np.float64)
            q25, med, q75 = np.percentile(vals, [25, 50, 75])
            iqr = float(q75 - q25)
            lo_fence, hi_fence = float(q25 - 1.5 * iqr), float(q75 + 1.5 * iqr)
            col_outliers = [
                dict(row=idx, value=round(v, 4))
                for idx, v in valid_nums
                if iqr > 0 and (v < lo_fence or v > hi_fence)
            ]
            if col_outliers:
                outliers[col] = col_outliers[:10]
            trend = "flat"
            slope = 0.0
            if vals.size >= 3 and float(np.std(vals)) > 1e-12:
                xs = np.arange(vals.size, dtype=np.float64)
                slope = float(np.polyfit(xs, vals, 1)[0])
                norm_slope = slope * vals.size / max(float(np.std(vals)), 1e-9)
                if norm_slope > 0.35:
                    trend = "increasing"
                elif norm_slope < -0.35:
                    trend = "decreasing"
            col_profiles[col] = dict(
                type="numeric",
                count=int(vals.size),
                missing=missing,
                min=round(float(np.min(vals)), 4),
                max=round(float(np.max(vals)), 4),
                mean=round(float(np.mean(vals)), 4),
                median=round(float(med), 4),
                std=round(float(np.std(vals)), 4),
                p25=round(float(q25), 4),
                p75=round(float(q75), 4),
                sum=round(float(np.sum(vals)), 4),
                trend=trend,
                slope=round(slope, 4),
            )
            numeric_series[col] = {idx: v for idx, v in valid_nums}
        else:
            low_set = {v.lower() for v in non_empty}
            if non_empty and low_set <= {"true", "false", "yes", "no", "0", "1"}:
                ctype = "boolean"
            elif non_empty and sum(1 for v in non_empty if _DATE_RX.match(v)) >= max(1, int(0.7 * len(non_empty))):
                ctype = "date"
            else:
                ctype = "categorical"
            counts = Counter(non_empty)
            col_profiles[col] = dict(
                type=ctype,
                count=len(non_empty),
                missing=missing,
                unique=len(counts),
                top_values=[dict(value=k, count=v, share=round(v / max(1, len(non_empty)), 3))
                            for k, v in counts.most_common(5)],
            )

    correlations = []
    num_cols = list(numeric_series.keys())
    for i in range(len(num_cols)):
        for j in range(i + 1, len(num_cols)):
            ca, cb = num_cols[i], num_cols[j]
            common = sorted(set(numeric_series[ca]) & set(numeric_series[cb]))
            if len(common) < 3:
                continue
            xa = np.array([numeric_series[ca][k] for k in common], dtype=np.float64)
            xb = np.array([numeric_series[cb][k] for k in common], dtype=np.float64)
            sa, sb = float(np.std(xa)), float(np.std(xb))
            if sa > 1e-12 and sb > 1e-12:
                r = float(np.corrcoef(xa, xb)[0, 1])
                if math.isfinite(r) and abs(r) >= 0.5:
                    correlations.append(dict(col_a=ca, col_b=cb, r=round(r, 4)))
    correlations.sort(key=lambda item: abs(item["r"]), reverse=True)

    return dict(
        table=tbl["name"],
        table_count=len(tables),
        rows=n_rows,
        cols=len(headers),
        headers=headers,
        columns=col_profiles,
        top_correlations=correlations[:10],
        outliers=outliers,
        preview_rows=[dict(zip(headers, r)) for r in rows[:5]],
    )


_WHERE_RX = re.compile(r"^\s*([A-Za-z0-9_ .-]+?)\s*(==|!=|>=|<=|>|<|contains)\s*(.+?)\s*$", re.I)


def query_table(path_or_bytes, where=None, group_by=None, agg="count", target_col=None,
                sort_by=None, descending=True, limit=20, table_index=0, filename=None):
    """Safe, zero-eval filter, group-by, aggregation, and sort over any extracted table."""
    tables = extract_tables(path_or_bytes, filename=filename)
    if not tables:
        raise ValueError("No structured tables found in this document.")
    tbl = tables[int(table_index)]
    headers = tbl["headers"]
    records = [dict(zip(headers, r)) for r in tbl["rows"]]

    preds = []
    if isinstance(where, str) and where.strip():
        preds = [p.strip() for p in re.split(r"\s+and\s+|;", where, flags=re.I) if p.strip()]
    elif isinstance(where, list):
        preds = [str(p).strip() for p in where if str(p).strip()]

    for pred in preds:
        m = _WHERE_RX.match(pred)
        if not m:
            raise ValueError(f"Unsupported filter predicate: {pred!r}. Use 'col op value'.")
        col, op, raw_val = m.group(1).strip(), m.group(2).lower(), m.group(3).strip().strip("\"'")
        if col not in headers:
            raise ValueError(f"Unknown column {col!r}. Available: {', '.join(headers)}")
        num_rhs = _try_float(raw_val)
        kept = []
        for rec in records:
            cell = str(rec.get(col, "")).strip()
            num_lhs = _try_float(cell)
            if op == "contains":
                ok = raw_val.lower() in cell.lower()
            elif num_lhs is not None and num_rhs is not None:
                ok = {
                    "==": num_lhs == num_rhs, "!=": num_lhs != num_rhs,
                    ">": num_lhs > num_rhs, ">=": num_lhs >= num_rhs,
                    "<": num_lhs < num_rhs, "<=": num_lhs <= num_rhs,
                }[op]
            else:
                lhs_s, rhs_s = cell.lower(), raw_val.lower()
                ok = {
                    "==": lhs_s == rhs_s, "!=": lhs_s != rhs_s,
                    ">": lhs_s > rhs_s, ">=": lhs_s >= rhs_s,
                    "<": lhs_s < rhs_s, "<=": lhs_s <= rhs_s,
                }[op]
            if ok:
                kept.append(rec)
        records = kept

    if group_by:
        if group_by not in headers:
            raise ValueError(f"Unknown group_by column {group_by!r}.")
        agg_op = str(agg or "count").lower().strip()
        if agg_op not in ("count", "sum", "mean", "min", "max"):
            raise ValueError("agg must be one of: count, sum, mean, min, max.")
        if agg_op != "count" and (not target_col or target_col not in headers):
            raise ValueError(f"agg={agg_op!r} requires a valid target_col.")
        buckets = {}
        for rec in records:
            buckets.setdefault(rec.get(group_by, ""), []).append(rec)
        grouped = []
        agg_key = f"{agg_op}_{target_col}" if target_col else agg_op
        for gval, items in buckets.items():
            if agg_op == "count":
                val = len(items)
            else:
                nums = [_try_float(it.get(target_col, "")) for it in items]
                nums = [v for v in nums if v is not None]
                if not nums:
                    val = None
                elif agg_op == "sum":
                    val = round(sum(nums), 4)
                elif agg_op == "mean":
                    val = round(sum(nums) / len(nums), 4)
                elif agg_op == "min":
                    val = round(min(nums), 4)
                else:
                    val = round(max(nums), 4)
            grouped.append({group_by: gval, "count": len(items), agg_key: val})
        records = grouped
        if sort_by is None:
            sort_by = agg_key

    if sort_by and records and sort_by in records[0]:
        def _sk(rec):
            v = rec.get(sort_by)
            num = _try_float(v)
            return (0, num) if num is not None else (1, str(v or "").lower())
        records.sort(key=_sk, reverse=bool(descending))

    cap = max(1, min(int(limit), 200))
    return dict(table=tbl["name"], total_matched=len(records), rows=records[:cap])


_KEY_NUM_RX = re.compile(
    r"(?:[$€£]\s?\d[\d,]*(?:\.\d+)?(?:\s?[KMBTkmbt]\b)?|\b\d+(?:\.\d+)?%|\b(?:19|20)\d{2}[-/]\d{1,2}[-/]\d{1,2}\b)"
)


def analyze_document(path_or_bytes, filename=None):
    """Extract structure, outline, key numbers/dates, table count, and extractive summary of any document."""
    doc = extract_document(path_or_bytes, filename=filename)
    text = doc["text"]
    words = re.findall(r"\b\w+\b", text)
    lines = text.splitlines()

    sections = []
    offset = 0
    for line in lines:
        s = line.strip()
        if (re.match(r"^#{1,6}\s+\S+", s)
                or re.fullmatch(r"---\s*(?:Page|Slide|Sheet)\s+.+?---", s)
                or re.fullmatch(r"---\s*[^-].+?---", s)
                or re.match(r"^\[Cell\s+\d+\s*\|\s*\w+\]$", s)):
            sections.append(dict(heading=s.lstrip("#").strip("- ").strip(), offset=offset))
        offset += len(line) + 1

    try:
        tables = extract_tables(path_or_bytes, filename=filename)
    except Exception:
        tables = []

    key_numbers = []
    for m in _KEY_NUM_RX.finditer(text):
        lo = max(0, m.start() - 35)
        hi = min(len(text), m.end() + 35)
        key_numbers.append(dict(value=m.group(0), context=" ".join(text[lo:hi].split())))
        if len(key_numbers) >= 15:
            break

    # Salience-ranked extractive summary (zero-dependency centroid over sentence tokens).
    raw_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n{2,}", text) if len(s.strip()) >= 25]
    stop = {"the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "have", "has", "not", "but"}
    tf = Counter(w.lower() for w in words if len(w) >= 3 and w.lower() not in stop)
    scored_sents = []
    for idx, sent in enumerate(raw_sents[:120]):
        toks = [w.lower() for w in re.findall(r"\b[A-Za-z0-9_]{3,}\b", sent) if w.lower() not in stop]
        if not toks:
            continue
        score = sum(tf[w] for w in set(toks)) / (len(toks) ** 0.5)
        if idx == 0:
            score *= 1.15
        scored_sents.append((score, idx, sent[:280]))
    top = sorted(heapq.nlargest(3, scored_sents), key=lambda item: item[1])
    summary = " ".join(s for _, _, s in top) if top else text[:300]

    return dict(
        name=doc["name"],
        format=doc["format"],
        chars=doc["chars"],
        words=len(words),
        lines=len(lines),
        estimated_read_minutes=round(len(words) / 220.0, 2),
        sections=sections[:40],
        table_count=len(tables),
        tables=[dict(name=t["name"], rows=t["row_count"], cols=t["col_count"], headers=t["headers"]) for t in tables[:10]],
        key_numbers=key_numbers,
        extractive_summary=summary,
    )


def compare_documents(path_a, path_b):
    """Compare two documents structurally and textually (similarity, section deltas, number changes, unified diff)."""
    info_a = analyze_document(path_a)
    info_b = analyze_document(path_b)
    doc_a = extract_document(path_a)
    doc_b = extract_document(path_b)

    lines_a = doc_a["text"].splitlines()
    lines_b = doc_b["text"].splitlines()
    sim = round(difflib.SequenceMatcher(None, doc_a["text"][:40000], doc_b["text"][:40000]).ratio(), 4)
    sec_a = [s["heading"] for s in info_a["sections"]]
    sec_b = [s["heading"] for s in info_b["sections"]]
    nums_a = sorted({k["value"] for k in info_a["key_numbers"]})
    nums_b = sorted({k["value"] for k in info_b["key_numbers"]})
    diff_lines = list(difflib.unified_diff(lines_a, lines_b, fromfile=doc_a["name"], tofile=doc_b["name"], n=2))

    return dict(
        doc_a=doc_a["name"],
        doc_b=doc_b["name"],
        similarity=sim,
        word_delta=info_b["words"] - info_a["words"],
        char_delta=info_b["chars"] - info_a["chars"],
        added_sections=[s for s in sec_b if s not in set(sec_a)],
        removed_sections=[s for s in sec_a if s not in set(sec_b)],
        added_numbers=[n for n in nums_b if n not in set(nums_a)],
        removed_numbers=[n for n in nums_a if n not in set(nums_b)],
        diff="\n".join(diff_lines[:120]),
    )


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
        q = str(query).strip()
        if not q:
            return "Provide a search query."
        cap = max(1, min(int(limit), 20))
        rx = re.compile(re.escape(q), re.I)
        terms = [w.lower() for w in re.findall(r"[A-Za-z0-9_]{2,}", q)]
        exact_hits = []
        passages = []
        doc_freq = Counter()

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
                text = doc["text"]
                m = rx.search(text)
                if m:
                    lo = max(0, m.start() - 120)
                    hi = min(len(text), m.end() + 240)
                    snippet = text[lo:hi].replace("\n", " ")
                    exact_hits.append((p.name, f"{p.name}: ...{snippet}..."))
                if terms:
                    for start in range(0, len(text), 320):
                        win = text[start:start + 440]
                        if not win.strip():
                            continue
                        w_toks = re.findall(r"[A-Za-z0-9_]{2,}", win.lower())
                        if not w_toks:
                            continue
                        w_set = set(w_toks)
                        if any(t in w_set for t in terms):
                            for t in w_set:
                                if t in terms:
                                    doc_freq[t] += 1
                            passages.append((p.name, win.replace("\n", " "), w_toks))
                        if start + 440 >= len(text):
                            break

        results = [line for _, line in exact_hits[:cap]]
        seen_files = {name for name, _ in exact_hits[:cap]}
        if len(results) < cap and passages and terms:
            n_docs = len(passages)
            avg_dl = sum(len(toks) for _, _, toks in passages) / max(1, n_docs)
            scored = []
            for pname, win, toks in passages:
                if pname in seen_files:
                    continue
                tf = Counter(toks)
                dl = len(toks)
                score = 0.0
                for t in set(terms):
                    f = tf.get(t, 0)
                    if not f:
                        continue
                    idf = math.log(1.0 + (n_docs - doc_freq[t] + 0.5) / (doc_freq[t] + 0.5))
                    score += idf * (f * 2.2) / (f + 1.2 * (1.0 - 0.75 + 0.75 * dl / max(1.0, avg_dl)))
                if score > 0:
                    scored.append((score, pname, win))
            scored.sort(key=lambda item: item[0], reverse=True)
            for _, pname, win in scored:
                if pname in seen_files:
                    continue
                seen_files.add(pname)
                results.append(f"{pname}: ...{win[:360]}...")
                if len(results) >= cap:
                    break
        return "\n".join(results) or f"No matches for {query!r}."

    def analyze_document(self, path):
        info = analyze_document(self._resolve(path))
        return json.dumps(info, ensure_ascii=False, indent=2)

    def analyze_data(self, path, where=None, group_by=None, agg="count", target_col=None,
                     sort_by=None, table_index=0, limit=20):
        resolved = self._resolve(path)
        if where or group_by or sort_by:
            out = query_table(
                resolved, where=where, group_by=group_by, agg=agg, target_col=target_col,
                sort_by=sort_by, limit=limit, table_index=table_index,
            )
        else:
            out = analyze_dataset(resolved, table_index=table_index)
        return json.dumps(out, ensure_ascii=False, indent=2)

    def compare_documents(self, path_a, path_b):
        out = compare_documents(self._resolve(path_a), self._resolve(path_b))
        return json.dumps(out, ensure_ascii=False, indent=2)

    def tools(self):
        return [
            Tool("list_documents", "List readable documents (Word, Excel, PowerPoint, PDF, Notebook, SVG, Email, Markdown, CSV, JSON, code) in allowed folders.",
                 schema(limit=("integer", "Max files to list")), self.list_documents, "read"),
            Tool("read_document", "Read text from any supported document (.docx, .xlsx, .pptx, .pdf, .ipynb, .svg, .eml, .odt, .epub, .csv, .html, .md, .json, code).",
                 schema(["path"], path=("string", "File path"), start=("integer", "Character offset"),
                        length=("integer", "Characters to read (max 24000)")),
                 self.read_document, "read", untrusted=True),
            Tool("search_documents", "Search across all supported documents in allowed folders using exact phrase and BM25 multi-term ranking.",
                 schema(["query"], query=("string", "Search query"), limit=("integer", "Max matches")),
                 self.search_documents, "read", untrusted=True),
            Tool("analyze_document", "Analyze document structure: outline/sections, tables, key numbers/dates, word count, and extractive summary.",
                 schema(["path"], path=("string", "Document file path")),
                 self.analyze_document, "read", untrusted=True),
            Tool("analyze_data", "Profile or query structured tables (CSV, XLSX, JSON, HTML, DOCX, Markdown): stats, trends, outliers, correlations, filter & group-by.",
                 schema(["path"], path=("string", "Tabular document path"),
                        where=("string", "Optional filter e.g. 'score > 80 and status == active'"),
                        group_by=("string", "Optional column to group by"),
                        agg=("string", "count|sum|mean|min|max"),
                        target_col=("string", "Numeric column for sum/mean/min/max"),
                        sort_by=("string", "Column to sort by"),
                        table_index=("integer", "0-based table index"),
                        limit=("integer", "Max rows to return")),
                 self.analyze_data, "read", untrusted=True),
            Tool("compare_documents", "Compare two documents for similarity, section additions/removals, number changes, and unified diff.",
                 schema(["path_a", "path_b"], path_a=("string", "First document path"), path_b=("string", "Second document path")),
                 self.compare_documents, "read", untrusted=True),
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
