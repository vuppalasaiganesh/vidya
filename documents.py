"""Page-aware text extraction and local vector ranking."""
import base64
from io import BytesIO
import heapq
import numpy as np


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


def nearest(db, encoder, query, limit):
    target = encoder.vector(query)
    rows = db.execute("""SELECT v.item AS id, v.part, v.embedding
                         FROM vectors v WHERE v.model=?""", (encoder.fingerprint,))
    scored = ((float(np.dot(target, np.frombuffer(row["embedding"], dtype="<f4"))),
               row["id"], row["part"]) for row in rows)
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
