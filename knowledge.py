"""Local user-managed notes and lexical retrieval over explicitly imported text."""
from contextlib import contextmanager, closing
from pathlib import Path
import re
import sqlite3
from documents import combine, nearest


def clean(value, maximum):
    if (not isinstance(value, str) or not value.strip() or len(value) > maximum
            or "\0" in value or "<eos>" in value):
        raise ValueError(f"Use plain text between 1 and {maximum} characters without EOS markers.")
    return value.strip()


class Library:
    def __init__(self, folder, encoder=None):
        self.encoder = encoder
        root = Path(folder).expanduser().resolve()
        if root.is_relative_to(Path(__file__).resolve().parent):
            raise ValueError("Choose a private storage directory outside the repository.")
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = root / "vidya.sqlite3"
        self.path.touch(mode=0o600, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS corrections(
                  key TEXT PRIMARY KEY, prompt TEXT NOT NULL, answer TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS kaggle_consent(
                  key TEXT PRIMARY KEY, category TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS assignments(
                  key TEXT PRIMARY KEY, split TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS items(
                  id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL,
                  title TEXT NOT NULL, body TEXT NOT NULL,
                  UNIQUE(kind,title));
                CREATE TABLE IF NOT EXISTS vectors(
                  item INTEGER, part INTEGER, model TEXT, embedding BLOB,
                  PRIMARY KEY(item,part));
                CREATE TABLE IF NOT EXISTS pages(
                  item INTEGER, part INTEGER, page INTEGER,
                  PRIMARY KEY(item,part));
                CREATE VIRTUAL TABLE IF NOT EXISTS passages USING fts5(
                  item UNINDEXED, part UNINDEXED, title, body, tokenize='unicode61');
            """)

    def reindex(self):
        if self.encoder is None:
            return
        cursor = 0
        while True:
            with self.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                missing = db.execute("""SELECT p.rowid AS cursor,p.item,p.part,p.body
                    FROM passages p LEFT JOIN vectors v ON v.item=p.item AND v.part=p.part
                    WHERE p.rowid>? AND (v.model IS NULL OR v.model!=?)
                    ORDER BY p.rowid LIMIT 32""", (cursor, self.encoder.fingerprint)).fetchall()
                if not missing:
                    return
                for row in missing:
                    self.index(db, row["item"], row["part"], row["body"])
                cursor = missing[-1]["cursor"]

    def index(self, db, item, part, text):
        if self.encoder is not None:
            vector = self.encoder.vector(text)
            db.execute("INSERT OR REPLACE INTO vectors VALUES(?,?,?,?)",
                       (item, part, self.encoder.fingerprint, vector.tobytes()))

    @staticmethod
    def clear(db, item):
        db.execute("DELETE FROM vectors WHERE item=?", (item,))
        db.execute("DELETE FROM pages WHERE item=?", (item,))
        db.execute("DELETE FROM passages WHERE item=?", (item,))

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.row_factory = sqlite3.Row
            yield db

    def save(self, kind, title, text, pages=None):
        if kind not in ("memory", "document"):
            raise ValueError("Choose memory or document.")
        title = clean(title, 100)
        text = clean(text, 500 if kind == "memory" else 1_000_000)
        with self.connect() as db:
            db.execute("""INSERT INTO items(kind,title,body) VALUES(?,?,?)
                          ON CONFLICT(kind,title) DO UPDATE SET body=excluded.body""",
                       (kind, title, text))
            item = db.execute("SELECT id FROM items WHERE kind=? AND title=?",
                              (kind, title)).fetchone()[0]
            self.clear(db, item)
            part = 0
            for number, body in pages or [(None, text)]:
                for start in range(0, len(body), 600):
                    chunk = body[start:start+720]
                    if chunk.strip():
                        part += 1
                        db.execute("INSERT INTO passages VALUES(?,?,?,?)", (item, part, title, chunk))
                        if number is not None:
                            db.execute("INSERT INTO pages VALUES(?,?,?)", (item, part, number))
                        self.index(db, item, part, chunk)
                    if start+720 >= len(body):
                        break
        return item

    def delete(self, item):
        if type(item) is not int or not 0 < item < 2**63:
            raise ValueError("Invalid item ID.")
        with self.connect() as db:
            self.clear(db, item)
            db.execute("DELETE FROM items WHERE id=?", (item,))

    def items(self):
        with self.connect() as db:
            return [dict(r) for r in db.execute("""
                SELECT id,kind,title,length(body) AS size,
                       CASE WHEN kind='memory' THEN body END AS note
                FROM items ORDER BY kind DESC,id DESC""")]

    def search(self, query, kind, limit=4, *, vectors_for_turn=None):
        words = list(dict.fromkeys(w for w in re.findall(r"[^\W_]+", query.lower())
                                   if len(w) <= 64 and w not in
                                   {"the","a","an","what","are","is","in","of","and","my",
                                    "to","how","for","do","does","i","on","it","about"}))[:24]
        if not query.strip():
            return []
        terms = " OR ".join('"'+w+'"' for w in words)
        with self.connect() as db:
            rows = db.execute("""
              SELECT i.id,i.kind,i.title,p.part,p.body AS text
              FROM passages AS p JOIN items AS i ON i.id=p.item
              WHERE passages MATCH ? AND i.kind=?
              ORDER BY bm25(passages,0,0,2,1),i.id,p.part LIMIT ?""",
                              (terms, kind, limit*2)) if words else []
            lexical = [dict(r) for r in rows]
            vectors = []
            if self.encoder is not None:
                vectors = nearest(db, self.encoder, query, limit*2, kind, vectors_for_turn)
            results = combine(lexical, vectors, limit)
            for row in results:
                page = db.execute("SELECT page FROM pages WHERE item=? AND part=?",
                                  (row["id"], row["part"])).fetchone()
                if page:
                    row["page"] = page[0]
            return results

    def recall(self, query, *, vectors_for_turn=None):
        matches = self.search(query, "memory", 3, vectors_for_turn=vectors_for_turn)
        ids = {r["id"] for r in matches}
        with self.connect() as db:
            recent = db.execute("""SELECT id,kind,title,1 AS part,body AS text
                                   FROM items WHERE kind='memory' ORDER BY id DESC LIMIT 3""")
            return (matches + [dict(r) for r in recent if r["id"] not in ids])[:3]
