"""SQLite index: documents, chunks with embeddings, and two FTS5 keyword indexes.

Embeddings are stored L2-normalised as float32 blobs, so cosine similarity
is a plain dot product. Everything lives in one file under data/.

Keyword search uses two indexes over the same chunk text, chosen per query term:
- chunks_tri (trigram) for terms of 5+ characters: they match anywhere inside a
  word, which German needs ("Mechanik" in "Quantenmechanik", "Modul" in "Moduls").
- chunks_fts (whole words) for shorter terms: abbreviations like "CP", "LP" or
  "ECTS" must match as words. Trigram can't match under 3 characters, and would
  find "ECTS" inside "effects".
"""
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.chunk import Chunk
from src.rank import fuse


def _pick_tokenizer() -> str:
    """remove_diacritics needs SQLite >= 3.45 (lets "prufung" match "Prüfung");
    older SQLite still gets substring matching, just without that."""
    probe = sqlite3.connect(":memory:")
    try:
        probe.execute("CREATE VIRTUAL TABLE t USING fts5(x, tokenize='trigram remove_diacritics 1')")
        return "trigram remove_diacritics 1"
    except sqlite3.OperationalError:
        return "trigram"
    finally:
        probe.close()


TRIGRAM_TOKENIZER = _pick_tokenizer()

MIN_TERM_LEN = 2         # single letters carry no meaning as search terms
SHORT_TERM_MAX_LEN = 4   # up to this length: whole-word index; longer: trigram
# Filler words would match nearly every chunk (and, as substrings, inside many words).
STOPWORDS = frozenset("""
    der die das den dem des ein eine einer eines einem einen und oder aber
    wie was wer wo wann warum welche welcher welches welchen hat haben ist
    sind war wird werden kann im in am an auf aus bei mit von zu zum zur
    für über unter nach vor es er sie wir ihr man nicht kein keine auch noch
    nur gibt dass ob so da um
    the and or of to in on at for with by is are was were be what which who
    how does do can from that this these those it its there as if no we
""".split())

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    id         INTEGER PRIMARY KEY,
    path       TEXT UNIQUE NOT NULL,   -- relative to docs_dir, POSIX style
    sha256     TEXT NOT NULL,
    size       INTEGER NOT NULL,
    indexed_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id         INTEGER PRIMARY KEY,
    doc_id     INTEGER NOT NULL REFERENCES documents(id),
    ord        INTEGER NOT NULL,
    page_start INTEGER,
    page_end   INTEGER,
    text       TEXT NOT NULL,
    embedding  BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, content='chunks', content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
"""

# Added after the first indexes were built, so it is created (and, for an
# existing index, filled) separately: see Store._ensure_trigram_index.
TRIGRAM_SCHEMA = [
    f"""CREATE VIRTUAL TABLE chunks_tri USING fts5(
        text, content='chunks', content_rowid='id',
        tokenize='{TRIGRAM_TOKENIZER}'
    )""",
    """CREATE TRIGGER chunks_tri_ai AFTER INSERT ON chunks BEGIN
        INSERT INTO chunks_tri(rowid, text) VALUES (new.id, new.text);
    END""",
    """CREATE TRIGGER chunks_tri_ad AFTER DELETE ON chunks BEGIN
        INSERT INTO chunks_tri(chunks_tri, rowid, text) VALUES ('delete', old.id, old.text);
    END""",
]


@dataclass
class ChunkRow:
    id: int
    path: str
    ord: int
    page_start: int | None
    page_end: int | None
    text: str


class Store:
    def __init__(self, db_path: str | Path):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(db_path))
        self.db.executescript(SCHEMA)
        self._ensure_trigram_index()

    def _ensure_trigram_index(self) -> None:
        """Create the trigram index; on an index built before it existed, fill it
        from the stored chunk text (no re-embedding). Table, triggers and fill
        happen in one transaction, so a crash can't leave it half-built."""
        exists = self.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks_tri'"
        ).fetchone()
        if exists:
            return
        self.db.execute("BEGIN")
        for statement in TRIGRAM_SCHEMA:
            self.db.execute(statement)
        self.db.execute("INSERT INTO chunks_tri(chunks_tri) VALUES ('rebuild')")
        self.db.execute("COMMIT")

    def close(self) -> None:
        self.db.close()

    # --- meta ---------------------------------------------------------------

    def embedding_model(self) -> str | None:
        """The model the stored vectors came from, or None for a fresh index."""
        row = self.db.execute("SELECT value FROM meta WHERE key='embedding_model'").fetchone()
        return row[0] if row else None

    def check_embedding_model(self, model: str) -> None:
        """Refuse to mix vectors from different embedding models in one index.
        Records the model on a fresh index."""
        stored = self.embedding_model()
        if stored is None:
            with self.db:
                self.db.execute("INSERT INTO meta VALUES ('embedding_model', ?)", (model,))
        elif stored != model:
            raise RuntimeError(
                f"index was built with '{stored}', config says '{model}'. "
                "Run ingest with --rebuild to re-embed everything."
            )

    def clear(self) -> None:
        with self.db:
            self.db.execute("DELETE FROM chunks")
            self.db.execute("DELETE FROM documents")
            self.db.execute("DELETE FROM meta")

    # --- documents ----------------------------------------------------------

    def doc_hash(self, path: str) -> str | None:
        row = self.db.execute("SELECT sha256 FROM documents WHERE path=?", (path,)).fetchone()
        return row[0] if row else None

    def doc_paths(self) -> set[str]:
        return {r[0] for r in self.db.execute("SELECT path FROM documents")}

    def doc_overview(self) -> list[tuple[str, int | None, int]]:
        """(path, page count or None for files without pages, chunk count), by path."""
        return self.db.execute(
            "SELECT d.path, MAX(c.page_end), COUNT(c.id) FROM documents d "
            "LEFT JOIN chunks c ON c.doc_id = d.id GROUP BY d.id ORDER BY d.path"
        ).fetchall()

    def find_doc(self, name: str) -> str:
        """Resolve what a person types ("MScModuleManual.pdf", "theorie1",
        "skripte/skript.pdf") to one indexed path: an exact path wins, else
        a unique case-insensitive substring match. Raises ValueError otherwise."""
        paths = sorted(self.doc_paths())
        if name in paths:
            return name
        matches = [p for p in paths if name.lower() in p.lower()]
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise ValueError(f"no indexed document matches {name!r}; indexed: {', '.join(paths)}")
        raise ValueError(f"{name!r} matches several documents: {', '.join(matches)}")

    def replace_document(
        self, path: str, sha256: str, size: int, chunks: list[Chunk], embeddings: np.ndarray
    ) -> None:
        assert len(chunks) == len(embeddings)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self.db:  # one transaction: a crash never leaves half a document
            self._delete(path)
            cur = self.db.execute(
                "INSERT INTO documents(path, sha256, size, indexed_at) VALUES (?,?,?,?)",
                (path, sha256, size, now),
            )
            doc_id = cur.lastrowid
            self.db.executemany(
                "INSERT INTO chunks(doc_id, ord, page_start, page_end, text, embedding) "
                "VALUES (?,?,?,?,?,?)",
                [
                    (doc_id, c.ord, c.page_start, c.page_end, c.text,
                     _normalise(e).astype(np.float32).tobytes())
                    for c, e in zip(chunks, embeddings)
                ],
            )

    def delete_document(self, path: str) -> None:
        with self.db:
            self._delete(path)

    def _delete(self, path: str) -> None:
        row = self.db.execute("SELECT id FROM documents WHERE path=?", (path,)).fetchone()
        if row:
            self.db.execute("DELETE FROM chunks WHERE doc_id=?", (row[0],))
            self.db.execute("DELETE FROM documents WHERE id=?", (row[0],))

    # --- retrieval ----------------------------------------------------------

    def embedding_matrix(self, doc: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Chunk ids and their (normalised) embeddings as one matrix; all
        chunks, or only those of the document at path `doc`."""
        rows = self.db.execute(
            "SELECT c.id, c.embedding FROM chunks c JOIN documents d ON d.id = c.doc_id "
            "WHERE ?1 IS NULL OR d.path = ?1",
            (doc,),
        ).fetchall()
        if not rows:
            return np.empty(0, dtype=np.int64), np.empty((0, 0), dtype=np.float32)
        ids = np.array([r[0] for r in rows], dtype=np.int64)
        mat = np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
        return ids, mat

    def keyword_search(self, query: str, limit: int, doc: str | None = None) -> list[int]:
        """BM25 ranking over chunk text, optionally only within the document at
        path `doc`. Short terms are looked up as whole words, long ones as
        substrings (see module docstring); the two rankings are merged by rank
        fusion. Each term is quoted and OR-ed, so user input can't break FTS5
        syntax."""
        terms = keyword_terms(query)
        short = [t for t in terms if len(t) <= SHORT_TERM_MAX_LEN]
        long = [t for t in terms if len(t) > SHORT_TERM_MAX_LEN]
        rankings = [
            self._bm25("chunks_fts", short, limit, doc),
            self._bm25("chunks_tri", long, limit, doc),
        ]
        scores = fuse(r for r in rankings if r)
        return sorted(scores, key=scores.get, reverse=True)[:limit]

    def _bm25(self, table: str, terms: list[str], limit: int, doc: str | None) -> list[int]:
        if not terms:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in terms)  # \w+ words contain no quotes
        rows = self.db.execute(
            f"SELECT rowid FROM {table} WHERE {table} MATCH ?1 "
            "AND (?2 IS NULL OR rowid IN ("
            "    SELECT c.id FROM chunks c JOIN documents d ON d.id = c.doc_id WHERE d.path = ?2)) "
            f"ORDER BY bm25({table}) LIMIT ?3",
            (fts_query, doc, limit),
        ).fetchall()
        return [r[0] for r in rows]

    def get_chunks(self, ids: list[int]) -> dict[int, ChunkRow]:
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        rows = self.db.execute(
            f"SELECT c.id, d.path, c.ord, c.page_start, c.page_end, c.text "
            f"FROM chunks c JOIN documents d ON d.id = c.doc_id WHERE c.id IN ({marks})",
            ids,
        ).fetchall()
        return {r[0]: ChunkRow(*r) for r in rows}

    def stats(self) -> tuple[int, int]:
        docs = self.db.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        chunks = self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return docs, chunks


def keyword_terms(query: str) -> list[str]:
    """Words worth matching: punctuation stripped (with trigram, "Modul?" would
    have to match the "?" too), single letters and filler words dropped,
    duplicates removed."""
    seen: dict[str, None] = {}
    for w in re.findall(r"\w+", query):
        w = w.lower()  # matching ignores case anyway
        if len(w) >= MIN_TERM_LEN and w not in STOPWORDS:
            seen.setdefault(w, None)
    return list(seen)


def _normalise(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v
