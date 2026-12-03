"""SQLite index: documents, chunks with embeddings, and an FTS5 keyword index.

Embeddings are stored L2-normalised as float32 blobs, so cosine similarity
is a plain dot product. Everything lives in one file under data/.
"""
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.chunk import Chunk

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

    def embedding_matrix(self) -> tuple[np.ndarray, np.ndarray]:
        """All chunk ids and their (normalised) embeddings as one matrix."""
        rows = self.db.execute("SELECT id, embedding FROM chunks").fetchall()
        if not rows:
            return np.empty(0, dtype=np.int64), np.empty((0, 0), dtype=np.float32)
        ids = np.array([r[0] for r in rows], dtype=np.int64)
        mat = np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
        return ids, mat

    def keyword_search(self, query: str, limit: int) -> list[int]:
        """BM25 ranking over chunk text. Query words are OR-ed and quoted,
        so user input can't break FTS5 syntax."""
        terms = [t for t in query.split() if any(ch.isalnum() for ch in t)]
        if not terms:
            return []
        fts_query = " OR ".join('"' + t.replace('"', '""') + '"' for t in terms)
        rows = self.db.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?",
            (fts_query, limit),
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


def _normalise(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v
