"""Index the docs folder.

    python -m src.ingest              # incremental: only new or changed files
    python -m src.ingest --rebuild    # drop the index and re-embed everything

Files are identified by their path relative to docs_dir and a SHA-256 of
their content. Files that disappeared from docs_dir are removed from the index.
"""
import argparse
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from src.chunk import chunk_sections
from src.config import load_config
from src.embed import ApiEmbedder, Embedder
from src.extract import SUPPORTED, extract
from src.safe_paths import PathOutsideSandbox, resolve_doc_path
from src.store import Store


@dataclass
class Report:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    empty: list[str] = field(default_factory=list)      # no extractable text (scanned PDF?)
    failed: list[tuple[str, str]] = field(default_factory=list)


def discover(docs_dir: Path, log: Callable[[str], None] = print) -> list[str]:
    """Supported files under docs_dir, as relative POSIX paths, sorted."""
    found = []
    for p in sorted(docs_dir.rglob("*")):
        if p.suffix.lower() not in SUPPORTED or not p.is_file():
            continue
        rel = p.relative_to(docs_dir).as_posix()
        try:
            resolve_doc_path(docs_dir, rel)
        except PathOutsideSandbox:
            log(f"[skip] {rel}: points outside the docs folder")
            continue
        found.append(rel)
    return found


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ingest(
    docs_dir: Path,
    store: Store,
    embedder: Embedder,
    max_tokens: int,
    overlap_tokens: int,
    log: Callable[[str], None] = print,
    rebuild: bool = False,
) -> Report:
    if rebuild:
        # Prove the embedding API works before wiping: otherwise a dead proxy
        # turns --rebuild into "delete the index, then fail on every file".
        try:
            embedder.embed(["connectivity check"])
        except Exception as e:
            raise RuntimeError(
                f"embedding API not usable, index left untouched: {type(e).__name__}: {e}"
            ) from e
        store.clear()
    store.check_embedding_model(embedder.model)
    report = Report()
    present = discover(docs_dir, log)

    for rel in present:
        path = resolve_doc_path(docs_dir, rel)
        digest = sha256_file(path)
        previous = store.doc_hash(rel)
        if previous == digest:
            report.unchanged.append(rel)
            continue
        try:
            chunks = chunk_sections(extract(path), max_tokens, overlap_tokens)
            vectors = embedder.embed([c.text for c in chunks]) if chunks else []
            store.replace_document(rel, digest, path.stat().st_size, chunks, vectors)
        except Exception as e:  # one bad file must not stop the run
            report.failed.append((rel, f"{type(e).__name__}: {e}"))
            log(f"[FAIL] {rel}: {type(e).__name__}: {e}")
            continue
        if not chunks:
            report.empty.append(rel)
            log(f"[warn] {rel}: no text extracted (scanned PDF without OCR?)")
        (report.updated if previous else report.added).append(rel)
        log(f"[{'upd' if previous else 'new'}]  {rel}: {len(chunks)} chunks")

    for rel in sorted(store.doc_paths() - set(present)):
        store.delete_document(rel)
        report.removed.append(rel)
        log(f"[del]  {rel}")

    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rebuild", action="store_true", help="drop the index and start over")
    args = ap.parse_args()

    cfg = load_config()
    store = Store(cfg["paths"]["index_db"])
    embedder = ApiEmbedder(cfg, batch_size=cfg["llm_api"].get("embedding_batch_size", 32))
    try:
        r = ingest(
            Path(cfg["paths"]["docs_dir"]),
            store,
            embedder,
            cfg["chunking"]["max_tokens"],
            cfg["chunking"]["overlap_tokens"],
            rebuild=args.rebuild,
        )
        docs, chunks = store.stats()
    finally:
        store.close()

    print(
        f"\n{len(r.added)} added, {len(r.updated)} updated, {len(r.unchanged)} unchanged, "
        f"{len(r.removed)} removed, {len(r.failed)} failed, {len(r.empty)} without text"
    )
    print(f"index: {docs} documents, {chunks} chunks")
    return 1 if r.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
