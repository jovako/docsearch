"""Hybrid search over the index: embedding similarity + BM25 keywords,
combined with reciprocal rank fusion (RRF).

    python -m src.search "Wie viele ECTS hat das Modul Quantenmechanik?"
    python -m src.search -k 3 --json "statistical physics partition function"
    python -m src.search --doc theorie1 "Lösung der Schwingungsgleichung"

Vector search finds paraphrases; keyword search finds exact terms such as
module codes or names that embeddings tend to blur. RRF needs no score
calibration between the two.
"""
import argparse
import json
from dataclasses import asdict, dataclass

import numpy as np

from src.config import load_config
from src.embed import ApiEmbedder, Embedder
from src.links import doc_link, link_base
from src.rank import fuse
from src.store import Store

CANDIDATES = 50     # how many hits each retriever contributes before fusion


@dataclass
class Hit:
    score: float
    path: str
    page_start: int | None
    page_end: int | None
    text: str
    vector_rank: int | None
    keyword_rank: int | None


def search(
    store: Store,
    embedder: Embedder,
    query: str,
    top_k: int,
    query_prefix: str = "",
    doc: str | None = None,
) -> list[Hit]:
    """Hybrid search; with `doc` (a path or unique part of one, see
    Store.find_doc) only within that document. Unknown `doc` raises ValueError."""
    path = store.find_doc(doc) if doc else None
    ids, mat = store.embedding_matrix(path)
    if len(ids) == 0:
        return []
    # Query and chunk vectors must come from the same model, or similarities are meaningless.
    store.check_embedding_model(embedder.model)

    q = embedder.embed([query_prefix + query])[0]
    q = q / (np.linalg.norm(q) or 1.0)
    sims = mat @ q
    vec_order = ids[np.argsort(-sims)[:CANDIDATES]].tolist()
    kw_order = store.keyword_search(query, CANDIDATES, path)

    vec_rank = {cid: r for r, cid in enumerate(vec_order)}
    kw_rank = {cid: r for r, cid in enumerate(kw_order)}
    fused = fuse([vec_order, kw_order])
    best = sorted(fused, key=fused.get, reverse=True)[:top_k]

    rows = store.get_chunks(best)
    return [
        Hit(
            score=round(fused[cid], 5),
            path=rows[cid].path,
            page_start=rows[cid].page_start,
            page_end=rows[cid].page_end,
            text=rows[cid].text,
            vector_rank=vec_rank.get(cid),
            keyword_rank=kw_rank.get(cid),
        )
        for cid in best
    ]


def page_label(h: Hit) -> str:
    """', p. 3' / ', pp. 3-4' for citations; empty for files without pages."""
    if h.page_start is None:
        return ""
    if h.page_start == h.page_end:
        return f", p. {h.page_start}"
    return f", pp. {h.page_start}-{h.page_end}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query", nargs="+")
    ap.add_argument("-k", type=int, default=None, help="number of results (default: retrieval.top_k)")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--doc", help="only search this document (path or unique part of it)")
    args = ap.parse_args()

    cfg = load_config()
    store = Store(cfg["paths"]["index_db"])
    try:
        hits = search(
            store,
            ApiEmbedder(cfg),
            " ".join(args.query),
            args.k or cfg["retrieval"]["top_k"],
            cfg["retrieval"].get("query_prefix", ""),
            args.doc,
        )
    except ValueError as e:  # --doc didn't name exactly one document
        print(f"error: {e}")
        return 2
    finally:
        store.close()

    if args.json:
        print(json.dumps([asdict(h) for h in hits], ensure_ascii=False, indent=2))
        return 0
    if not hits:
        print("no results (is the index empty? run: python -m src.ingest)")
    base = link_base(cfg)
    for i, h in enumerate(hits, 1):
        snippet = h.text[:300] + ("…" if len(h.text) > 300 else "")
        print(f"{i}. {h.path}{page_label(h)}   [score {h.score}, vec #{h.vector_rank}, kw #{h.keyword_rank}]")
        print(f"   {doc_link(base, h.path, h.page_start)}")
        print(f"   {snippet}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
