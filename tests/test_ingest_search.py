"""End-to-end ingest + search with a fake embedder (no API, no PDF libs)."""
import hashlib
import re

import numpy as np
import pytest

from src.ingest import ingest
from src.search import search
from src.store import Store


class FakeEmbedder:
    """Hashed bag-of-words: texts sharing words get similar vectors."""

    model = "fake-embedding"
    dim = 256

    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1
        return out


@pytest.fixture
def env(tmp_path):
    docs = tmp_path / "docs"
    (docs / "sub").mkdir(parents=True)
    (docs / "cats.txt").write_text("Cats are small domesticated felines that purr and hunt mice.")
    (docs / "sub" / "physics.md").write_text(
        "# Thermodynamics\nThe partition function determines the free energy of a system."
    )
    (docs / "ignored.xyz").write_text("not a supported type")
    store = Store(tmp_path / "data" / "index.sqlite")
    yield docs, store, FakeEmbedder()
    store.close()


def run(docs, store, emb):
    return ingest(docs, store, emb, max_tokens=500, overlap_tokens=60, log=lambda _: None)


def test_ingest_indexes_supported_files(env):
    docs, store, emb = env
    r = run(docs, store, emb)
    assert sorted(r.added) == ["cats.txt", "sub/physics.md"]
    assert store.stats() == (2, 2)


def test_second_run_skips_unchanged_files(env):
    docs, store, emb = env
    run(docs, store, emb)
    calls = emb.calls
    r = run(docs, store, emb)
    assert sorted(r.unchanged) == ["cats.txt", "sub/physics.md"]
    assert emb.calls == calls


def test_changed_and_deleted_files_are_handled(env):
    docs, store, emb = env
    run(docs, store, emb)
    (docs / "cats.txt").write_text("Dogs bark.")
    (docs / "sub" / "physics.md").unlink()
    r = run(docs, store, emb)
    assert r.updated == ["cats.txt"]
    assert r.removed == ["sub/physics.md"]
    assert store.stats() == (1, 1)
    assert store.keyword_search("felines", 5) == []  # FTS index follows deletes
    assert store.keyword_search("bark", 5) != []


def test_symlink_out_of_docs_is_not_indexed(env, tmp_path):
    docs, store, emb = env
    secret = tmp_path / "secret.txt"
    secret.write_text("top secret")
    (docs / "link.txt").symlink_to(secret)
    r = run(docs, store, emb)
    assert "link.txt" not in r.added


def test_search_finds_the_right_document(env):
    docs, store, emb = env
    run(docs, store, emb)
    hits = search(store, emb, "partition function free energy", top_k=1)
    assert hits[0].path == "sub/physics.md"
    hits = search(store, emb, "felines", top_k=1)
    assert hits[0].path == "cats.txt"
    assert hits[0].keyword_rank == 0


def test_search_tolerates_fts_syntax_in_query(env):
    docs, store, emb = env
    run(docs, store, emb)
    hits = search(store, emb, 'cats" OR (NEAR -* :', top_k=2)
    assert hits  # no sqlite3.OperationalError


def test_search_on_empty_index(env):
    _, store, emb = env
    assert search(store, emb, "anything", top_k=3) == []


def test_changing_embedding_model_requires_rebuild(env):
    docs, store, emb = env
    run(docs, store, emb)
    emb.model = "other-model"
    with pytest.raises(RuntimeError, match="--rebuild"):
        run(docs, store, emb)


def test_search_refuses_index_from_other_model(env):
    docs, store, emb = env
    run(docs, store, emb)
    emb.model = "other-model"
    with pytest.raises(RuntimeError, match="--rebuild"):
        search(store, emb, "cats", top_k=1)


def test_rebuild_switches_model_and_reindexes_everything(env):
    docs, store, emb = env
    run(docs, store, emb)
    emb.model = "other-model"
    r = ingest(docs, store, emb, 500, 60, log=lambda _: None, rebuild=True)
    assert sorted(r.added) == ["cats.txt", "sub/physics.md"]
    assert store.embedding_model() == "other-model"
    assert search(store, emb, "felines", top_k=1)[0].path == "cats.txt"


class BrokenEmbedder(FakeEmbedder):
    def embed(self, texts):
        raise ConnectionError("proxy down")


def test_rebuild_with_dead_api_keeps_the_index(env):
    docs, store, emb = env
    run(docs, store, emb)
    with pytest.raises(RuntimeError, match="left untouched"):
        ingest(docs, store, BrokenEmbedder(), 500, 60, log=lambda _: None, rebuild=True)
    assert store.stats() == (2, 2)
    assert store.embedding_model() == "fake-embedding"
