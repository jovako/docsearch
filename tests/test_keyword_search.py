"""Keyword search: whole words for short terms, trigram for long ones.

The cases come from the real handbooks: credits are written "CP" and "LP",
"ECTS" never appears but is a substring of "effects", and German compounds
like "Quantenmechanik" must be found by their parts.
"""
import sqlite3

import numpy as np
import pytest

from src.chunk import Chunk
from src.rank import fuse
from src.store import Store, keyword_terms

TEXTS = {
    "bsc.txt": "Das Modulhandbuch beschreibt die Modulprüfung in Quantenmechanik. Umfang: 8 LP.",
    "msc.txt": "The module Statistical Physics awards 6 CP.",
    "uebung.txt": "Die Übungen zur Thermodynamik finden wöchentlich statt.",
    "effects.txt": "Relativistic effects and quantum objects are discussed in detail.",
}


def add_docs(store: Store) -> None:
    for i, (path, text) in enumerate(TEXTS.items()):
        chunk = Chunk(ord=0, text=text, page_start=None, page_end=None)
        store.replace_document(path, f"hash{i}", len(text), [chunk], np.ones((1, 4)))


def paths(store: Store, query: str) -> set[str]:
    ids = store.keyword_search(query, 10)
    return {row.path for row in store.get_chunks(ids).values()}


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "index.sqlite")
    add_docs(s)
    yield s
    s.close()


@pytest.mark.parametrize(
    "query",
    [
        "Mechanik",          # end of a compound
        "Modulhand",         # start of a compound
        "Prüfung",           # middle of a compound
        "prufung",           # without umlaut
        "QUANTENMECHANIK",   # case
        "Quantenmechanik?",  # trailing punctuation
    ],
)
def test_long_terms_match_inside_german_compounds(store, query):
    assert paths(store, query) == {"bsc.txt"}


def test_german_stem_also_finds_english_word(store):
    assert paths(store, "Modul") == {"bsc.txt", "msc.txt"}  # "Modulhandbuch" and "module"


@pytest.mark.parametrize("query, expected", [("LP", {"bsc.txt"}), ("cp", {"msc.txt"})])
def test_two_letter_abbreviations_match_as_words(store, query, expected):
    assert paths(store, query) == expected


def test_short_terms_do_not_match_inside_words(store):
    assert paths(store, "ECTS") == set()  # not "effects"
    assert paths(store, "jec") == set()   # not "objects"


def test_long_and_short_terms_combine(store):
    hits = paths(store, "Wie viele LP hat Quantenmechanik?")
    assert hits == {"bsc.txt"}
    assert paths(store, "Übung CP") == {"uebung.txt", "msc.txt"}


def test_doc_matching_both_lists_ranks_first(store):
    # bsc.txt matches the short term (LP) and the long one; uebung.txt only the long one.
    ids = store.keyword_search("LP Thermodynamik Quantenmechanik", 10)
    assert store.get_chunks(ids[:1])[ids[0]].path == "bsc.txt"


def test_question_is_reduced_to_content_words():
    assert keyword_terms("Wie viele LP hat das Modul Quantenmechanik?") == [
        "viele", "lp", "modul", "quantenmechanik",
    ]
    assert keyword_terms("What is a partition function?") == ["partition", "function"]


def test_single_letters_and_filler_words_alone_find_nothing(store):
    assert keyword_terms("Wie ist es, zu? a b") == []
    assert store.keyword_search("das ist ein", 10) == []


def test_index_without_trigram_is_upgraded_in_place(tmp_path):
    db_path = tmp_path / "index.sqlite"
    s = Store(db_path)
    add_docs(s)
    s.close()

    # Remove the trigram index, as in an index built before it existed.
    db = sqlite3.connect(db_path)
    db.executescript("""
        DROP TRIGGER chunks_tri_ai;
        DROP TRIGGER chunks_tri_ad;
        DROP TABLE chunks_tri;
    """)
    db.close()

    s = Store(db_path)
    try:
        assert paths(s, "Mechanik") == {"bsc.txt"}  # needs the refilled trigram index
        assert paths(s, "LP") == {"bsc.txt"}        # word index still works
        assert s.stats() == (4, 4)                  # documents and vectors untouched
        s.delete_document("bsc.txt")                # triggers keep both indexes in sync
        assert paths(s, "Mechanik") == set()
        assert paths(s, "LP") == set()
    finally:
        s.close()


def test_rank_fusion_rewards_agreement():
    scores = fuse([[1, 2, 3], [3, 4]])
    assert max(scores, key=scores.get) == 3  # in both lists beats first place in one
    assert scores[1] == pytest.approx(1 / 61)
