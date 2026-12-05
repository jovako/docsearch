"""read_doc, document name resolution, and search/ask limited to one document."""
import argparse

import pytest

from src.ask import ask
from src.ingest import ingest
from src.read import parse_pages, read_doc
from src.safe_paths import PathOutsideSandbox
from src.search import search
from src.store import Store
from tests.fakes import FakeChat, FakeEmbedder


@pytest.fixture
def docs(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    d = tmp_path / "docs"
    (d / "Skripte").mkdir(parents=True)
    pdf = pymupdf.open()
    for text in ["Seite eins: Einleitung", "Seite zwei: Thermodynamik", "Seite drei: Entropie"]:
        pdf.new_page().insert_text((72, 72), text)
    pdf.save(d / "Skripte" / "theorie1.pdf")
    (d / "Skripte" / "theorie2.md").write_text("Thermodynamik im zweiten Skript.")
    (d / "MScModuleManual.md").write_text("Thermodynamics module, 6 CP.")
    (tmp_path / "secret.txt").write_text("outside")
    return d


@pytest.fixture
def store(docs, tmp_path):
    s = Store(tmp_path / "index.sqlite")
    ingest(docs, s, FakeEmbedder(), max_tokens=5, overlap_tokens=0, log=lambda _: None)
    yield s
    s.close()


# --- read_doc ----------------------------------------------------------------

def test_read_whole_pdf_and_page_ranges(docs):
    assert [p for p, _ in read_doc(docs, "Skripte/theorie1.pdf")] == [1, 2, 3]
    assert [p for p, _ in read_doc(docs, "Skripte/theorie1.pdf", 2, 3)] == [2, 3]
    [(page, text)] = read_doc(docs, "Skripte/theorie1.pdf", 2, 2)
    assert page == 2 and "Thermodynamik" in text
    assert [p for p, _ in read_doc(docs, "Skripte/theorie1.pdf", first=3)] == [3]


@pytest.mark.parametrize("first, last", [(0, 1), (2, 4), (3, 2)])
def test_bad_page_range_names_the_page_count(docs, first, last):
    with pytest.raises(ValueError, match="has 3 pages"):
        read_doc(docs, "Skripte/theorie1.pdf", first, last)


def test_file_without_pages(docs):
    assert read_doc(docs, "MScModuleManual.md") == [(None, "Thermodynamics module, 6 CP.")]
    with pytest.raises(ValueError, match="no pages"):
        read_doc(docs, "MScModuleManual.md", 1, 1)


def test_read_stays_inside_docs(docs):
    with pytest.raises(PathOutsideSandbox):
        read_doc(docs, "../secret.txt")


def test_parse_pages():
    assert parse_pages("5") == (5, 5)
    assert parse_pages("3-7") == (3, 7)
    with pytest.raises(argparse.ArgumentTypeError):
        parse_pages("three")


# --- find_doc ----------------------------------------------------------------

@pytest.mark.parametrize(
    "name, path",
    [
        ("Skripte/theorie1.pdf", "Skripte/theorie1.pdf"),  # exact
        ("theorie1", "Skripte/theorie1.pdf"),              # unique part
        ("mscmodulemanual", "MScModuleManual.md"),         # case-insensitive
    ],
)
def test_find_doc_resolves(store, name, path):
    assert store.find_doc(name) == path


def test_find_doc_reports_unknown_and_ambiguous(store):
    with pytest.raises(ValueError, match="no indexed document matches 'bachelor'.*MScModuleManual.md"):
        store.find_doc("bachelor")
    with pytest.raises(ValueError, match="several documents"):
        store.find_doc("theorie")


# --- search / ask limited to one document --------------------------------------

def test_search_with_doc_only_returns_that_document(store):
    everywhere = {h.path for h in search(store, FakeEmbedder(), "Thermodynamik", top_k=10)}
    assert len(everywhere) == 3

    hits = search(store, FakeEmbedder(), "Thermodynamik", top_k=10, doc="theorie2")
    assert hits and {h.path for h in hits} == {"Skripte/theorie2.md"}
    assert any(h.keyword_rank is not None for h in hits)  # keyword side was filtered, not emptied


def test_search_with_unknown_doc_raises(store):
    with pytest.raises(ValueError):
        search(store, FakeEmbedder(), "anything", top_k=3, doc="nope")


def test_ask_with_doc(store):
    chat = FakeChat()
    a = ask(store, FakeEmbedder(), chat, "Thermodynamik?", top_k=5, doc="theorie1")
    assert {h.path for h in a.sources} == {"Skripte/theorie1.pdf"}
    assert "MScModuleManual" not in chat.calls[0][1]["content"]
