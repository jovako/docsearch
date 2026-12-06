"""Links open the cited file at the cited page; citations are found in free text."""
from src.links import cited_pages, doc_link, link_base

PATHS = ["Skripte/theorie1.pdf", "MScModuleManual.pdf", "notes.md"]


def test_pdf_link_jumps_to_page_and_escapes_spaces():
    assert doc_link("file:///d/", "Skripte/Theorie 1.pdf", 12) == "file:///d/Skripte/Theorie%201.pdf#page=12"


def test_non_pdf_has_no_page_fragment():
    assert doc_link("file:///d/", "notes.md", 3) == "file:///d/notes.md"


def test_link_base_default_override_and_env(monkeypatch, tmp_path):
    cfg = {"paths": {"docs_dir": str(tmp_path)}}
    monkeypatch.delenv("DOC_LINK_BASE", raising=False)
    assert link_base(cfg) == tmp_path.as_uri() + "/"
    assert link_base({**cfg, "links": {"base_url": "http://localhost:8000"}}) == "http://localhost:8000/"
    monkeypatch.setenv("DOC_LINK_BASE", "file:///host/docs/")
    assert link_base({**cfg, "links": {"base_url": "http://x/"}}) == "file:///host/docs/"


def test_cited_pages_in_answer_order():
    answer = (
        "Quantenmechanik hat 8 LP (MScModuleManual.pdf, p. 14). Die Herleitung steht in "
        "Skripte/theorie1.pdf, S. 40 und (theorie1.pdf, pp. 41-42); siehe auch notes.md. "
        "Nochmal (MScModuleManual.pdf, p. 14)."
    )
    assert cited_pages(answer, PATHS) == [
        ("MScModuleManual.pdf", 14),
        ("Skripte/theorie1.pdf", 40),
        ("Skripte/theorie1.pdf", 41),
        ("notes.md", None),
    ]


def test_nothing_cited():
    assert cited_pages("Dazu steht nichts in den Dokumenten.", PATHS) == []
