"""Text extraction: turn one document into a list of (page, text) sections.

Page numbers are 1-based for PDFs and None for formats without pages.
Heavy libraries are imported lazily so the rest of the code (and the tests)
work without them.
"""
from pathlib import Path

SUPPORTED = {".pdf", ".docx", ".txt", ".md"}

Section = tuple[int | None, str]


def extract(path: Path) -> list[Section]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _pdf(path)
    if ext == ".docx":
        return _docx(path)
    if ext in {".txt", ".md"}:
        return [(None, path.read_text(encoding="utf-8", errors="replace"))]
    raise ValueError(f"unsupported file type: {path.suffix}")


def _pdf(path: Path) -> list[Section]:
    import pymupdf

    with pymupdf.open(path) as doc:
        return [(i + 1, page.get_text("text")) for i, page in enumerate(doc)]


def _docx(path: Path) -> list[Section]:
    import docx

    d = docx.Document(str(path))
    parts = [p.text for p in d.paragraphs]
    for table in d.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    return [(None, "\n".join(parts))]
