"""Text extraction: turn one document into a list of (page, text) sections.

Page numbers are 1-based for PDFs and None for formats without pages.
Heavy libraries are imported lazily so the rest of the code (and the tests)
work without them.
"""
import re
import unicodedata
from pathlib import Path

SUPPORTED = {".pdf", ".docx", ".txt", ".md"}

Section = tuple[int | None, str]

# LaTeX-made PDFs often store an accent as its own character in front of the
# letter: "L¨osung" instead of "Lösung". Each spacing accent maps to the
# combining accent that belongs after the letter.
_SPACING_TO_COMBINING = {
    "¨": "̈",  # diaeresis: ö, ü, ä — and ẍ, the second time derivative
    "´": "́",  # acute: é
    "`": "̀",  # grave: è
    "ˆ": "̂",  # circumflex: ê
    "˜": "̃",  # tilde: ñ, x̃
    "˚": "̊",  # ring: Å
}
_LOOSE_ACCENT = re.compile(f"([{''.join(_SPACING_TO_COMBINING)}])([^\\W\\d_])")
_LIGATURES = str.maketrans({
    "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st",
})


def clean_text(text: str) -> str:
    """Repair PDF text so it matches what people type: "L¨osung" → "Lösung",
    "reﬂects" → "reflects". Only accents directly before a letter are moved;
    NFC then merges letter + accent into one character where one exists (ö),
    and keeps the combination otherwise (ẍ). NFKC is avoided on purpose: it
    would also turn "x²" into "x2"."""
    text = _LOOSE_ACCENT.sub(lambda m: m.group(2) + _SPACING_TO_COMBINING[m.group(1)], text)
    return unicodedata.normalize("NFC", text.translate(_LIGATURES))


def extract(path: Path) -> list[Section]:
    return [(page, clean_text(text)) for page, text in _extract_raw(path)]


def _extract_raw(path: Path) -> list[Section]:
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
