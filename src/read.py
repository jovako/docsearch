"""Read a document's text, whole or by page range.

    python -m src.read MScModuleManual -p 12
    python -m src.read theorie1 -p 40-42

Useful for checking a citation from `ask` against the full page. The same
`read_doc` will back the agent's "read" tool. Files are opened only through
the path guard, so nothing outside docs/ can be read.
"""
import argparse
from pathlib import Path

from src.config import load_config
from src.extract import Section, extract
from src.safe_paths import resolve_doc_path
from src.store import Store


def read_doc(docs_dir: Path, rel_path: str, first: int | None = None, last: int | None = None) -> list[Section]:
    """Sections of the document at `rel_path` (relative to docs_dir).
    `first`/`last` select a 1-based, inclusive page range; only PDFs have pages.
    Raises PathOutsideSandbox, FileNotFoundError, or ValueError for a bad range
    (the message states the page count, so a caller can correct itself)."""
    sections = extract(resolve_doc_path(docs_dir, rel_path))
    if first is None and last is None:
        return sections
    if not sections or sections[0][0] is None:
        raise ValueError(f"{rel_path} has no pages; read it without a page range")
    n = len(sections)
    first = first if first is not None else 1
    last = last if last is not None else n
    if not 1 <= first <= last <= n:
        raise ValueError(f"pages {first}-{last} out of range: {rel_path} has {n} pages")
    return sections[first - 1 : last]


def parse_pages(spec: str) -> tuple[int, int]:
    """'5' -> (5, 5); '3-7' -> (3, 7)."""
    a, _, b = spec.partition("-")
    try:
        return int(a), int(b or a)
    except ValueError:
        raise argparse.ArgumentTypeError(f"pages must look like 5 or 3-7, not {spec!r}") from None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("doc", help="document path or unique part of it")
    ap.add_argument("-p", "--pages", type=parse_pages, help="page or range, e.g. 5 or 3-7")
    args = ap.parse_args()

    cfg = load_config()
    store = Store(cfg["paths"]["index_db"])
    try:
        path = store.find_doc(args.doc)
        first, last = args.pages or (None, None)
        sections = read_doc(Path(cfg["paths"]["docs_dir"]), path, first, last)
    except (ValueError, OSError) as e:  # unknown doc, bad range, missing file, outside docs/
        print(f"error: {e}")
        return 2
    finally:
        store.close()

    for page, text in sections:
        print(f"--- {path}" + (f", p. {page}" if page else "") + " ---")
        print(text.strip() + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
