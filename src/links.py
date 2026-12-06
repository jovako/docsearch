"""Links that open a cited document at the cited page.

Browsers' built-in PDF viewers (Chrome, Edge, Firefox) and most desktop
viewers jump to the page given as `#page=N` in a PDF URL; other file types
just open. Terminals like VS Code's make printed URLs clickable.

The link base is where your viewer can reach docs/:
- default: the local docs/ folder as a file:// URL (right when you run on the
  same machine that opens the link);
- DOC_LINK_BASE (env) or links.base_url (config.yaml) to override, e.g. the
  host path when running in Docker (inside the container docs/ is /app/docs),
  or http://localhost:8000/ when serving docs/ with `python -m http.server -d docs 8000`.
"""
import os
import re
from pathlib import Path
from urllib.parse import quote

ENV_VAR = "DOC_LINK_BASE"


def link_base(cfg: dict) -> str:
    base = os.environ.get(ENV_VAR) or (cfg.get("links") or {}).get("base_url") or Path(cfg["paths"]["docs_dir"]).as_uri()
    return base if base.endswith("/") else base + "/"


def doc_link(base: str, path: str, page: int | None = None) -> str:
    """URL of document `path` (relative to docs/), at `page` for PDFs."""
    url = base + quote(path)
    if page and path.lower().endswith(".pdf"):
        url += f"#page={page}"
    return url


_PAGE_REF = r"[^\n()\[\]]{0,20}?\b(?:pp?|S|Seiten?)\.?\s*(\d+)"


def cited_pages(answer: str, paths: list[str]) -> list[tuple[str, int | None]]:
    """(path, page) for each document the answer cites as e.g. "(theorie1.pdf, p. 12)"
    or "BScPhysik.pdf, S. 4", in order of appearance. A document named without a
    page gives (path, None). Matches the full path or the file name."""
    found: list[tuple[int, str, int | None]] = []
    for path in paths:
        name = re.escape(Path(path).name)
        full = re.escape(path)
        named = False
        for m in re.finditer(f"(?:{full}|{name})(?:{_PAGE_REF})?", answer):
            named = True
            if m.group(1):
                found.append((m.start(), path, int(m.group(1))))
        if named and not any(p == path for _, p, _ in found):
            found.append((answer.find(Path(path).name), path, None))
    seen: set[tuple[str, int | None]] = set()
    result = []
    for _, path, page in sorted(found, key=lambda f: f[0]):
        if (path, page) not in seen:
            seen.add((path, page))
            result.append((path, page))
    return result
