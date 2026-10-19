"""Path guard: every file the agent touches must resolve inside the docs root.

Symlinks are resolved before the check, so a link inside docs/ that points
outside it is rejected too.
"""
from pathlib import Path


class PathOutsideSandbox(PermissionError):
    pass


def resolve_doc_path(docs_root: Path, user_path: str) -> Path:
    root = Path(docs_root).resolve()
    candidate = (root / user_path).resolve()
    if not candidate.is_relative_to(root):
        raise PathOutsideSandbox(f"path escapes the docs folder: {user_path!r}")
    if not candidate.is_file():
        raise FileNotFoundError(f"no such document: {user_path!r}")
    return candidate
