import os
from pathlib import Path

import pytest

from src.safe_paths import PathOutsideSandbox, resolve_doc_path


@pytest.fixture
def sandbox(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "policy.pdf").write_text("pdf placeholder")
    (docs / "sub").mkdir()
    (docs / "sub" / "minutes.txt").write_text("minutes")
    secret = tmp_path / "secret.txt"
    secret.write_text("outside the sandbox")
    return docs, secret


def test_reads_file_inside_docs(sandbox):
    docs, _ = sandbox
    assert resolve_doc_path(docs, "policy.pdf") == (docs / "policy.pdf").resolve()


def test_reads_nested_file(sandbox):
    docs, _ = sandbox
    assert resolve_doc_path(docs, "sub/minutes.txt").name == "minutes.txt"


@pytest.mark.parametrize("bad", ["../secret.txt", "sub/../../secret.txt", "/etc/passwd"])
def test_rejects_traversal(sandbox, bad):
    docs, _ = sandbox
    with pytest.raises(PathOutsideSandbox):
        resolve_doc_path(docs, bad)


def test_rejects_symlink_escape(sandbox):
    docs, secret = sandbox
    link = docs / "link.txt"
    os.symlink(secret, link)
    with pytest.raises(PathOutsideSandbox):
        resolve_doc_path(docs, "link.txt")


def test_missing_file_raises_not_found(sandbox):
    docs, _ = sandbox
    with pytest.raises(FileNotFoundError):
        resolve_doc_path(docs, "nope.pdf")
