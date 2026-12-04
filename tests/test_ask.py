"""Question answering over the index, with fake embedder and chat model."""
import pytest

from src.ask import ask
from src.ingest import ingest
from src.store import Store
from tests.fakes import FakeChat, FakeEmbedder


@pytest.fixture
def indexed(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "cats.txt").write_text("Cats are small domesticated felines that purr and hunt mice.")
    (docs / "physics.md").write_text("The partition function determines the free energy of a system.")
    store = Store(tmp_path / "index.sqlite")
    emb = FakeEmbedder()
    ingest(docs, store, emb, max_tokens=500, overlap_tokens=60, log=lambda _: None)
    yield store, emb
    store.close()


def test_answer_comes_from_the_model_with_its_sources(indexed):
    store, emb = indexed
    chat = FakeChat("Cats purr [1].")
    a = ask(store, emb, chat, "Do felines purr?", top_k=2)
    assert a.text == "Cats purr [1]."
    assert a.sources[0].path == "cats.txt"


def test_prompt_numbers_the_excerpts_in_source_order(indexed):
    store, emb = indexed
    chat = FakeChat()
    a = ask(store, emb, chat, "Do felines purr?", top_k=2)
    system, user = chat.calls[0]
    assert system["role"] == "system" and "only" in system["content"]
    assert user["role"] == "user"
    # Excerpt [i] in the prompt must be sources[i-1], or the citations point to the wrong file.
    for i, hit in enumerate(a.sources, 1):
        assert f"[{i}] {hit.path}\n{hit.text}" in user["content"]
    assert user["content"].endswith("Question: Do felines purr?")


def test_empty_index_does_not_call_the_model(tmp_path):
    store = Store(tmp_path / "index.sqlite")
    chat = FakeChat()
    a = ask(store, FakeEmbedder(), chat, "anything", top_k=3)
    store.close()
    assert a.sources == [] and a.text == ""
    assert chat.calls == []
