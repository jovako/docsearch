from src.chunk import chunk_sections


def words(n, prefix="w"):
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_empty_input_gives_no_chunks():
    assert chunk_sections([], 100, 10) == []
    assert chunk_sections([(1, "   \n ")], 100, 10) == []


def test_short_text_is_one_chunk():
    chunks = chunk_sections([(None, "hello world")], 100, 10)
    assert len(chunks) == 1
    assert chunks[0].text == "hello world"


def test_chunks_overlap_and_cover_everything():
    # max_tokens=40 -> 30 words per chunk, overlap 8 tokens -> 6 words
    chunks = chunk_sections([(None, words(100))], 40, 8)
    texts = [c.text.split() for c in chunks]
    assert all(len(t) <= 30 for t in texts)
    assert texts[0][-6:] == texts[1][:6]
    covered = {w for t in texts for w in t}
    assert covered == set(words(100).split())
    assert [c.ord for c in chunks] == list(range(len(chunks)))


def test_page_ranges_follow_the_source():
    sections = [(1, words(20, "a")), (2, words(20, "b")), (3, words(20, "c"))]
    chunks = chunk_sections(sections, 40, 0)  # 30 words, no overlap
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 2)
    assert (chunks[1].page_start, chunks[1].page_end) == (2, 3)


def test_overlap_larger_than_chunk_still_terminates():
    chunks = chunk_sections([(None, words(50))], 10, 100)
    assert chunks and chunks[-1].text.split()[-1] == "w49"
