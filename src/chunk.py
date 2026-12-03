"""Split extracted sections into overlapping chunks.

There is no tokenizer here: token counts are estimated as words / 0.75,
which is close enough for English and a bit generous for German. Each chunk
remembers the page range it came from so search results can cite pages.
"""
from dataclasses import dataclass

from src.extract import Section

WORDS_PER_TOKEN = 0.75


@dataclass
class Chunk:
    ord: int
    text: str
    page_start: int | None
    page_end: int | None


def chunk_sections(sections: list[Section], max_tokens: int, overlap_tokens: int) -> list[Chunk]:
    size = max(1, int(max_tokens * WORDS_PER_TOKEN))
    overlap = min(int(overlap_tokens * WORDS_PER_TOKEN), size - 1)
    step = size - overlap

    words: list[tuple[str, int | None]] = [
        (w, page) for page, text in sections for w in text.split()
    ]
    chunks: list[Chunk] = []
    start = 0
    while start < len(words):
        window = words[start : start + size]
        chunks.append(
            Chunk(
                ord=len(chunks),
                text=" ".join(w for w, _ in window),
                page_start=window[0][1],
                page_end=window[-1][1],
            )
        )
        if start + size >= len(words):
            break
        start += step
    return chunks
