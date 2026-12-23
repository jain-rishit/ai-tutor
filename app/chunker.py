"""Build overlapping, page-traceable windows within each numbered section."""

import re

from . import config as C

HEADING = re.compile(r"^\d{1,2}\.\d+(?:\.\d+)*\s+[A-Za-z][^?!]{2,75}$")
SENTENCE = re.compile(r"(?<!Fig\.)(?<=[.?!])\s+(?=[A-Z0-9•(])")


def _sections(pages):
    section = "Introduction"
    sentences = []
    for page in pages:
        paragraph = []
        for line in [*page["text"].splitlines(), ""]:
            if (
                line
                and not HEADING.fullmatch(line)
                and line not in {"Chapter summary", "Exercises"}
            ):
                paragraph.append(line)
                continue
            if paragraph:
                text = " ".join(paragraph)
                sentences.extend((s, page["page"]) for s in SENTENCE.split(text))
                paragraph.clear()
            if line:
                if sentences:
                    yield section, sentences
                section, sentences = line, []
    if sentences:
        yield section, sentences


def chunk_pages(pages, target_words=C.CHUNK_WORDS, overlap_words=C.OVERLAP):
    if not 0 <= overlap_words < target_words:
        raise ValueError("Overlap must be smaller than the chunk size.")
    chunks = []
    for section, sentences in _sections(pages):
        # Each token keeps its own page, including the overlapping tail.
        words, ends = [], set()
        for sentence, page in sentences:
            words.extend((word, page) for word in sentence.split())
            ends.add(len(words))
        start = 0
        while start < len(words):
            limit = min(start + target_words, len(words))
            # Prefer a sentence end in the last quarter, otherwise split a long run.
            floor = start + max(overlap_words + 1, target_words * 3 // 4)
            end = next((i for i in range(limit, floor - 1, -1) if i in ends), limit)
            window = words[start:end]
            chunks.append(
                {
                    "id": f"c{len(chunks):03d}",
                    "section": section,
                    "pages": sorted({page for _, page in window}),
                    "text": " ".join(word for word, _ in window),
                }
            )
            if end == len(words):
                break
            start = end - overlap_words
    return chunks
