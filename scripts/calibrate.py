"""Measure retrieval independently from answer generation."""

import argparse
import json

import numpy as np

from app import chunker, extract, llm
from app import config as C


def matches(text, pattern):
    return any(term.lower() in text.lower() for term in pattern.split("|"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", nargs="?", default=C.SAMPLE)
    args = parser.parse_args()
    pages, total = extract.extract_document(args.pdf)
    gold = json.loads((C.ROOT / "tests/golden.json").read_text())
    # Use a separate set for the similarity cut-off.
    inside = [
        "How is sound produced?",
        "What is frequency?",
        "What is an echo?",
        "What are the uses of ultrasound?",
        "Why can't sound travel in a vacuum?",
        "Why do vocal cords vibrate?",
        "What is amplitude?",
    ]
    outside = [
        "Who is the president of Brazil?",
        "How to plant a tree?",
        "Define gravity.",
        "Give me a pasta recipe.",
        "Which is the largest planet?",
        "What is a database?",
    ]
    cases = [g for g in gold if g.get("evidence")]
    questions = inside + outside + [g["q"] for g in cases]
    queries = llm.embed(questions, query=True)
    print(
        f"{len(pages)} unique text pages of {total} PDF pages, {queries.shape[1]} dimensions"
    )
    for size in [80, 140, 250]:
        chunks = chunker.chunk_pages(pages, size)
        vectors = llm.embed([c["text"] for c in chunks])
        scores = queries @ vectors.T
        best = scores.max(axis=1)
        low, high = (
            min(best[: len(inside)]),
            max(best[len(inside) : len(inside) + len(outside)]),
        )
        print(
            f"\n{size} words, {len(chunks)} chunks. Lowest in {low:.3f}, highest out {high:.3f}"
        )
        print(
            f"Midpoint {(low + high) / 2:.3f}"
            if low > high
            else "Overlapping ranges. Inspect the misses."
        )
        if size == C.CHUNK_WORDS:
            for q, score in zip(inside + outside, best):
                print(f" {score:.3f}  {q}")
        hits = []
        for row, g in zip(scores[-len(cases) :], cases):
            top = np.argsort(-row)[: C.TOP_K]
            ok = any(matches(chunks[i]["text"], g["evidence"]) for i in top)
            hits.append(ok)
            if not ok:
                print(f" Miss: {g['q']} ({row.max():.3f})")
        print(f"Evidence in top {C.TOP_K}: {sum(hits)}/{len(cases)}")


if __name__ == "__main__":
    main()
