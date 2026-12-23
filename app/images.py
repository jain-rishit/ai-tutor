"""Match question and answer to diagram captions, never to filenames."""

import json
import re
from functools import lru_cache

from . import config as C
from . import llm


def load_images():
    items = json.loads((C.ROOT / "data/images.json").read_text(encoding="utf8"))
    for item in items:
        if not (C.STATIC / "images" / item["filename"]).is_file():
            raise FileNotFoundError(item["filename"])
        item["url"] = "/static/images/" + item["filename"]
    return items


ITEMS = load_images()


@lru_cache(maxsize=2)
def image_index(model_key):
    return llm.embed(
        [f"{i['title']}. {', '.join(i['keywords'])}. {i['description']}" for i in ITEMS]
    )


def is_sound_chapter(chunks):
    text = " ".join(c["text"].lower() for c in chunks)
    return "sound" in text and any(
        term in text for term in ("vibrat", "echo", "frequency", "wave")
    )


def keyword_hits(item, question):
    return sum(
        bool(re.search(r"\b" + re.escape(kw) + r"\b", question, re.IGNORECASE))
        for kw in item["keywords"]
    )


def matching_caption(question, query_vector, model_key):
    """Supply diagram facts only on a direct subject match, e.g. sitar."""
    similarity = image_index(model_key) @ query_vector
    candidates = [
        (score, item)
        for score, item in zip(similarity, ITEMS)
        if score >= 0.70 and keyword_hits(item, question)
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda pair: pair[0])[1]


def best_image(question, query_vector, answer, model_key):
    vectors = image_index(model_key)
    answer_vector = llm.embed([answer[:500]], query=True)[0]
    scores = 0.6 * (vectors @ query_vector) + 0.4 * (vectors @ answer_vector)
    for i, item in enumerate(ITEMS):
        scores[i] += 0.03 * min(keyword_hits(item, question), 2)
    winner = int(scores.argmax())
    return ITEMS[winner], float(scores[winner])
