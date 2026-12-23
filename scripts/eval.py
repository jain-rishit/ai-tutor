"""Evaluate decisions, simple answer checks and exact diagram matches."""

import argparse
import json

from app import config as C
from app import rag

from .calibrate import matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", nargs="?", default=C.SAMPLE)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    topic, info = rag.prepare(args.pdf)
    gold = json.loads((C.ROOT / "tests/golden.json").read_text())
    print(info, f"{C.CHUNK_WORDS=} {C.MIN_SIM=} {C.IMG_MIN_SIM=}")
    gates = words = diagrams = positives = 0
    for case in gold:
        r = rag.answer(case["q"], topic)
        image_id = (r["image"] or {}).get("id")
        accepted = not case.get("expect_refusal", False)
        gate_ok = accepted == r["grounded"]
        img_ok = image_id == case["expect_image"]
        word_ok = r["grounded"] and all(
            matches(r["answer"], w) for w in case.get("expect_words", [])
        )
        gates += gate_ok
        diagrams += img_ok
        positives += accepted
        words += accepted and word_ok
        passed = gate_ok and img_ok and (not accepted or word_ok)
        scores = [
            round(r["debug"].get(key) or 0, 3) for key in ("top_score", "image_score")
        ]
        print("OK" if passed else "CHECK", scores, image_id, case["q"])
        if args.verbose or not passed:
            print(" ", r["answer"], [s["chunk"] for s in r["sources"]])
    print(
        f"Answer/refusal {gates}/{len(gold)} | expected words {words}/{positives} | image {diagrams}/{len(gold)}"
    )


if __name__ == "__main__":
    main()
