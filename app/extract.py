"""Rebuild reading order for the supplied two-column chapter and simple PDFs."""

import re
from pathlib import Path

import pymupdf

NOISE = re.compile(
    r"^(?:Reprint\s+\d{4}[-–]\d{2,4}|SCIENCE|SOUND|OUND|Q|uestions?|[•_]+)$",
    re.IGNORECASE,
)


def _read_page(page):
    width, height = page.rect.width, page.rect.height
    blocks = [b for b in page.get_text("blocks") if b[6] == 0]
    # Only use column-major order if there are substantial blocks on both sides.
    left = any(b[2] <= width * 0.52 and len(b[4]) > 100 for b in blocks)
    right = any(b[0] >= width * 0.48 and len(b[4]) > 100 for b in blocks)
    # A wide summary below a pair of columns starts a new reading band.
    wide = [
        b[1]
        for b in blocks
        if b[2] - b[0] > 0.57 * width and len(b[4]) > 80 or "What\nyou have" in b[4]
    ]

    def order(b):
        column = int(left and right and b[0] >= width * 0.48)
        return sum(y <= b[1] for y in wide), column, round(b[1]), b[0]

    lines = []
    for block in sorted(blocks, key=order):
        for raw in block[4].splitlines():
            line = " ".join(raw.split())
            if not line or NOISE.fullmatch(line):
                continue
            if line.isdigit() and (block[1] > height * 0.9 or block[3] < height * 0.07):
                continue
            if lines and line == lines[-1]:
                continue
            if lines and lines[-1].endswith("-") and line[0].islower():
                lines[-1] = lines[-1][:-1] + line
            else:
                lines.append(line)
    text = "\n".join(lines)
    text = re.sub(r"Activity _+", "Activity ", text)
    text = re.sub(
        r"^(\d+\.\d+\.\d+ [A-Z ]+)\n([A-Z ]{3,})$", r"\1 \2", text, flags=re.MULTILINE
    )
    return text.replace("What\nyou have\nlearnt", "Chapter summary").replace(
        "11\nC hapter\n", ""
    )


def extract_document(pdf: bytes | str | Path):
    try:
        doc = (
            pymupdf.open(stream=pdf, filetype="pdf")
            if isinstance(pdf, bytes)
            else pymupdf.open(pdf)
        )
    except (RuntimeError, ValueError) as exc:
        raise ValueError("Cannot read this PDF. Try exporting it again.") from exc
    pages, seen = [], set()
    with doc:
        if doc.needs_pass:
            raise ValueError("Unlock this password-protected PDF first.")
        if len(doc) > 200:
            raise ValueError("Choose a single chapter of up to 200 pages.")
        count = len(doc)
        for number, page in enumerate(doc, start=1):
            text = _read_page(page)
            if text and text not in seen:
                pages.append({"page": number, "text": text})
                seen.add(text)
    if sum(len(p["text"]) for p in pages) < 80:
        raise ValueError(
            "No usable text found. Choose a text PDF. Scanned pages need OCR."
        )
    return pages, count


def extract_pages(pdf):
    return extract_document(pdf)[0]
