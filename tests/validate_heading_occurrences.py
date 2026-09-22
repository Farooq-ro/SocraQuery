"""Validation for high-recall heading detection and LLM candidate selection."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from headingdirectory import _collect_heading_candidates, detect_headings
from headingsclassifier import _ordered_candidates
from pdfprocess import extract_document_layout


def main() -> None:
    pdf = PROJECT_ROOT / "data" / "source" / "document.pdf"
    layout = extract_document_layout(pdf)
    raw = _collect_heading_candidates(layout)
    headings = detect_headings(pdf, layout)
    llm_candidates = _ordered_candidates(headings)

    print("1. Raw candidates:", len(raw))
    print("2. Canonical headings:", len(headings))
    print("3. Score distribution:", dict(sorted(Counter(h["score"] for h in headings).items())))
    print("4. Sent to LLM:", len(llm_candidates))
    print("5. Strong (score>=5):", sum(1 for h in headings if h["score"] >= 5))
    print("6. LLM input equals canonical headings:", len(llm_candidates) == len(headings))
    print()
    print("7. Legitimate headings included for the LLM:")
    needles = (
        "Introduction to BigData",
        "Key Characteristics (The 5 Vs)",
        "Definition of BigData",
        "Evolution of Big data",
        "Big Data 1.0",
    )
    for needle in needles:
        match = next((item for item in llm_candidates if needle.lower() in item["text"].lower()), None)
        if match:
            print(
                f"  score={match['score']} page={match['page']} "
                f"{match['text'][:75]}"
            )
    print()
    unit = next(item for item in headings if item["text"] == "UNIT-1")
    print("8. Physical location check (UNIT-1):", unit["page"], unit["block_id"], unit["score"])


if __name__ == "__main__":
    main()
