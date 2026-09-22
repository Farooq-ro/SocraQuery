"""Diagnostic script for the semantic context layer.

Run from the project root:

    .\\venv\\Scripts\\python.exe tests\\diag_semantic_context.py

Optional arguments:

    .\\venv\\Scripts\\python.exe tests\\diag_semantic_context.py path\\to\\document.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm import get_default_embedding_model
from semantic_context import build_semantic_context


DEFAULT_QUERIES = (
    "Types of Digital Data",
    "Evolution of Big Data",
    "Applications of Big Data",
)


def _resolve_pdf_path(argument: str | None) -> Path:
    if argument:
        return Path(argument)

    candidates = (
        PROJECT_ROOT / "data" / "source" / "document.pdf",
        PROJECT_ROOT / "sample.pdf",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "No sample PDF found. Pass a PDF path or place one at "
        "data/source/document.pdf or sample.pdf."
    )


def _print_chunk_preview(chunk, limit: int = 220) -> None:
    text = chunk.text.replace("\n", " ")
    if len(text) > limit:
        text = text[:limit] + "..."
    print(
        f"  {chunk.chunk_id} | pages {chunk.page_start}-{chunk.page_end} | "
        f"order {chunk.document_start_order}-{chunk.document_end_order} | "
        f"blocks={len(chunk.block_ids)} | heading={chunk.heading_text!r}"
    )
    print(f"    {text.encode('ascii', errors='replace').decode('ascii')}")


def _print_search_results(results) -> None:
    if not results:
        print("  (no embedded results)")
        return
    for item in results:
        preview = item.text.replace("\n", " ")
        if len(preview) > 180:
            preview = preview[:180] + "..."
        print(
            f"  score={item.similarity_score:.4f} | {item.chunk_id} | "
            f"pages {item.page_start}-{item.page_end} | "
            f"order {item.document_start_order} | heading={item.heading_text!r}"
        )
        print(f"    {preview.encode('ascii', errors='replace').decode('ascii')}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose semantic context retrieval.")
    parser.add_argument("pdf", nargs="?", help="Path to a PDF document")
    parser.add_argument("--top-k", type=int, default=3, help="Results per query")
    args = parser.parse_args()

    pdf_path = _resolve_pdf_path(args.pdf)
    print(f"PDF: {pdf_path}")
    print(f"Embedding model: {get_default_embedding_model()}")
    print()

    context = build_semantic_context(pdf_path)
    chunks = context.all_chunks()
    index = context.index

    print(f"Chunks built: {len(chunks)}")
    print(f"Embedded chunks: {len(index.embedded_entries())}")
    print(f"Failed embeddings: {len(index.failed_embeddings())}")
    print()

    print("Representative chunks:")
    for chunk in chunks[:5]:
        _print_chunk_preview(chunk)
    if len(chunks) > 5:
        print(f"  ... and {len(chunks) - 5} more")
    print()

    for query in DEFAULT_QUERIES:
        print(f"Query: {query!r}")
        ranked = context.search(query, top_k=args.top_k)
        ordered = context.search_in_document_order(query, top_k=args.top_k)
        print("  Relevance-ranked:")
        _print_search_results(ranked)
        print("  Document-ordered:")
        _print_search_results(ordered)
        print()

    print("All chunks remain available after retrieval:")
    print(f"  total_chunks={len(context.all_chunks())}")
    print("  retrieval only filters results; it does not delete source chunks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
