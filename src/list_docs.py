"""
Phase 5 utility: list every distinct document currently ingested in ChromaDB,
with its chunk count and page range. Useful before writing a document-scoped
or cross-document query.

Usage:
    python src/list_docs.py
"""

from store import get_pages_by_source


def main():
    by_source = get_pages_by_source()
    if not by_source:
        print("No documents ingested yet. Run ingest.py first.")
        return

    print(f"{len(by_source)} document(s) ingested:\n")
    for source, pages in sorted(by_source.items()):
        print(f"  {source} — {len(pages)} chunk(s), pages {min(pages)}-{max(pages)}")


if __name__ == "__main__":
    main()
