"""
Phase 2 ingestion: load a .txt or .pdf document, chunk it paragraph-by-paragraph
(never splitting a paragraph mid-sentence unless it's longer than one chunk on
its own), embed the chunks, and store them in a local ChromaDB collection.

Each chunk keeps track of which page it came from — this is what Phase 4
(paragraph-level citations) will build on.

Usage:
    python src/ingest.py data/sample.txt
    python src/ingest.py ai_project_ideas_clean.pdf
"""

import re
import sys
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from store import COLLECTION_NAME, get_collection, get_embedding_model

CHUNK_SIZE = 500  # target characters per chunk


def load_pages(doc_path: Path) -> list[tuple[int, str]]:
    """Return a list of (page_number, page_text). Page numbers start at 1."""
    if doc_path.suffix.lower() == ".pdf":
        try:
            reader = PdfReader(doc_path)
            return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
        except PyPdfError as e:
            raise ValueError(f"{doc_path.name} could not be read as a PDF: {e}") from e
    # Plain text has no real page concept, so treat the whole file as page 1.
    # utf-8-sig drops the invisible marker Windows Notepad adds, and a stray byte
    # from an older encoding becomes "\ufffd" instead of stopping the whole file.
    return [(1, doc_path.read_text(encoding="utf-8-sig", errors="replace"))]


def split_into_paragraphs(page_text: str) -> list[str]:
    # Blank lines are the cheapest real structural signal we have without a
    # layout-aware parser — this is what keeps "Section 3: Expense..." together
    # with its own paragraph instead of fusing it onto the previous one.
    raw_paragraphs = re.split(r"\n\s*\n", page_text)
    return [p.strip() for p in raw_paragraphs if p.strip()]


def split_long_paragraph(paragraph: str, chunk_size: int) -> list[str]:
    """Split at the last sentence end that fits, or at a space, and inside a
    word only when a single word is longer than a whole chunk."""
    parts = []
    while len(paragraph) > chunk_size:
        window = paragraph[: chunk_size + 1]
        sentence_ends = [m.end() for m in re.finditer(r"[.!?;](?=\s)", window)]
        spaces = [m.start() for m in re.finditer(r"\s", window)]
        # A sentence that ends very early would leave a tiny chunk, so skip it
        cut = next((end for end in reversed(sentence_ends) if end > chunk_size // 3), None)
        cut = cut or (spaces[-1] if spaces and spaces[-1] > 0 else chunk_size)
        parts.append(paragraph[:cut].strip())
        paragraph = paragraph[cut:].strip()
    if paragraph:
        parts.append(paragraph)
    return parts


def pack_paragraphs_into_chunks(paragraphs: list[str], chunk_size: int) -> list[str]:
    """Greedily fill chunks with whole paragraphs. A paragraph is only split if
    it's longer than chunk_size on its own — chunking never cuts a normal
    paragraph in half."""
    chunks = []
    current = ""

    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(split_long_paragraph(paragraph, chunk_size))
            continue

        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) > chunk_size:
            chunks.append(current)
            current = paragraph
        else:
            current = candidate

    if current:
        chunks.append(current)

    return chunks


def ingest_document(doc_path: Path) -> int:
    """Ingest one document into the shared ChromaDB collection, replacing any
    earlier version with the same filename. Returns the number of chunks stored.
    Shared by the CLI and the Streamlit UI so both go through the exact same
    chunking/embedding logic. Raises ValueError if the document has no readable text."""
    chunks: list[str] = []
    page_numbers: list[int] = []
    for page_number, page_text in load_pages(doc_path):
        paragraphs = split_into_paragraphs(page_text)
        page_chunks = pack_paragraphs_into_chunks(paragraphs, CHUNK_SIZE)
        chunks.extend(page_chunks)
        page_numbers.extend([page_number] * len(page_chunks))

    if not chunks:
        raise ValueError(
            f"{doc_path.name} has no text to read. A scanned PDF needs text recognition (OCR) first."
        )

    embeddings = get_embedding_model().encode(chunks).tolist()

    # The full filename keeps report.txt and report.pdf apart
    ids = [f"{doc_path.name}-{i}" for i in range(len(chunks))]
    metadatas = [
        {"source": doc_path.name, "chunk_index": i, "page": page_numbers[i]}
        for i in range(len(chunks))
    ]

    # Remove the old version first. Overwriting alone would leave its last
    # chunks behind whenever the new version is shorter.
    collection = get_collection()
    collection.delete(where={"source": doc_path.name})
    collection.upsert(ids=ids, documents=chunks, embeddings=embeddings, metadatas=metadatas)

    return len(chunks)


def main():
    if len(sys.argv) != 2:
        print("Usage: python src/ingest.py <path-to-document>")
        sys.exit(1)

    doc_path = Path(sys.argv[1])
    print(f"Splitting '{doc_path.name}'...")

    try:
        num_chunks = ingest_document(doc_path)
    except (OSError, ValueError) as e:
        print(e)
        sys.exit(1)
    print(f"Stored {num_chunks} chunks in ChromaDB collection '{COLLECTION_NAME}'.")


if __name__ == "__main__":
    main()
