"""
What every script shares: where documents are stored, and the embedding model.
Loading the model takes seconds, so it is loaded once and reused.
"""

from functools import lru_cache
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

# Fixed to the project folder, so running a script from elsewhere finds the same documents
CHROMA_DIR = str(Path(__file__).resolve().parent.parent / "chroma_db")
COLLECTION_NAME = "documents"


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer("all-MiniLM-L6-v2")


def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_or_create_collection(COLLECTION_NAME)


def get_pages_by_source() -> dict[str, list[int]]:
    """Each ingested document, with the page number of every chunk it has."""
    by_source: dict[str, list[int]] = {}
    for meta in get_collection().get(include=["metadatas"])["metadatas"]:
        by_source.setdefault(meta["source"], []).append(meta["page"])
    return by_source
