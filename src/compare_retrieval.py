"""
Phase 3 comparison: run the same question through naive dense-only retrieval
and through hybrid (dense + BM25 + rerank) retrieval, side by side, so the
difference is visible rather than theoretical.

Usage:
    python src/compare_retrieval.py "your question"
"""

import sys

from retrieve import hybrid_retrieve
from store import get_collection, get_embedding_model

TOP_K = 3


def naive_dense_retrieve(collection, query_embedding, top_k):
    results = collection.query(query_embeddings=[query_embedding], n_results=top_k)
    return list(zip(results["ids"][0], results["documents"][0], results["metadatas"][0]))


def print_results(label, results):
    print(f"\n--- {label} ---")
    for i, (chunk_id, chunk, meta) in enumerate(results, 1):
        preview = chunk.replace("\n", " ")[:150]
        print(f"[{i}] ({meta['source']}, page {meta['page']}) {preview}...")


def main():
    if len(sys.argv) != 2:
        print('Usage: python src/compare_retrieval.py "your question"')
        sys.exit(1)

    question = sys.argv[1]

    query_embedding = get_embedding_model().encode([question]).tolist()[0]
    collection = get_collection()

    if collection.count() == 0:
        print("No documents found. Run ingest.py first.")
        sys.exit(1)

    naive_results = naive_dense_retrieve(collection, query_embedding, TOP_K)
    hybrid_results = hybrid_retrieve(collection, question, query_embedding, top_k=TOP_K)

    print(f"Question: {question}")
    print_results("Naive (dense embeddings only)", naive_results)
    print_results("Hybrid (dense + BM25, RRF-fused, cross-encoder re-ranked)", hybrid_results)


if __name__ == "__main__":
    main()
