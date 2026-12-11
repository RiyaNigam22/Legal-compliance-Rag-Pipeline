"""
End-to-end test for the ingestion + retrieval pipeline.

Uses MockDeterministicEmbedder so this test can run anywhere, including
network-restricted environments — it verifies that all the wiring
(chunking -> embedding -> storage -> BM25 -> dense -> hybrid fusion)
works correctly. It does NOT verify real retrieval quality, since the
mock embedder has no semantic understanding. Re-run this same script
with SentenceTransformerEmbedder on a machine with internet access to
verify real retrieval quality.
"""

import sys
import shutil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingestion.chunker import process_document
from src.ingestion.embedder import MockDeterministicEmbedder
from src.ingestion.vector_store import VectorStore
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.hybrid_retriever import HybridRetriever


def run():
    test_db_path = "corpus/processed/chroma_db_test"
    shutil.rmtree(test_db_path, ignore_errors=True)

    print("=" * 60)
    print("STEP 1: Chunking")
    print("=" * 60)
    sections, chunks = process_document(
        "corpus/raw/dpdp_act_2023.txt", document_id="dpdp_act_2023"
    )
    sections_by_id = {s["section_id"]: s for s in sections}
    print(f"Parsed {len(sections)} sections -> {len(chunks)} chunks\n")

    print("=" * 60)
    print("STEP 2: Embedding (MOCK — testing wiring only, not quality)")
    print("=" * 60)
    embedder = MockDeterministicEmbedder(dim=32)
    texts = [c["chunk_text"] for c in chunks]
    embeddings = embedder.embed(texts)
    print(f"Generated {len(embeddings)} embeddings, dim={len(embeddings[0])}\n")

    print("=" * 60)
    print("STEP 3: Storage (Chroma)")
    print("=" * 60)
    store = VectorStore(persist_path=test_db_path, collection_name="test_chunks")
    store.upsert_chunks(chunks, embeddings, sections_by_id)
    print(f"Stored chunk count in Chroma: {store.count()}\n")
    assert store.count() == len(chunks), "Mismatch between chunks created and chunks stored!"

    print("=" * 60)
    print("STEP 4: BM25 retrieval (real — keyword matching works without any model)")
    print("=" * 60)
    bm25 = BM25Retriever(chunks)
    query = "What are the obligations of a Data Fiduciary regarding data breach?"
    bm25_results = bm25.retrieve(query, top_k=3)
    for r in bm25_results:
        section_num = sections_by_id[r["chunk"]["section_id"]]["section_number"]
        print(f"  [BM25 score={r['score']:.2f}] Section {section_num}: {r['chunk']['chunk_text'][:80]}...")
    print()

    print("=" * 60)
    print("STEP 5: Dense retrieval (mock embeddings — verifies wiring, not quality)")
    print("=" * 60)
    dense = DenseRetriever(store, embedder)
    dense_results = dense.retrieve(query, top_k=3)
    for r in dense_results:
        print(f"  [Dense score={r['score']:.2f}] {r['chunk'].get('section_number', '?')}: {r['chunk']['chunk_text'][:80]}...")
    print()

    print("=" * 60)
    print("STEP 6: Hybrid retrieval (Reciprocal Rank Fusion)")
    print("=" * 60)
    hybrid = HybridRetriever(bm25, dense)
    hybrid_results = hybrid.retrieve(query, top_k=3)
    for r in hybrid_results:
        cid = r["chunk"]["chunk_id"]
        print(f"  [Hybrid score={r['score']:.4f}] chunk_id={cid[:8]}... {r['chunk']['chunk_text'][:80]}...")
    print()

    print("=" * 60)
    print("ALL STEPS COMPLETED SUCCESSFULLY")
    print("=" * 60)
    print("\nNOTE: BM25 results above are REAL and meaningful (keyword-based).")
    print("Dense/Hybrid results are only verifying that the code runs correctly —")
    print("they will become semantically meaningful once you run this with a")
    print("real SentenceTransformerEmbedder on your laptop.")


if __name__ == "__main__":
    run()
