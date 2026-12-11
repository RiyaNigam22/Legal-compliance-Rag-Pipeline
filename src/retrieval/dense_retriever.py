"""
Dense (embedding-based) retriever.

Queries the Chroma vector store using the SAME embedding model that was
used at ingestion time — this consistency is essential; querying with a
different model than the one used to embed the corpus will silently
produce meaningless results.
"""


class DenseRetriever:
    def __init__(self, vector_store, embedder):
        self.vector_store = vector_store
        self.embedder = embedder

    def retrieve(self, query: str, top_k: int = 5):
        query_embedding = self.embedder.embed([query])[0]
        results = self.vector_store.query(query_embedding, n_results=top_k)

        retrieved = []
        docs = results.get("documents", [[]])[0]
        ids = results.get("ids", [[]])[0]
        distances = results.get("distances", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]

        for doc, cid, dist, meta in zip(docs, ids, distances, metadatas):
            similarity = 1 - dist  # Chroma's default distance is cosine distance
            chunk = {"chunk_id": cid, "chunk_text": doc, **meta}
            retrieved.append({"chunk": chunk, "score": float(similarity), "method": "dense"})

        return retrieved
