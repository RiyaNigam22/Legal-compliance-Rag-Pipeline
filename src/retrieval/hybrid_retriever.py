"""
Hybrid retriever.

Merges BM25 (lexical) and dense (semantic) retrieval results using
Reciprocal Rank Fusion (RRF) — a simple, well-established method for
combining differently-scaled ranked lists (BM25 scores and cosine
similarities live on completely different numeric scales, so averaging
them directly would be meaningless; RRF sidesteps this by fusing on
RANK position instead of raw score).
"""


def reciprocal_rank_fusion(result_lists: list, k: int = 60):
    """
    result_lists: list of ranked result lists, each item a dict shaped like
    {"chunk": {...with "chunk_id"...}, "score": float, "method": str}
    Returns a single merged, re-ranked list, highest fused score first.
    """
    fused_scores = {}
    chunk_lookup = {}

    for results in result_lists:
        for rank, item in enumerate(results):
            chunk_id = item["chunk"]["chunk_id"]
            fused_scores.setdefault(chunk_id, 0.0)
            fused_scores[chunk_id] += 1.0 / (k + rank + 1)
            chunk_lookup[chunk_id] = item["chunk"]

    ranked = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
    return [
        {"chunk": chunk_lookup[chunk_id], "score": score, "method": "hybrid"}
        for chunk_id, score in ranked
    ]


class HybridRetriever:
    def __init__(self, bm25_retriever, dense_retriever):
        self.bm25 = bm25_retriever
        self.dense = dense_retriever

    def retrieve(self, query: str, top_k: int = 5, candidate_k: int = 20):
        bm25_results = self.bm25.retrieve(query, top_k=candidate_k)
        dense_results = self.dense.retrieve(query, top_k=candidate_k)
        fused = reciprocal_rank_fusion([bm25_results, dense_results])
        return fused[:top_k]
