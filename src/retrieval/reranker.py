"""
Cross-encoder reranker — optional precision stage after hybrid retrieval.

Adapted from the rag-eval-service prototype. The hybrid retriever (BM25 +
dense + RRF) is good at *recall* (finding the right chunk somewhere in the
top-K), but RRF fuses on rank position only, so it can leave a genuinely
better chunk a few slots below a worse one. A cross-encoder scores each
(query, chunk_text) pair jointly — far more accurate than fusing two
independent rankers, at the cost of being too slow to run over the whole
corpus (hence: rerank only the top `candidate_k` hybrid results, not
everything).

Bug fixed vs. the rag-eval-service version: that version re-matched chunks
by looking up `corpus_texts.index(text)`, which silently returns the wrong
chunk whenever two chunks have identical text (common with repeated
headers/boilerplate). Here we always carry the chunk dict itself through
scoring, keyed by its real `chunk_id` — no text-based re-lookup, so there's
nothing to get wrong.
"""

from typing import List, Dict


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder
        self.model_name = model_name
        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, results: List[Dict], top_k: int = 5) -> List[Dict]:
        """
        results: list of dicts shaped like {"chunk": {...}, "score": float, "method": str}
        as returned by HybridRetriever.retrieve() — usually its candidate_k output,
        not just top_k, so the reranker has real work to do.

        Returns the same shape, re-sorted by cross-encoder relevance, with the
        original hybrid score preserved under "hybrid_score" and the new
        cross-encoder score under "score".
        """
        if not results:
            return []

        pairs = [(query, item["chunk"]["chunk_text"]) for item in results]
        ce_scores = self._model.predict(pairs)

        rescored = []
        for item, ce_score in zip(results, ce_scores):
            rescored.append({
                **item,
                "hybrid_score": item.get("score"),
                "score": float(ce_score),
                "method": "cross_encoder_rerank",
            })

        rescored.sort(key=lambda x: x["score"], reverse=True)
        return rescored[:top_k]
