"""
BM25 (keyword-based) retriever.

Critical for legal text: exact terms like "Section 8(3)" or "Data
Fiduciary" must match precisely, which pure dense/semantic retrieval
can sometimes miss (embeddings capture meaning, not exact terminology).
This is the "lexical" half of the hybrid retrieval design.
"""

import re
from rank_bm25 import BM25Okapi


def _tokenize(text: str):
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


class BM25Retriever:
    def __init__(self, chunks: list):
        """chunks: list of chunk dicts, each with a 'chunk_text' field."""
        self.chunks = chunks
        self.corpus_tokens = [_tokenize(c["chunk_text"]) for c in chunks]
        self.bm25 = BM25Okapi(self.corpus_tokens)

    def retrieve(self, query: str, top_k: int = 5):
        query_tokens = _tokenize(query)
        scores = self.bm25.get_scores(query_tokens)
        ranked = sorted(
            zip(self.chunks, scores), key=lambda pair: pair[1], reverse=True
        )[:top_k]
        return [
            {"chunk": chunk, "score": float(score), "method": "bm25"}
            for chunk, score in ranked
            if score > 0
        ]
