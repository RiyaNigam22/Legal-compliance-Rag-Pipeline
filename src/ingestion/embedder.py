"""
Embedding generation layer.

Provides a pluggable interface with two implementations:
- SentenceTransformerEmbedder: the REAL embedder. Use this on your laptop,
  where huggingface.co is reachable and model weights can be downloaded.
- MockDeterministicEmbedder: TESTING ONLY. Used inside network-restricted
  sandboxes to verify pipeline wiring (storage, retrieval, logging) without
  downloading real model weights. It has NO semantic understanding — never
  use it to judge retrieval quality, only to confirm the code runs end to end.
"""

import hashlib
import struct
from abc import ABC, abstractmethod


class BaseEmbedder(ABC):
    @abstractmethod
    def embed(self, texts: list) -> list:
        ...

    @property
    @abstractmethod
    def model_name(self) -> str:
        ...


class SentenceTransformerEmbedder(BaseEmbedder):
    """Real embedder. Requires `pip install sentence-transformers` and internet
    access to huggingface.co on first run (downloads ~90MB, then cached locally)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self._model_name = model_name
        self._model = SentenceTransformer(model_name)

    def embed(self, texts):
        return self._model.encode(texts, normalize_embeddings=True).tolist()

    @property
    def model_name(self):
        return self._model_name


class MockDeterministicEmbedder(BaseEmbedder):
    """
    Testing-only embedder. Produces a deterministic, fixed-length vector
    from a SHA-256 hash of each text, so identical text always yields the
    identical vector (needed for reproducible pipeline tests) — but the
    vector carries no semantic meaning whatsoever.
    """

    def __init__(self, dim: int = 32):
        self.dim = dim

    def embed(self, texts):
        vectors = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            # Repeat the digest until we have enough bytes for `dim` floats
            extended = (digest * ((self.dim * 2 // len(digest)) + 1))[: self.dim * 2]
            floats = []
            for i in range(self.dim):
                val = struct.unpack("H", extended[i * 2: i * 2 + 2])[0]
                floats.append((val / 65535.0) * 2 - 1)  # scale to [-1, 1]
            vectors.append(floats)
        return vectors

    @property
    def model_name(self):
        return "mock-deterministic-v1-TESTING-ONLY"
