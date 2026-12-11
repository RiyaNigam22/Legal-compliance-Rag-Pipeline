"""
Chroma vector store wrapper.

Stores chunks with their embeddings and metadata (section number,
document id) matching the CHUNK/EMBEDDING entities from the project's
ERD (erd_data_dictionary.md). We always supply our own embeddings
(embedding_function=None) rather than relying on Chroma's built-in
default embedder, so exactly one model is used consistently across
ingestion and retrieval.
"""

import chromadb
from pathlib import Path


class VectorStore:
    def __init__(
        self,
        persist_path: str = "corpus/processed/chroma_db",
        collection_name: str = "dpdp_chunks",
    ):
        Path(persist_path).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_path)
        self.collection = self.client.get_or_create_collection(
            collection_name, embedding_function=None
        )

    def upsert_chunks(self, chunks: list, embeddings: list, sections_by_id: dict):
        """
        chunks: list of chunk dicts from chunker.py
        embeddings: list of embedding vectors, same order/length as chunks
        sections_by_id: {section_id: section_dict} for metadata lookup
        """
        assert len(chunks) == len(embeddings), "chunks and embeddings must be the same length"

        ids, documents, metadatas = [], [], []
        for chunk in chunks:
            section = sections_by_id.get(chunk["section_id"], {})
            ids.append(chunk["chunk_id"])
            documents.append(chunk["chunk_text"])
            metadatas.append({
                "section_id": chunk["section_id"],
                "section_number": section.get("section_number", ""),
                "document_id": section.get("document_id", ""),
                "chunk_order": chunk["chunk_order"],
            })

        self.collection.upsert(
            ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas
        )

    def query(self, query_embedding: list, n_results: int = 5):
        return self.collection.query(query_embeddings=[query_embedding], n_results=n_results)

    def count(self):
        return self.collection.count()
