import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""
API smoke test.

Runs the full FastAPI app with:
- USE_MOCK_EMBEDDER=true, so no network call / model download is needed for
    embeddings (see .env / app/config.py)
- an isolated temporary CHROMA_DIR so CI tests never collide with a 384-dim
    production vector store on disk
- the generator monkeypatched to a stub, so no real LLM API key or network
    call is needed to verify the endpoints are wired correctly
"""

os.environ.setdefault("USE_MOCK_EMBEDDER", "true")
os.environ.setdefault("LLM_PROVIDER", "openrouter")
os.environ.setdefault("OPENROUTER_API_KEY", "test-key-not-used")
os.environ.setdefault("USE_RERANKER", "false")

from fastapi.testclient import TestClient
from app.config import settings
from app.main import app, state


def _stub_generate(query, retrieved_chunks):
    return {
        "query": query,
        "answer_text": "Stub answer for CI (Section 8).",
        "confidence_score": 1.0,
        "is_refusal": False,
        "cited_sections": ["8"],
        "hallucinated_citations": [],
        "citation_accuracy": 1.0,
        "provider": "stub",
    }


def test_health_and_query(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "USE_MOCK_EMBEDDER", True)
    monkeypatch.setattr(settings, "USE_RERANKER", False)
    monkeypatch.setattr(settings, "CHROMA_DIR", str(tmp_path / "chroma_db_api_test"))

    with TestClient(app) as client:
        # Replace the real generator with a stub so /query never calls a real LLM API.
        state["generator"].generate = _stub_generate

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["chunks_indexed"] > 0

        query_resp = client.post("/query", json={"query": "What are Data Fiduciary obligations on breach?"})
        assert query_resp.status_code == 200
        body = query_resp.json()
        assert body["answer_text"] == "Stub answer for CI (Section 8)."
        assert len(body["retrieved_chunks"]) > 0

        empty_resp = client.post("/query", json={"query": "   "})
        assert empty_resp.status_code == 400