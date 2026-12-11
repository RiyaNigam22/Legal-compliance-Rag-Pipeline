"""
Legal Compliance RAG — merged deployment service.

Wires together:
  - src/ingestion  (section-aware chunker, embedder, Chroma vector store)
  - src/retrieval  (BM25 + dense + hybrid RRF, optional cross-encoder rerank)
  - src/generation (citation-mandatory grounded prompt, code-level refusal,
                     citation/hallucination validation, Claude/Gemini backend)
  - src/evaluation (RAGAS + citation-accuracy scoring)

On startup: loads the already-ingested DPDP Act corpus (corpus/processed/)
if present; if the vector store is empty (fresh container, no volume yet),
runs ingestion once from corpus/raw/dpdp_act_2023.txt automatically.
"""

import json
import logging
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.config import settings
from fastapi.responses import FileResponse

INDEX_HTML = Path(__file__).resolve().parent.parent / "static" / "index.html"



from app.schemas import (
    QueryRequest, QueryResponse, RetrievedChunk,
    IngestResponse, EvaluateRequest, EvaluateResponse, HealthResponse,
)

from src.ingestion.chunker import process_document
from src.ingestion.embedder import SentenceTransformerEmbedder, MockDeterministicEmbedder
from src.ingestion.vector_store import VectorStore
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.generation.generator import GroundedGenerator
from src.evaluation.evaluator import evaluate_single

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("legal-rag")

state = {}


def _build_embedder():
    if settings.USE_MOCK_EMBEDDER:
        logger.warning("USE_MOCK_EMBEDDER=True — retrieval quality will be meaningless. Testing only.")
        return MockDeterministicEmbedder()
    return SentenceTransformerEmbedder(settings.EMBEDDING_MODEL)


def _run_ingestion() -> dict:
    """(Re-)ingests the raw corpus into Chroma + returns the chunk list for BM25."""
    sections, chunks = process_document(settings.RAW_CORPUS_PATH, document_id=settings.DOCUMENT_ID)
    sections_by_id = {s["section_id"]: s for s in sections}

    texts = [c["chunk_text"] for c in chunks]
    embeddings = state["embedder"].embed(texts)
    state["vector_store"].upsert_chunks(chunks, embeddings, sections_by_id)

    Path("corpus/processed").mkdir(parents=True, exist_ok=True)
    Path("corpus/processed/sections.json").write_text(json.dumps(sections, indent=2))
    Path("corpus/processed/chunks.json").write_text(json.dumps(chunks, indent=2))

    return {"sections": sections, "chunks": chunks}


def _load_chunks_from_disk() -> list:
    path = Path("corpus/processed/chunks.json")
    if not path.exists():
        return []
    return json.loads(path.read_text())


def _rebuild_in_memory_indexes(chunks: list):
    state["chunks"] = chunks
    state["bm25"] = BM25Retriever(chunks)
    state["dense"] = DenseRetriever(state["vector_store"], state["embedder"])
    state["hybrid"] = HybridRetriever(state["bm25"], state["dense"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up: loading embedder + vector store...")
    state["embedder"] = _build_embedder()
    state["vector_store"] = VectorStore(
        persist_path=settings.CHROMA_DIR, collection_name=settings.CHROMA_COLLECTION
    )
    state["generator"] = GroundedGenerator(
        provider=settings.LLM_PROVIDER,
        model=settings.OPENROUTER_MODEL,
        api_key=settings.OPENROUTER_API_KEY,
        confidence_threshold=settings.CONFIDENCE_THRESHOLD,
    )
    state["reranker"] = None  # lazy-loaded on first use — avoids slow cold start

    chunks = _load_chunks_from_disk()
    if state["vector_store"].count() == 0 or not chunks:
        logger.info("Vector store empty — running ingestion from %s", settings.RAW_CORPUS_PATH)
        result = _run_ingestion()
        chunks = result["chunks"]
    else:
        logger.info("Vector store already populated (%d chunks) — skipping ingestion.",
                    state["vector_store"].count())

    _rebuild_in_memory_indexes(chunks)
    logger.info("Startup complete. %d chunks indexed.", len(chunks))
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Legal Compliance RAG — DPDP Act 2023",
    description="Citation-grounded RAG over the Digital Personal Data Protection Act, 2023.",
    version="1.0.0",
    lifespan=lifespan,
)

app = FastAPI(
    title="Legal Compliance RAG — DPDP Act 2023",
    description="Citation-grounded RAG over the Digital Personal Data Protection Act, 2023.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
async def root():
    return FileResponse(INDEX_HTML, media_type="text/html")

def _get_reranker():
    if state["reranker"] is None and settings.USE_RERANKER:
        from src.retrieval.reranker import CrossEncoderReranker
        logger.info("Loading cross-encoder reranker (%s)...", settings.RERANKER_MODEL)
        state["reranker"] = CrossEncoderReranker(settings.RERANKER_MODEL)
    return state["reranker"]


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        chunks_indexed=state["vector_store"].count(),
        llm_provider=settings.LLM_PROVIDER,
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest():
    """Re-runs ingestion from the raw corpus file (idempotent — chunk IDs are deterministic)."""
    result = _run_ingestion()
    _rebuild_in_memory_indexes(result["chunks"])
    return IngestResponse(
        document_id=settings.DOCUMENT_ID,
        sections_parsed=len(result["sections"]),
        chunks_created=len(result["chunks"]),
        chunks_indexed=state["vector_store"].count(),
    )


def _retrieve(query: str, top_k: int, use_reranker: bool) -> list:
    candidate_k = settings.RETRIEVE_CANDIDATE_K if use_reranker else top_k
    results = state["hybrid"].retrieve(query, top_k=top_k, candidate_k=candidate_k)

    if use_reranker:
        reranker = _get_reranker()
        if reranker is not None:
            results = reranker.rerank(query, results, top_k=top_k)

    return results


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="query must not be empty")

    top_k = req.top_k or settings.RETRIEVE_TOP_K
    use_reranker = settings.USE_RERANKER if req.use_reranker is None else req.use_reranker

    retrieved = _retrieve(req.query, top_k, use_reranker)

    try:
        result = state["generator"].generate(req.query, retrieved)
    except Exception as e:
        logger.error("LLM call failed for query %r: %s: %s", req.query, type(e).__name__, e)
        raise HTTPException(
            status_code=502,
            detail=f"LLM provider call failed ({type(e).__name__}). Check your API key/credits and try again.",
        )

    return QueryResponse(
        **result,
        retrieved_chunks=[
            RetrievedChunk(
                chunk_id=item["chunk"]["chunk_id"],
                section_number=item["chunk"].get("section_number", ""),
                chunk_text=item["chunk"]["chunk_text"],
                score=item["score"],
                method=item["method"],
            )
            for item in retrieved
        ],
    )


@app.post("/evaluate", response_model=EvaluateResponse)
def evaluate(req: EvaluateRequest):
    """Runs one query end-to-end through retrieval + generation, then scores
    the answer with RAGAS (faithfulness/answer_relevancy) plus the
    generator's own citation-grounding check."""
    top_k = settings.RETRIEVE_TOP_K
    retrieved = _retrieve(req.query, top_k, settings.USE_RERANKER)

    try:
        result = state["generator"].generate(req.query, retrieved)
    except Exception as e:
        logger.error("LLM call failed for query %r: %s: %s", req.query, type(e).__name__, e)
        raise HTTPException(
            status_code=502,
            detail=f"LLM provider call failed ({type(e).__name__}). Check your API key/credits and try again.",
        )

    if result["is_refusal"]:
        return EvaluateResponse(
            query=req.query,
            answer_text=result["answer_text"],
            ragas=None,
            citation_accuracy=None,
            hallucinated_citations=[],
            note="Model refused — no answer text to evaluate against RAGAS.",
        )

    contexts = [item["chunk"]["chunk_text"] for item in retrieved]
    ragas_scores = evaluate_single(
        question=req.query,
        answer=result["answer_text"],
        contexts=contexts,
        ground_truth=req.ground_truth,
    )

    return EvaluateResponse(
        query=req.query,
        answer_text=result["answer_text"],
        ragas=ragas_scores,
        citation_accuracy=result["citation_accuracy"],
        hallucinated_citations=result["hallucinated_citations"],
    )
