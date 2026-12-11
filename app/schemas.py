from typing import List, Optional
from pydantic import BaseModel


class QueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = None
    use_reranker: Optional[bool] = None


class RetrievedChunk(BaseModel):
    chunk_id: str
    section_number: str
    chunk_text: str
    score: float
    method: str


class QueryResponse(BaseModel):
    query: str
    answer_text: str
    confidence_score: float
    is_refusal: bool
    cited_sections: List[str]
    hallucinated_citations: List[str]
    citation_accuracy: Optional[float]
    provider: str
    retrieved_chunks: List[RetrievedChunk]


class IngestResponse(BaseModel):
    document_id: str
    sections_parsed: int
    chunks_created: int
    chunks_indexed: int


class EvaluateRequest(BaseModel):
    query: str
    ground_truth: Optional[str] = None


class EvaluateResponse(BaseModel):
    query: str
    answer_text: str
    ragas: Optional[dict]
    citation_accuracy: Optional[float]
    hallucinated_citations: List[str]
    note: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    chunks_indexed: int
    llm_provider: str
