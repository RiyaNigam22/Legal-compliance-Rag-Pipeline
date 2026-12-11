# Legal Compliance RAG — DPDP Act 2023

Citation-grounded RAG service over India's Digital Personal Data Protection
Act, 2023. Answers only from verified source text, cites the exact section
for every claim, and refuses (in code, not just via prompt) when retrieval
confidence is too low.

This is the merged, deployment-ready version of two prior prototypes:
`legal-rag-project` (domain-specific ingestion/retrieval/generation, built
and validated against the real Act text) and `rag-eval-service` (generic
FastAPI/Docker/CI scaffold + cross-encoder reranking + RAGAS evaluation).
See **"What came from where"** below for exactly what was kept, fixed, or
replaced.

## Architecture

```
corpus/raw/dpdp_act_2023.txt
        │
        ▼
src/ingestion/     chunker.py (section-aware) → embedder.py → vector_store.py (Chroma)
        │
        ▼
src/retrieval/     bm25_retriever.py + dense_retriever.py → hybrid_retriever.py (RRF)
                                                            → reranker.py (cross-encoder, optional)
        │
        ▼
src/generation/    prompt_builder.py (citation-mandatory) → generator.py (Claude/Gemini)
                                                            → citation_parser.py (hallucination check)
        │
        ▼
src/evaluation/    evaluator.py (RAGAS: faithfulness, answer_relevancy + citation_accuracy)
        │
        ▼
app/main.py        FastAPI: /health  /ingest  /query  /evaluate
```

## Quickstart

```bash
cp .env.example .env
# edit .env: set ANTHROPIC_API_KEY (or switch LLM_PROVIDER=gemini and set GEMINI_API_KEY)

docker compose up --build
```

First startup downloads the embedding model (~90MB) and ingests the corpus
automatically (chunks.json/sections.json are already committed from the
prior validated run, but the vector DB itself is rebuilt on first boot —
see `.gitignore`). Subsequent restarts reuse the persisted `corpus/processed/`
volume and skip re-ingestion.

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What are a Data Fiduciary'\''s obligations after a data breach?"}'

curl -X POST http://localhost:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{"query": "What are a Data Fiduciary'\''s obligations after a data breach?"}'
```

## Local development (no Docker)

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in ANTHROPIC_API_KEY
uvicorn app.main:app --reload
```

## Tests

```bash
pytest tests/ -v
```

`tests/test_ingestion_retrieval_pipeline.py` and `tests/test_api.py` both
run with `USE_MOCK_EMBEDDER=true` and no real LLM key, so they run offline
and in CI (`.github/workflows/ci.yml`) without hitting any external API.
They verify wiring, not answer quality — see
`tests/generate_answer_live.py`-style scripts (not included here) for
real, live-model checks before a release.

## What came from where

| Component | Source | Why |
|---|---|---|
| `src/ingestion/*`, `src/retrieval/{bm25,dense,hybrid}_retriever.py`, `src/generation/{prompt_builder,citation_parser}.py` | `legal-rag-project`, unchanged | Already built, tested, and validated against real DPDP Act text (Section 8 correctly surfaced for "data breach obligations"). No bugs found in these files. |
| `corpus/raw/dpdp_act_2023.txt`, `corpus/processed/{chunks,sections}.json` | `legal-rag-project` | Real, already-parsed corpus (44 sections + Schedule). |
| `src/retrieval/reranker.py` | `rag-eval-service`, rewritten | Original mapped chunks back by `corpus_texts.index(text)`, which silently returns the wrong chunk on duplicate text. Rewritten to carry the chunk dict through scoring directly — nothing to look up, nothing to get wrong. |
| `src/generation/generator.py` | New, replacing 3 drifting duplicates | The source project had a Claude-shaped root `generator.py` actually wired to OpenRouter, plus two separate Gemini implementations (`src/generation/generator.py` and `gemini_generator.py`) with copy-pasted refusal/citation logic. Consolidated into one class: refusal threshold and citation validation are written once and shared by both providers, selected via `LLM_PROVIDER` env var, so they can't drift apart again. |
| `src/evaluation/evaluator.py` | `rag-eval-service`, adapted | Fills the "Evaluation layer" gap that was still pending in `legal-rag-project`. Combines RAGAS metrics with this project's own citation-accuracy/hallucination check, since RAGAS alone won't catch an invented section number. |
| `app/*`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` | `rag-eval-service` structure, rewritten internals | Kept the service shape (FastAPI + Docker + CI) but every endpoint now calls the real domain modules above instead of the generic prototype retriever/generator. |

## Known limitations / next steps

- **DPDP Rules 2025 + commencement notification** are not yet in the corpus — only the base Act. Re-run `POST /ingest` after adding that text to `corpus/raw/` and updating `chunker.py` if the Rules use a different section-numbering scheme.
- **No auth/rate-limiting** on the API — add these before exposing publicly.
- **RAGAS evaluation set**: `/evaluate` scores one query at a time. A proper regression suite needs a hand-built set of DPDP question/ground-truth pairs (see `evaluate_batch()` in `src/evaluation/evaluator.py`) run in CI to catch retrieval/prompt regressions — not yet built.
- **Prefect orchestration** for scheduled re-ingestion (e.g. when Rules are notified) is not included; `POST /ingest` covers manual re-runs for now.
