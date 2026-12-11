# Legal Compliance RAG Pipeline — DPDP Act, 2023

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-FF6F00)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white)
![CI](https://img.shields.io/badge/GitHub%20Actions-CI%20Tested-2088FF?logo=githubactions&logoColor=white)

An AI-powered legal compliance assistant built using **Retrieval-Augmented Generation (RAG)** to answer questions about India's Digital Personal Data Protection (DPDP) Act, 2023.

The system retrieves relevant statutory provisions, generates context-grounded answers, and validates legal citations before returning a response. It combines hybrid search, neural reranking, confidence-based refusal mechanisms, and automated evaluation to make legal information retrieval more reliable and transparent.

## 1. Project Overview — STAR Framework

### Situation — The Problem

Understanding legal regulations such as the DPDP Act, 2023 requires navigating lengthy statutory documents, identifying relevant sections, and interpreting legal language.

Traditional LLM-based chatbots introduce additional risks:
- They may generate incorrect legal interpretations.
- They can fabricate section numbers or statutory references.
- They may confidently answer questions outside their knowledge domain.
- Their responses are not always traceable to the original legal provisions.

### Task — What I Wanted to Build

I aimed to develop an AI-powered legal compliance assistant that could:

- Answer natural-language questions using the DPDP Act as its knowledge source.
- Retrieve relevant legal sections instead of relying entirely on an LLM's internal knowledge.
- Generate answers supported by verifiable statutory references.
- Reject unrelated or insufficiently supported questions.
- Provide transparency into how documents were retrieved and answers were generated.

### Action — How I Built It

I designed a modular RAG architecture with six major stages:

1. **Document Ingestion:** Extracted and divided the DPDP Act into section-aware chunks while preserving statutory context.
2. **Hybrid Retrieval:** Combined BM25 keyword search and dense vector search to retrieve relevant legal provisions.
3. **Rank Fusion and Reranking:** Applied Reciprocal Rank Fusion (RRF) and a cross-encoder to improve the relevance of retrieved passages.
4. **Controlled Generation:** Implemented a confidence threshold and grounded prompting before sending retrieved context to the LLM.
5. **Citation Validation:** Checked generated statutory references against retrieved legal provisions and flagged unverified citations.
6. **Evaluation and Deployment:** Integrated RAGAS evaluation, automated testing, and a FastAPI-based interface.

### Result — What the System Achieves

The resulting application provides:

- Context-grounded legal question answering.
- Traceable statutory references for generated responses.
- Confidence-based refusal for unsupported or out-of-scope queries.
- A technical audit interface for inspecting retrieval scores and ranked passages.
- Automated evaluation of faithfulness, answer relevancy, and statutory citation accuracy.
- A modular backend supporting multiple LLM providers.

The project demonstrates how retrieval engineering, controlled generation, and automated validation can be combined to build a more trustworthy domain-specific AI application.

---

## 2. Key Technical Features

| Feature | Implementation | Purpose |
|---|---|---|
| Document Processing | Section-aware chunking | Preserves legal context and section boundaries |
| Semantic Search | Sentence Transformers + ChromaDB | Finds conceptually relevant legal passages |
| Keyword Search | BM25 | Matches exact legal terms and section references |
| Hybrid Retrieval | Reciprocal Rank Fusion | Combines keyword and semantic search rankings |
| Neural Reranking | Cross-Encoder | Reorders retrieved passages by query relevance |
| Hallucination Control | Confidence threshold + citation validator | Reduces unsupported answers and fabricated references |
| LLM Integration | OpenRouter, Gemini, Claude | Supports multiple generation providers |
| Evaluation | RAGAS + pytest | Evaluates response quality and system reliability |
| Backend | FastAPI | Exposes the RAG pipeline through REST endpoints |
| Deployment Support | Docker + GitHub Actions | Supports containerization and automated CI testing |

## 3. System Architecture

The application follows a modular pipeline where each component passes its output to the next stage.

```text
                DPDP ACT, 2023
              (44 Sections + Schedule)
                       |
                       v
              DOCUMENT INGESTION
             Section-Aware Chunking
                       |
                       v
               TEXT EMBEDDINGS
             Sentence Transformers
                       |
                       v
                  CHROMADB
               Vector Database
                       |
                       v
              HYBRID RETRIEVAL
                /          \
               /            \
          BM25 Search    Dense Search
               \            /
                \          /
                       |
                       v
             RECIPROCAL RANK FUSION
                       |
                       v
              CROSS-ENCODER
                 RERANKING
                       |
                       v
              CONFIDENCE GATE
                 /       \
                /         \
           Insufficient   Sufficient
             Context       Context
                |             |
                v             v
             REFUSE       PROMPT BUILDER
                              |
                              v
                       LLM GENERATION
                    OpenRouter / Gemini /
                          Claude
                              |
                              v
                    CITATION VALIDATOR
                              |
                              v
                       FINAL RESPONSE
                              |
                              v
                       FASTAPI SERVICE
                              |
                 ------------------------
                 |          |           |
                 v          v           v
              Web UI     /query     /evaluate
```

## 4. Technology Stack

### Programming and Backend
- Python 3.11+
- FastAPI
- Pydantic

### Retrieval and NLP
- Sentence Transformers (`all-MiniLM-L6-v2`)
- ChromaDB
- BM25
- Reciprocal Rank Fusion (RRF)
- Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`)

### LLM Integration
- OpenRouter
- Google Gemini
- Anthropic Claude
- Provider-agnostic `GroundedGenerator` abstraction

### Evaluation and Quality Assurance
- RAGAS
- Pytest
- Faithfulness evaluation
- Answer relevancy evaluation
- Statutory citation validation

### DevOps and Deployment
- Docker
- GitHub Actions
- FastAPI-hosted frontend

## 5. Important Engineering Decisions

### A. Why Hybrid Retrieval?

A purely semantic search system may identify conceptually similar passages but miss exact legal terminology, section numbers, or specific statutory phrases.

I combined:

- **BM25:** Retrieves documents using keyword relevance.
- **Dense Retrieval:** Uses embeddings to identify semantic similarity.

Both result lists are combined using Reciprocal Rank Fusion (RRF), improving retrieval coverage.

### B. Why Cross-Encoder Reranking?

Initial retrieval prioritizes finding potentially relevant passages. However, the top retrieved passages are not necessarily the most relevant to the exact question.

The cross-encoder evaluates each query-passage pair and produces relevance scores, allowing the system to reorder the retrieved results before generation.

### C. How Does the Hallucination Control Work?

The system uses multiple validation stages:

1. A code-level confidence threshold determines whether retrieved context is sufficient.
2. Queries with insufficient supporting context are rejected before LLM generation.
3. The prompt instructs the LLM to answer using retrieved statutory material.
4. A citation validator checks whether generated section references exist in the retrieved statutory context.
5. Unverified references are flagged as potential hallucinated citations.

This reduces unsupported generation rather than assuming that an LLM will always produce legally accurate answers.

### D. Why a Multi-Provider LLM Architecture?

Instead of tightly coupling the application to one LLM provider, I created a unified `GroundedGenerator` abstraction.

It supports OpenRouter, Gemini, and Claude through a common generation interface.

This makes it easier to change providers, configure fallback models, and maintain the retrieval pipeline independently of the generation model.

## 6. Application Features

The FastAPI application serves an interactive Legal Compliance Desk with two modes:

**Standard Compliance Mode**
- Submit natural-language legal questions.
- View generated answers.
- Inspect supporting statutory references.
- Receive refusal responses when sufficient context is unavailable.

**Technical Audit Mode**
- Inspect retrieved passages.
- View reranker relevance scores.
- Examine citation validation results.
- Review retrieval and generation telemetry.

## 7. API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Opens the Legal Compliance Desk |
| `/docs` | GET | FastAPI interactive API documentation |
| `/query` | POST | Submits legal questions to the RAG pipeline |
| `/evaluate` | POST | Runs RAGAS-based evaluation |
| `/ingest` | POST | Ingests and indexes statutory documents |
| `/health` | GET | Checks application health |

## 8. Project Structure

```text
legal-rag-project/
│
├── corpus/
│   └── raw/
│       └── dpdp_act_2023.txt
│
├── src/
│   ├── ingestion/
│   │   ├── chunker.py
│   │   └── embedder.py
│   │
│   ├── retrieval/
│   │   ├── bm25_retriever.py
│   │   ├── dense_retriever.py
│   │   └── hybrid_retriever.py
│   │
│   ├── generation/
│   │   ├── generator.py
│   │   ├── prompt_builder.py
│   │   └── citation_validator.py
│   │
│   └── evaluation/
│       └── evaluator.py
│
├── app/
│   └── main.py
│
├── tests/
├── Dockerfile
├── requirements.txt
└── README.md
```

*Note: The structure above is representative; align filenames with the actual repository.*

## 9. Testing and Evaluation

The project incorporates automated testing and RAG-specific evaluation.

**RAGAS Evaluation**
- Faithfulness: Measures whether generated claims are supported by retrieved context.
- Answer Relevancy: Measures how relevant the generated answer is to the original question.
- Citation Accuracy: Checks whether statutory references are supported by the source material.

**Automated Testing**
- Pytest-based smoke and functional tests.
- Retrieval and generation pipeline validation.
- Confidence-based refusal testing.
- Citation validation testing.

GitHub Actions automates the test workflow to help catch regressions during development.

## 10. Key Learnings

Through this project, I gained practical experience in:

- Designing an end-to-end Retrieval-Augmented Generation architecture.
- Understanding the difference between keyword-based and semantic retrieval.
- Implementing hybrid search and Reciprocal Rank Fusion.
- Improving retrieval quality using neural reranking.
- Building confidence-based refusal mechanisms.
- Integrating multiple LLM providers through a common abstraction.
- Evaluating RAG systems beyond simply checking whether an answer sounds correct.
- Building and testing AI-powered REST APIs using FastAPI.

---

## 11. Future Improvements

- Expand the knowledge base to include DPDP Rules and relevant regulatory notifications.
- Introduce automated legal document versioning and update tracking.
- Add role-based access control for enterprise compliance workflows.
- Introduce more granular claim-level citation verification.
- Add monitoring for retrieval quality, latency, and generation failures.
- Deploy the application using a cloud hosting platform.

---

**Core Objective:** Build a legal AI assistant that prioritizes evidence over speculation, traceability over unsupported answers, and controlled generation over unrestricted chatbot responses.