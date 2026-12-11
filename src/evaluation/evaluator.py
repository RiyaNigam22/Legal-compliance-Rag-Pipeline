"""
Evaluation layer.

Fills the "Evaluation layer" gap in the original project plan (RAGAS
integration, faithfulness/precision metrics). Adapted from the
rag-eval-service prototype's evaluator, kept as a thin, mostly domain-agnostic
wrapper around RAGAS, since scoring "is this answer faithful to the context"
doesn't need to know anything about the DPDP Act specifically.

Two kinds of metrics are combined here, because they catch different failure
modes:
  - RAGAS metrics (faithfulness, context_precision, answer_relevancy): do the
    words in the answer actually follow from the retrieved context?
  - Citation metrics (from generator.py's own output): does every section
    number the model *cited* correspond to a chunk that was actually
    retrieved? This is a stricter, legal-specific check that RAGAS alone
    won't catch — a model can be "faithful" in RAGAS's sense while still
    inventing a section number.
"""

from typing import List, Dict, Optional


def evaluate_single(
    question: str,
    answer: str,
    contexts: List[str],
    ground_truth: Optional[str] = None,
) -> dict:
    """
    Runs RAGAS metrics on one question/answer/context triple.

    contexts: list of the raw chunk_text strings that were retrieved and
    shown to the generator for this question (NOT the generator's answer).
    ground_truth: optional reference answer; without it, context_precision
    is skipped since RAGAS's default implementation of that metric needs one.
    """
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import faithfulness, answer_relevancy, context_precision

    data = {
        "question": [question],
        "answer": [answer],
        "contexts": [contexts],
    }
    metrics = [faithfulness, answer_relevancy]
    if ground_truth:
        data["ground_truth"] = [ground_truth]
        metrics.append(context_precision)

    dataset = Dataset.from_dict(data)
    result = evaluate(dataset, metrics=metrics)
    scores = result.to_pandas().iloc[0].to_dict()

    return {
        "faithfulness": scores.get("faithfulness"),
        "answer_relevancy": scores.get("answer_relevancy"),
        "context_precision": scores.get("context_precision"),
    }


def evaluate_generation_result(generation_result: dict) -> dict:
    """
    Combines RAGAS scores with the generator's own citation-grounding
    output (see src/generation/citation_parser.py). Use this on the dict
    returned by GroundedGenerator.generate(), plus the retrieved_chunks
    that were passed into it.

    generation_result must additionally carry a "contexts" key: the list of
    chunk_text strings retrieved for this query (add this at the call site,
    see app/main.py's /evaluate endpoint).
    """
    if generation_result.get("is_refusal"):
        # A correct refusal has no citations to score against RAGAS anyway;
        # report that explicitly rather than running RAGAS on an empty answer.
        return {
            "ragas": None,
            "citation_accuracy": None,
            "hallucinated_citations": [],
            "note": "Model refused — no answer text to evaluate against RAGAS.",
        }

    ragas_scores = evaluate_single(
        question=generation_result["query"],
        answer=generation_result["answer_text"],
        contexts=generation_result.get("contexts", []),
    )

    return {
        "ragas": ragas_scores,
        "citation_accuracy": generation_result.get("citation_accuracy"),
        "hallucinated_citations": generation_result.get("hallucinated_citations", []),
    }


def evaluate_batch(cases: List[Dict]) -> dict:
    """
    cases: list of {"question", "answer", "contexts", "ground_truth"?} dicts —
    e.g. a hand-built regression set of DPDP questions with known-good
    answers/citations, run after every change to retrieval or prompts.

    Returns per-case scores plus a simple average, so a CI job (see
    .github/workflows/ci.yml) can fail the build if faithfulness or
    citation_accuracy drops below a threshold.
    """
    results = []
    for case in cases:
        results.append(evaluate_single(
            question=case["question"],
            answer=case["answer"],
            contexts=case["contexts"],
            ground_truth=case.get("ground_truth"),
        ))

    def _avg(key):
        vals = [r[key] for r in results if r.get(key) is not None]
        return sum(vals) / len(vals) if vals else None

    return {
        "per_case": results,
        "average": {
            "faithfulness": _avg("faithfulness"),
            "answer_relevancy": _avg("answer_relevancy"),
            "context_precision": _avg("context_precision"),
        },
    }
