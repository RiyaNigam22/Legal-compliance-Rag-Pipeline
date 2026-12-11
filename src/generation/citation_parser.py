"""
Citation parser and validator.

Extracts which section numbers a generated answer actually cited, and
cross-checks those against the sections that were retrieved and shown
to the model. A citation that appears in the answer but was NOT among
the retrieved chunks is a strong signal of hallucination — the model
invented a section number instead of grounding its answer.

This directly supports the "citation_accuracy" evaluation metric and
the CITATION entity in the ERD.
"""

import re

CITATION_PATTERN = re.compile(r"\(Section\s+([A-Za-z0-9]+(?:\([0-9a-z]+\))?)\)", re.IGNORECASE)


def extract_cited_sections(answer_text: str) -> list:
    """Returns a de-duplicated list of section numbers cited in the answer text,
    in first-appearance order. E.g. "(Section 8)" -> "8", "(Section 8(6))" -> "8(6)"."""
    matches = CITATION_PATTERN.findall(answer_text)
    seen = []
    for m in matches:
        base_section = m.split("(")[0]  # "8(6)" -> "8", for comparing against retrieved sections
        if base_section not in seen:
            seen.append(base_section)
    return seen


def validate_citations(cited_sections: list, retrieved_chunks: list) -> dict:
    """
    Cross-checks cited sections against what was actually retrieved.
    Returns a dict with:
      - grounded_citations: sections that were cited AND retrieved (good)
      - hallucinated_citations: sections cited but NEVER shown to the model (bad — flag this)
      - citation_accuracy: fraction of citations that were grounded (0.0 to 1.0, or None if no citations)
    """
    retrieved_section_numbers = {
        chunk["chunk"].get("section_number", "") for chunk in retrieved_chunks
    }

    grounded = [s for s in cited_sections if s in retrieved_section_numbers]
    hallucinated = [s for s in cited_sections if s not in retrieved_section_numbers]

    accuracy = (len(grounded) / len(cited_sections)) if cited_sections else None

    return {
        "grounded_citations": grounded,
        "hallucinated_citations": hallucinated,
        "citation_accuracy": accuracy,
    }
