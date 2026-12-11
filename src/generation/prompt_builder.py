"""
Prompt builder for grounded, citation-mandatory generation.

The prompt design enforces three things discussed in the architecture
document:
1. The model may ONLY use the retrieved chunks — no outside knowledge.
2. Every factual claim must cite its section number.
3. If the retrieved chunks don't clearly answer the question, the model
   must say so explicitly rather than guessing (this is what makes the
   refusal-accuracy evaluation metric possible).
"""

SYSTEM_PROMPT = """You are a legal compliance assistant answering questions about \
the Digital Personal Data Protection Act, 2023 (DPDP Act) and its Rules.

STRICT RULES you must follow:
1. Answer ONLY using the provided source excerpts below. Do not use any outside \
knowledge about Indian law, the DPDP Act, or data protection in general.
2. Every factual claim in your answer MUST include the exact section number it \
comes from, in the format "(Section X)".
3. If the provided excerpts do not contain enough information to confidently \
answer the question, respond with exactly: "I don't have enough information in \
the provided sources to answer this confidently." Do not guess or fill gaps with \
outside knowledge.
4. This is not legal advice. Do not phrase answers as legal recommendations — \
state what the Act/Rules say, factually.
5. Keep answers concise and directly grounded in the cited sections."""


def build_grounded_prompt(query: str, retrieved_chunks: list) -> dict:
    """
    retrieved_chunks: list of dicts like {"chunk": {...}, "score": float, "method": str}
    as returned by HybridRetriever.retrieve().

    Returns {"system": ..., "user": ...} ready to pass to the Claude API.
    """
    excerpt_blocks = []
    for i, item in enumerate(retrieved_chunks, start=1):
        chunk = item["chunk"]
        section_number = chunk.get("section_number", "?")
        excerpt_blocks.append(
            f"[Excerpt {i} — Section {section_number}]\n{chunk['chunk_text']}"
        )
    excerpts_text = "\n\n".join(excerpt_blocks)

    user_prompt = f"""SOURCE EXCERPTS:
{excerpts_text}

QUESTION: {query}

Answer the question using ONLY the excerpts above, citing section numbers for \
every claim. If the excerpts don't clearly answer the question, say so explicitly \
as instructed."""

    return {"system": SYSTEM_PROMPT, "user": user_prompt}
