"""
Section-aware chunker for legal documents (DPDP Act / Rules structure).

Splits a raw legal text file into structured chunks aligned with the
SECTION and CHUNK entities from the project's ERD (see erd_data_dictionary.md).

Design decision: chunking respects legal structure — it splits at
section boundaries first, then at sub-clause boundaries (e.g. "(1)",
"(a)") only if a section is too long for one chunk. This avoids the
common RAG mistake of fixed-token chunking, which can cut a clause in
half and destroy its legal meaning.
"""

import re
import json
import hashlib
from pathlib import Path

# Matches top-level numbered sections like "8. General obligations of Data Fiduciary."
# at the start of a line. Sub-clauses like "(1)" or "(a)" do NOT match this pattern,
# since they start with "(" rather than a digit.
SECTION_PATTERN = re.compile(r'^(\d{1,3})\.\s+([^\n]+)\n', re.MULTILINE)

# The Schedule has its own numbered list (1., 2., 3. ...) which would otherwise
# collide with main section numbers. We stop section-parsing once we hit it.
SCHEDULE_MARKER = "THE SCHEDULE"

MAX_CHUNK_TOKENS = 300  # approx word-based cap per chunk


def _make_id(*parts: str) -> str:
    """Deterministic short ID so re-running ingestion on the same content is idempotent."""
    raw = "|".join(parts)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _approx_token_count(text: str) -> int:
    # Rough approximation good enough for chunk-sizing decisions (~0.75 tokens/word for English)
    return int(len(text.split()) / 0.75) if text else 0


def parse_sections(raw_text: str, document_id: str):
    """
    Returns a list of section dicts:
    {section_id, document_id, section_number, title, body}
    """
    schedule_start = raw_text.find(SCHEDULE_MARKER)
    main_text = raw_text if schedule_start == -1 else raw_text[:schedule_start]
    schedule_text = "" if schedule_start == -1 else raw_text[schedule_start:]

    matches = list(SECTION_PATTERN.finditer(main_text))
    sections = []
    for i, m in enumerate(matches):
        section_number = m.group(1)
        title = m.group(2).strip().rstrip(".")
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(main_text)
        body = main_text[start:end].strip()
        sections.append({
            "section_id": _make_id(document_id, section_number),
            "document_id": document_id,
            "section_number": section_number,
            "title": title,
            "body": body,
        })

    if schedule_text.strip():
        sections.append({
            "section_id": _make_id(document_id, "SCHEDULE"),
            "document_id": document_id,
            "section_number": "SCHEDULE",
            "title": "The Schedule (Penalties)",
            "body": schedule_text.strip(),
        })

    return sections


def chunk_section(section: dict, max_tokens: int = MAX_CHUNK_TOKENS):
    """
    Splits one section's body into one or more chunks, preferring to keep
    clause boundaries ("(1)", "(a)") intact. Short sections stay as a
    single chunk — this preserves context better than always splitting.
    Every chunk is prefixed with its section number + title so that even
    an isolated chunk retrieved out of context is still self-describing
    (important for citation accuracy at generation time).
    """
    body = section["body"]
    clause_pattern = re.compile(r'\n(?=\(\d+\)|\([a-z]+\))')
    clauses = clause_pattern.split(body) if body else [""]

    chunks = []
    current = ""
    order = 0

    def flush(text):
        nonlocal order
        if not text.strip():
            return
        header = f'{section["section_number"]}. {section["title"]}\n'
        chunks.append({
            "chunk_id": _make_id(section["section_id"], str(order)),
            "section_id": section["section_id"],
            "chunk_text": header + text.strip(),
            "chunk_order": order,
            "token_count": _approx_token_count(header + text),
        })
        order += 1

    for clause in clauses:
        candidate = (current + "\n" + clause).strip() if current else clause
        if _approx_token_count(candidate) > max_tokens and current:
            flush(current)
            current = clause
        else:
            current = candidate
    flush(current)

    if not chunks:
        flush(body)

    return chunks


def process_document(file_path: str, document_id: str):
    """Main entry point: raw text file -> (sections, chunks)."""
    raw_text = Path(file_path).read_text(encoding="utf-8")
    sections = parse_sections(raw_text, document_id)
    all_chunks = []
    for section in sections:
        all_chunks.extend(chunk_section(section))
    return sections, all_chunks


if __name__ == "__main__":
    sections, chunks = process_document(
        "corpus/raw/dpdp_act_2023.txt", document_id="dpdp_act_2023"
    )
    print(f"Parsed {len(sections)} sections, {len(chunks)} chunks")

    out_dir = Path("corpus/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sections.json").write_text(json.dumps(sections, indent=2))
    (out_dir / "chunks.json").write_text(json.dumps(chunks, indent=2))
    print(f"Written to {out_dir}/sections.json and {out_dir}/chunks.json")

    # Show a sample for sanity-checking
    print("\n--- Sample section ---")
    print(json.dumps(sections[7], indent=2)[:400])
    print("\n--- Sample chunk ---")
    print(json.dumps(chunks[10], indent=2)[:400])
