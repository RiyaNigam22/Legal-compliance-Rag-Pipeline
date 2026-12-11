"""
Grounded generator — single, provider-agnostic implementation.

The source project had three separate, drifting generator implementations
(root generator.py on OpenRouter, src/generation/generator.py on Gemini
despite its name, src/generation/gemini_generator.py also on Gemini). This
consolidates them into one class with the code-level safety logic (confidence
threshold, citation validation, refusal-on-low-confidence) written once and
shared across providers, so providers can never drift out of sync on what
"grounded" means.

Provider is chosen via LLM_PROVIDER env var: "anthropic", "gemini", or
"openrouter". OpenRouter is integrated via the `openai` package pointed at
OpenRouter's endpoint — this is OpenRouter's own documented integration
method (their API is OpenAI-compatible), not a workaround.
"""

import os
import time
from typing import List, Dict, Optional

from src.generation.prompt_builder import build_grounded_prompt
from src.generation.citation_parser import extract_cited_sections, validate_citations

REFUSAL_MESSAGE = (
    "I don't have enough information in the provided sources to answer this confidently."
)
DEFAULT_CONFIDENCE_THRESHOLD = 0.015


class GroundedGenerator:
    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ):
        self.provider = (provider or os.environ.get("LLM_PROVIDER", "openrouter")).lower()
        self.confidence_threshold = confidence_threshold

        if self.provider == "anthropic":
            self.model = model or os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6")
            self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
            self._client = None  # lazy-init so /health and /ingest don't need a key

        elif self.provider == "gemini":
            self.model = model or os.environ.get("GEMINI_MODEL", "gemini-flash-latest")
            self.api_key = (
                api_key
                or os.environ.get("GEMINI_API_KEY")
                or os.environ.get("GOOGLE_API_KEY")
            )
            self._client = None

        elif self.provider == "openrouter":
            # "openrouter/free" routes exclusively to $0/token free models.
            # Set OPENROUTER_MODEL in .env to pin a specific free model
            # (e.g. "nvidia/nemotron-3-ultra-550b-a55b:free").
            self.model = model or os.environ.get("OPENROUTER_MODEL", "openrouter/free")
            self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
            self._client = None

        else:
            raise ValueError(
                f"Unknown LLM_PROVIDER: {self.provider!r} (use 'anthropic', 'gemini', or 'openrouter')"
            )

    # -- confidence / refusal -------------------------------------------------

    @staticmethod
    def compute_confidence(retrieved_chunks: List[Dict]) -> float:
        """Top fused/reranked score as a proxy for retrieval confidence."""
        if not retrieved_chunks:
            return 0.0
        return float(retrieved_chunks[0].get("score", 0.0))

    def _refusal_result(self, query: str, confidence: float) -> dict:
        return {
            "query": query,
            "answer_text": REFUSAL_MESSAGE,
            "confidence_score": confidence,
            "is_refusal": True,
            "cited_sections": [],
            "hallucinated_citations": [],
            "citation_accuracy": None,
            "provider": self.provider,
        }

    # -- main entry point -------------------------------------------------

    def generate(self, query: str, retrieved_chunks: List[Dict]) -> dict:
        """
        retrieved_chunks: hybrid/reranked retrieval output, each item shaped
        like {"chunk": {...}, "score": float, "method": str}.

        Refusal is enforced in code (not left to the LLM's judgment): if the
        top retrieval score is below `confidence_threshold`, we never call
        the LLM at all and return the refusal message directly.
        """
        confidence = self.compute_confidence(retrieved_chunks)
        if confidence < self.confidence_threshold:
            return self._refusal_result(query, confidence)

        prompt = build_grounded_prompt(query, retrieved_chunks)

        if self.provider == "anthropic":
            answer_text = self._call_anthropic(prompt)
        elif self.provider == "gemini":
            answer_text = self._call_gemini(prompt)
        else:
            answer_text = self._call_openrouter(prompt)

        if not answer_text:
            answer_text = REFUSAL_MESSAGE

        cited_sections = extract_cited_sections(answer_text)
        validation = validate_citations(cited_sections, retrieved_chunks)
        is_refusal = answer_text.strip() == REFUSAL_MESSAGE

        return {
            "query": query,
            "answer_text": answer_text,
            "confidence_score": confidence,
            "is_refusal": is_refusal,
            "cited_sections": cited_sections,
            "hallucinated_citations": validation["hallucinated_citations"],
            "citation_accuracy": validation["citation_accuracy"],
            "provider": self.provider,
        }

    # -- provider calls -------------------------------------------------

    def _call_anthropic(self, prompt: dict) -> str:
        if not self.api_key:
            raise ValueError(
                "No ANTHROPIC_API_KEY found. Set it in your .env (see .env.example)."
            )
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(api_key=self.api_key)

        response = self._client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=prompt["system"],
            messages=[{"role": "user", "content": prompt["user"]}],
        )
        return "".join(block.text for block in response.content if block.type == "text").strip()

    def _call_gemini(self, prompt: dict) -> str:
        if not self.api_key:
            raise ValueError(
                "No GEMINI_API_KEY/GOOGLE_API_KEY found. Set it in your .env (see .env.example)."
            )
        if self._client is None:
            from google import genai
            self._client = genai.Client(api_key=self.api_key)

        response = self._client.models.generate_content(
            model=self.model,
            contents=prompt["user"],
            config={"system_instruction": prompt["system"]},
        )
        return (response.text or "").strip()

    def _call_openrouter(self, prompt: dict) -> str:
        if not self.api_key:
            raise ValueError(
                "No OPENROUTER_API_KEY found. Set it in your .env (see .env.example)."
            )
        if self._client is None:
            # OpenRouter's own documented integration: the OpenAI SDK pointed at
            # OpenRouter's endpoint. This is their standard method, not a hack.
            from openai import OpenAI
            self._client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=self.api_key,
            )

        # Try the configured free model first; if it hits a transient 502/503 or
        # returns empty content, fall back to OpenRouter's free auto-router.
        candidate_models = [self.model]
        if self.model != "openrouter/free":
            candidate_models.append("openrouter/free")

        last_error: Optional[Exception] = None
        for target_model in candidate_models:
            try:
                response = self._client.chat.completions.create(
                    model=target_model,
                    max_tokens=2048,
                    messages=[
                        {"role": "system", "content": prompt["system"]},
                        {"role": "user", "content": prompt["user"]},
                    ],
                )
                if response.choices and response.choices[0].message.content:
                    return response.choices[0].message.content.strip()
            except Exception as exc:
                last_error = exc
                time.sleep(1)

        if last_error is not None:
            raise last_error
        return ""