from __future__ import annotations

from dataclasses import dataclass

from google import genai

from app.models import RetrievedDocument


@dataclass
class AnalysisResult:
    answer: str
    prompt_tokens: int
    completion_tokens: int
    provider: str
    error: str | None = None


class AnalysisAgent:
    def __init__(self, api_key: str | None, model: str, fallback_without_gemini: bool = True) -> None:
        self.api_key = api_key
        self.model = model
        self.fallback_without_gemini = fallback_without_gemini
        self._client: genai.Client | None = None

    @property
    def client(self) -> genai.Client:
        if not self.api_key:
            raise RuntimeError("Gemini API key is not configured.")
        if self._client is None:
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def analyze(self, question: str, documents: list[RetrievedDocument]) -> AnalysisResult:
        prompt = self._build_prompt(question, documents)

        if not self.api_key and self.fallback_without_gemini:
            return self._fallback_answer(question, documents, prompt)

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
            )
        except Exception as exc:
            if self.fallback_without_gemini:
                fallback = self._fallback_answer(question, documents, prompt)
                fallback.error = f"{type(exc).__name__}: {exc}"
                return fallback
            raise RuntimeError(f"Gemini analysis failed: {type(exc).__name__}: {exc}") from exc

        text = response.text or ""
        usage = getattr(response, "usage_metadata", None)
        prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or self._estimate_tokens(prompt))
        completion_tokens = int(getattr(usage, "candidates_token_count", 0) or self._estimate_tokens(text))

        return AnalysisResult(
            answer=text.strip(),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            provider="gemini",
        )

    def _build_prompt(self, question: str, documents: list[RetrievedDocument]) -> str:
        sources = "\n\n".join(
            f"[{doc.source_id}] {doc.title}\n{doc.text}" for doc in documents
        )
        if not sources:
            sources = "No relevant sources were retrieved from the local corpus."
        return f"""You are a careful research assistant.

Answer the question using only the provided sources.
Every factual claim should be supported by citations in square brackets, such as [ai-ml-001].
If the sources are insufficient, say what is missing instead of guessing.
Do not use outside knowledge or model memory.

Question:
{question}

Sources:
{sources}

Grounded answer:"""

    def _fallback_answer(
        self,
        question: str,
        documents: list[RetrievedDocument],
        prompt: str,
    ) -> AnalysisResult:
        if not documents:
            answer = (
                "I could not find enough relevant evidence in the local document corpus "
                f"to answer: {question}"
            )
        else:
            source_list = ", ".join(f"[{doc.source_id}]" for doc in documents[:3])
            key_points = " ".join(doc.text for doc in documents[:2])
            answer = (
                f"Based on the retrieved sources, {key_points} "
                f"These sources support the answer to the question: {question} {source_list}"
            )

        return AnalysisResult(
            answer=answer,
            prompt_tokens=self._estimate_tokens(prompt),
            completion_tokens=self._estimate_tokens(answer),
            provider="fallback",
        )

    def _estimate_tokens(self, text: str) -> int:
        return max(1, len(text.split()) * 4 // 3)
