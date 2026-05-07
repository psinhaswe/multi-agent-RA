from __future__ import annotations

from app.models import RetrievedDocument
from app.retrieval import VectorStore


class SearchAgent:
    def __init__(self, vector_store: VectorStore, min_relevance_score: float) -> None:
        self.vector_store = vector_store
        self.min_relevance_score = min_relevance_score

    def search(self, question: str, top_k: int) -> list[RetrievedDocument]:
        documents = self.vector_store.search(question, top_k=top_k)
        return [
            document
            for document in documents
            if document.score >= self.min_relevance_score
        ]
