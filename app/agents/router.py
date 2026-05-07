from __future__ import annotations


def route_query(question: str) -> dict[str, object]:
    return {
        "route": "full_research",
        "reasoning": "Use retrieval, synthesis, and citation validation for grounded research answers.",
        "question": question,
    }
