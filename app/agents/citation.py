from __future__ import annotations

import re

from app.models import GroundingAssessment, RetrievedDocument


CITATION_PATTERN = re.compile(r"\[([A-Za-z0-9_.:-]+)\]")


def extract_citations(answer: str) -> list[str]:
    seen: set[str] = set()
    citations: list[str] = []
    for match in CITATION_PATTERN.findall(answer):
        if match not in seen:
            citations.append(match)
            seen.add(match)
    return citations


class CitationAgent:
    def validate(self, answer: str, documents: list[RetrievedDocument]) -> GroundingAssessment:
        valid_source_ids = {document.source_id for document in documents}
        citations = extract_citations(answer)
        cited_valid_sources = [citation for citation in citations if citation in valid_source_ids]
        invalid_citations = [citation for citation in citations if citation not in valid_source_ids]
        missing_source_ids = [
            source_id for source_id in valid_source_ids if source_id not in cited_valid_sources
        ]

        grounding_ratio = (
            len(cited_valid_sources) / len(valid_source_ids) if valid_source_ids else 0.0
        )

        return GroundingAssessment(
            cited_source_ids=cited_valid_sources,
            missing_source_ids=missing_source_ids,
            invalid_citations=invalid_citations,
            grounding_ratio=round(grounding_ratio, 3),
            is_grounded=bool(cited_valid_sources) and not invalid_citations,
        )
