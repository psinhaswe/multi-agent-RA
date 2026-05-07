from app.agents.citation import CitationAgent, extract_citations
from app.models import RetrievedDocument


def test_extract_citations_deduplicates_in_order() -> None:
    assert extract_citations("One [ai-ml-001], two [ai-ml-002], one [ai-ml-001].") == [
        "ai-ml-001",
        "ai-ml-002",
    ]


def test_validate_citations_flags_invalid_references() -> None:
    documents = [
        RetrievedDocument(
            source_id="ai-ml-001",
            title="RAG",
            text="Retrieval augmented generation uses sources.",
            score=0.9,
        )
    ]

    result = CitationAgent().validate("Grounded claim [ai-ml-001]. Bad claim [fake].", documents)

    assert result.cited_source_ids == ["ai-ml-001"]
    assert result.invalid_citations == ["fake"]
    assert result.grounding_ratio == 1.0
    assert result.is_grounded is False
