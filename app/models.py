from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    question: str = Field(..., min_length=3)
    top_k: int = Field(default=5, ge=1, le=10)


class RetrievedDocument(BaseModel):
    source_id: str
    title: str
    text: str
    score: float


class StepMetrics(BaseModel):
    latency_ms: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class PipelineMetrics(BaseModel):
    total_latency_ms: float
    tokens_per_second: float
    estimated_cost_usd: float
    prompt_tokens: int
    completion_tokens: int
    steps: dict[str, StepMetrics]


class GroundingAssessment(BaseModel):
    cited_source_ids: list[str]
    missing_source_ids: list[str]
    invalid_citations: list[str]
    grounding_ratio: float
    is_grounded: bool


class ResearchResponse(BaseModel):
    question: str
    answer: str
    sources: list[RetrievedDocument]
    grounding: GroundingAssessment
    metrics: PipelineMetrics
