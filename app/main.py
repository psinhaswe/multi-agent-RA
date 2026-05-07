from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI

from app.config import get_settings
from app.models import ResearchRequest, ResearchResponse
from app.pipeline import ResearchPipeline


app = FastAPI(
    title="Multi-Agent Research Assistant",
    version="0.1.0",
    description="Grounded multi-agent research over a seeded AI/ML corpus.",
)


@lru_cache
def get_pipeline() -> ResearchPipeline:
    return ResearchPipeline(get_settings())


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/research", response_model=ResearchResponse)
def research(request: ResearchRequest) -> ResearchResponse:
    return get_pipeline().run(request.question, top_k=request.top_k)
