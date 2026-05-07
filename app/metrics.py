from __future__ import annotations

from app.config import Settings
from app.models import PipelineMetrics, StepMetrics


def estimate_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    settings: Settings,
) -> float:
    input_cost = prompt_tokens / 1_000_000 * settings.input_cost_per_1m_tokens
    output_cost = completion_tokens / 1_000_000 * settings.output_cost_per_1m_tokens
    return round(input_cost + output_cost, 8)


def build_pipeline_metrics(
    steps: dict[str, StepMetrics],
    prompt_tokens: int,
    completion_tokens: int,
    settings: Settings,
) -> PipelineMetrics:
    total_latency_ms = round(sum(step.latency_ms for step in steps.values()), 2)
    total_tokens = prompt_tokens + completion_tokens
    elapsed_seconds = max(total_latency_ms / 1000, 0.001)

    return PipelineMetrics(
        total_latency_ms=total_latency_ms,
        tokens_per_second=round(total_tokens / elapsed_seconds, 2),
        estimated_cost_usd=estimate_cost_usd(prompt_tokens, completion_tokens, settings),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        steps=steps,
    )
