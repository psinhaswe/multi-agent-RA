from __future__ import annotations

from contextlib import contextmanager
from time import perf_counter
from typing import Iterator

from app.models import StepMetrics


@contextmanager
def timed_step(metrics: dict[str, StepMetrics], name: str, **metadata: object) -> Iterator[None]:
    started = perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (perf_counter() - started) * 1000
        metrics[name] = StepMetrics(latency_ms=round(elapsed_ms, 2), metadata=dict(metadata))
