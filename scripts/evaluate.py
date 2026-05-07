from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from statistics import mean
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import get_settings
from app.pipeline import ResearchPipeline


@dataclass(frozen=True)
class EvalCase:
    question: str
    expected_keywords: tuple[str, ...]


EVAL_CASES = [
    EvalCase("What is retrieval-augmented generation?", ("retrieval", "generation", "sources")),
    EvalCase("How does FAISS support vector search?", ("vector", "similarity", "search")),
    EvalCase("Why are Sentence-BERT embeddings useful?", ("embeddings", "semantic", "search")),
    EvalCase("What does a router agent do?", ("router", "workflow", "agent")),
    EvalCase("How can citations improve grounding?", ("citation", "grounding", "sources")),
    EvalCase("What metrics matter for LLM observability?", ("latency", "tokens", "cost")),
    EvalCase("Why use LangGraph for agent workflows?", ("graph", "state", "workflow")),
    EvalCase("What is MCP used for in this project?", ("tool", "citation", "client")),
    EvalCase("Why deploy FastAPI on Cloud Run?", ("container", "scale", "api")),
    EvalCase("How should RAG systems be evaluated?", ("keywords", "grounding", "latency")),
    EvalCase("What are the main agents in this system?", ("router", "search", "citation")),
    EvalCase("How does semantic search retrieve documents?", ("embeddings", "query", "similar")),
    EvalCase("What does the analysis agent synthesize?", ("answer", "sources", "question")),
    EvalCase("How is cost estimated for a request?", ("tokens", "cost", "request")),
    EvalCase("What makes an answer grounded?", ("supported", "evidence", "sources")),
]

QUALITY_PASS_THRESHOLD = 2 / 3


def score_answer(answer: str, expected_keywords: tuple[str, ...]) -> float:
    normalized = answer.lower()
    hits = sum(1 for keyword in expected_keywords if keyword.lower() in normalized)
    return hits / len(expected_keywords)


def main() -> None:
    pipeline = ResearchPipeline(get_settings())
    results = []

    for index, case in enumerate(EVAL_CASES, start=1):
        response = pipeline.run(case.question, top_k=5)
        quality = score_answer(response.answer, case.expected_keywords)
        passed = quality >= QUALITY_PASS_THRESHOLD and response.grounding.is_grounded
        results.append((response, quality, passed))

        status = "PASS" if passed else "FAIL"
        print(
            f"{index:02d}. {status} | quality={quality:.2f} "
            f"grounding={response.grounding.grounding_ratio:.2f} "
            f"latency_ms={response.metrics.total_latency_ms:.2f} "
            f"cost=${response.metrics.estimated_cost_usd:.8f}"
        )

    pass_rate = sum(1 for _, _, passed in results if passed) / len(results)
    avg_quality = mean(quality for _, quality, _ in results)
    avg_latency = mean(response.metrics.total_latency_ms for response, _, _ in results)
    total_cost = sum(response.metrics.estimated_cost_usd for response, _, _ in results)

    print("\nSummary")
    print(f"cases={len(results)}")
    print(f"pass_rate={pass_rate:.2%}")
    print(f"avg_quality={avg_quality:.2f}")
    print(f"avg_latency_ms={avg_latency:.2f}")
    print(f"total_cost=${total_cost:.8f}")


if __name__ == "__main__":
    main()
