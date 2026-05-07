from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, StateGraph

from app.agents.analysis import AnalysisAgent, AnalysisResult
from app.agents.citation import CitationAgent
from app.agents.router import route_query
from app.agents.search import SearchAgent
from app.config import Settings
from app.metrics import build_pipeline_metrics
from app.models import GroundingAssessment, ResearchResponse, RetrievedDocument, StepMetrics
from app.retrieval import VectorStore
from app.timing import timed_step


class ResearchState(TypedDict, total=False):
    question: str
    top_k: int
    route: dict[str, object]
    documents: list[RetrievedDocument]
    analysis: AnalysisResult
    grounding: GroundingAssessment
    steps: dict[str, StepMetrics]


class ResearchPipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        vector_store = VectorStore(
            settings.data_path,
            settings.embedding_model,
            local_files_only=settings.embedding_local_files_only,
        )
        self.search_agent = SearchAgent(
            vector_store,
            min_relevance_score=settings.min_relevance_score,
        )
        self.analysis_agent = AnalysisAgent(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            fallback_without_gemini=settings.fallback_without_gemini,
        )
        self.citation_agent = CitationAgent()
        self.graph = self._build_graph()

    def run(self, question: str, top_k: int = 5) -> ResearchResponse:
        state = self.graph.invoke(
            {
                "question": question,
                "top_k": top_k,
                "steps": {},
            }
        )
        analysis = state["analysis"]
        metrics = build_pipeline_metrics(
            steps=state["steps"],
            prompt_tokens=analysis.prompt_tokens,
            completion_tokens=analysis.completion_tokens,
            settings=self.settings,
        )

        return ResearchResponse(
            question=question,
            answer=analysis.answer,
            sources=state["documents"],
            grounding=state["grounding"],
            metrics=metrics,
        )

    def _build_graph(self):
        graph = StateGraph(ResearchState)
        graph.add_node("router", self._router_node)
        graph.add_node("search", self._search_node)
        graph.add_node("analysis", self._analysis_node)
        graph.add_node("citation", self._citation_node)

        graph.set_entry_point("router")
        graph.add_edge("router", "search")
        graph.add_edge("search", "analysis")
        graph.add_edge("analysis", "citation")
        graph.add_edge("citation", END)
        return graph.compile()

    def _router_node(self, state: ResearchState) -> ResearchState:
        steps = state["steps"]
        with timed_step(steps, "router"):
            route = route_query(state["question"])
        return {"route": route, "steps": steps}

    def _search_node(self, state: ResearchState) -> ResearchState:
        steps = state["steps"]
        with timed_step(
            steps,
            "search",
            top_k=state["top_k"],
            min_relevance_score=self.settings.min_relevance_score,
        ):
            documents = self.search_agent.search(state["question"], state["top_k"])
        steps["search"].metadata["returned"] = len(documents)
        return {"documents": documents, "steps": steps}

    def _analysis_node(self, state: ResearchState) -> ResearchState:
        steps = state["steps"]
        with timed_step(steps, "analysis", model=self.settings.gemini_model):
            analysis = self.analysis_agent.analyze(state["question"], state["documents"])
        steps["analysis"].metadata["provider"] = analysis.provider
        if analysis.error:
            steps["analysis"].metadata["error"] = analysis.error
        return {"analysis": analysis, "steps": steps}

    def _citation_node(self, state: ResearchState) -> ResearchState:
        steps = state["steps"]
        with timed_step(steps, "citation"):
            grounding = self.citation_agent.validate(
                state["analysis"].answer,
                state["documents"],
            )
        return {"grounding": grounding, "steps": steps}
