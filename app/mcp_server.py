from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from app.agents.citation import CitationAgent
from app.models import RetrievedDocument


mcp = FastMCP("citation-agent")
agent = CitationAgent()


@mcp.tool()
def validate_citations(answer: str, sources: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate that citations in an answer map to supplied source documents."""
    documents = [RetrievedDocument(**source) for source in sources]
    return agent.validate(answer, documents).model_dump()


if __name__ == "__main__":
    mcp.run()
