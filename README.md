# Multi-Agent Research Assistant

A multi-agent research system deployed on Google Cloud Run that answers questions by searching a document corpus, synthesizing information, and returning grounded answers with citations and full observability metrics.

## What It Does

The system exposes a FastAPI endpoint for research questions. For each request, it returns:

- A synthesized answer
- Source citations for the answer
- A grounding assessment that checks whether the answer is supported by retrieved sources
- Observability metrics, including tokens per second, estimated cost per request, and latency for each pipeline step

## Project Structure

```text
app/
  agents/              # Router, search, analysis, and citation agents
  data/                # Seed AI/ML document corpus
  main.py              # FastAPI application
  mcp_server.py        # Standalone MCP citation server
  pipeline.py          # LangGraph orchestration
  retrieval.py         # FAISS + Sentence-BERT vector search
scripts/
  evaluate.py          # 15-query evaluation runner
tests/
  test_citation_agent.py
```

## Local Setup

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Copy the example environment file:

```bash
cp .env.example .env
```

Gemini is optional for local smoke testing. If `RA_GEMINI_API_KEY` is not set, the analysis agent uses a deterministic fallback answer generator so the retrieval, citation, metrics, API, and evaluation flows still run.

The first retrieval run downloads the Sentence-BERT embedding model. After it is cached, set `RA_EMBEDDING_LOCAL_FILES_ONLY=true` to force offline loading.

The default corpus is intentionally small and focused on AI/ML topics. If a question is outside that corpus, the app should return an insufficient-evidence answer instead of citing unrelated documents. Tune this behavior with `RA_MIN_RELEVANCE_SCORE`.

For real LLM synthesis, set:

```bash
RA_GEMINI_API_KEY=your-gemini-api-key
RA_GEMINI_MODEL=gemini-2.5-flash
```

## Run the API

```bash
uvicorn app.main:app --reload
```

Health check:

```bash
curl http://localhost:8000/health
```

Research request:

```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"question":"How does RAG improve grounding?","top_k":5}'
```

## How It Works

The application uses LangGraph to orchestrate four specialized agents in a ReAct-style pipeline.

### 1. Router Agent

Receives the user query and plans which tools or agents should be invoked.

The current implementation routes all queries through the full pipeline, but it is designed to support conditional routing for simple versus complex questions.

### 2. Search Agent

Performs retrieval-augmented generation over a FAISS vector index using Sentence-BERT embeddings.

The index is seeded with AI and machine learning documents. For each query, the agent returns the top 5 most relevant passages with similarity scores.

### 3. Analysis Agent

Takes the user query and retrieved documents, then sends them to Google Gemini with a structured prompt that requires source citation.

The agent returns a synthesized answer grounded in the retrieved search results.

### 4. Citation Agent

Parses the generated answer for source references, validates that citations map to real retrieved sources, and computes a grounding ratio.

The grounding ratio represents the percentage of retrieved sources that were actually cited in the final answer.

This agent is also exposed as an MCP server, allowing any MCP-compatible client to call the citation tool independently.

## Observability

After the agent pipeline completes, the observability layer computes:

- Tokens per second
- Estimated Gemini cost per request
- Per-step latency for each agent
- Total request latency

These metrics make the system easier to debug, optimize, and evaluate as a production-style LLM application.

## Evaluation

The evaluation pipeline runs 15 test queries with expected keywords and reports:

- Answer quality scores
- Grounding checks
- Pass/fail rates
- Average latency
- Total estimated cost

Run it with:

```bash
python scripts/evaluate.py
```

## MCP Citation Server

The citation agent can also run as an MCP server:

```bash
python -m app.mcp_server
```

It exposes a `validate_citations` tool that accepts an answer and a list of source dictionaries, then returns cited sources, missing sources, invalid citations, grounding ratio, and grounded status.

## Tests

```bash
pytest
```

## Deploy to Cloud Run

Build and deploy the container:

```bash
gcloud builds submit --tag gcr.io/PROJECT_ID/multi-agent-ra
gcloud run deploy multi-agent-ra \
  --image gcr.io/PROJECT_ID/multi-agent-ra \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --set-env-vars RA_GEMINI_API_KEY=your-gemini-api-key
```

Replace `PROJECT_ID` with your Google Cloud project ID.

## Tech Stack

- LangGraph for agent orchestration, ReAct-style flow, and state management
- Google Gemini API as the backbone LLM
- FAISS and Sentence-BERT for vector search and retrieval
- FastAPI for the REST API
- MCP Python SDK for exposing the citation tool as an MCP server
- Google Cloud Run for deployment
- Python throughout the stack

## What This Project Demonstrates

- Multi-agent systems with specialized tool agents
- ReAct-style reasoning and acting
- Retrieval-augmented generation over a document corpus
- MCP server implementation
- LLM-native observability metrics
- Evaluation with ground-truth keyword scoring
- Cloud deployment on Google Cloud Platform
