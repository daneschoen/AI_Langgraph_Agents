# Agentic AI — LangGraph Research API

Production-grade multi-agent research pipeline powered by [LangGraph](https://github.com/langchain-ai/langgraph) and Claude. Accepts a natural-language query, orchestrates a team of specialised agents to research, analyse, and code, then synthesises a structured Markdown report — with human-in-the-loop approval before the final synthesis step.

---

## Architecture

![Agent workflow diagram](diagram_flowchart.png)

```
                        ┌─────────────────────────────────────────────┐
                        │                  LangGraph                   │
                        │                                              │
  query ──► Planner ───►│─► Researcher  ──► researcher_tools          │
                        │─► Data Analyst──► analyst_tools             │
                        │─► Code Executor─► code_executor_tools       │
                        │                                              │
                        │   ⚡ interrupt_before=["synthesizer"]        │
                        │                                              │
  approve ─────────────►│─► Synthesizer ──► Critic ──► (loop | END)  │
                        └─────────────────────────────────────────────┘
```

### Agents

| Agent | Model | Tools |
|---|---|---|
| **Planner / Orchestrator** | claude-sonnet-4-6 | — |
| **Researcher** | claude-sonnet-4-6 | `web_search_tool`, `scrape_url` |
| **Data Analyst** | claude-sonnet-4-6 | `load_dataframe`, `statistical_tests` |
| **Code Executor** | claude-sonnet-4-6 | `python_repl_tool` |
| **Synthesizer** | claude-sonnet-4-6 | — |
| **Quality Critic** | claude-sonnet-4-6 | — |

The Critic scores the final report (0–1). If the score is below `QUALITY_THRESHOLD` (default 0.8) and `MAX_ITERATIONS` has not been reached, it loops back to the Planner for another pass.

---

## API

Base URL: `http://localhost:8000/api/v1`

Interactive docs: `http://localhost:8000/api/v1/docs`

### Run lifecycle

```
POST   /runs                     Create and start a run
GET    /runs                     List runs (paginated)
GET    /runs/{run_id}            Get run detail
GET    /runs/{run_id}/stream     Stream events via SSE
POST   /runs/{run_id}/approve    Approve synthesis (human-in-the-loop)
POST   /runs/{run_id}/reject     Reject a run
GET    /runs/{run_id}/report     Fetch the final Markdown report
```

### Run states

```
PENDING → RUNNING → AWAITING_APPROVAL → RESUMING → COMPLETED
                                      ↘ FAILED
```

### Server-Sent Events

Connect to `/runs/{run_id}/stream` to receive real-time events:

```
event: state_update     # emitted after each agent node
event: interrupt        # graph paused at synthesizer, awaiting approval
event: completed        # final report ready
event: failed           # run errored
event: heartbeat        # keep-alive (every 15 s)
```

### Health

```
GET /health             Liveness probe
GET /health/ready       Readiness probe (checks graph compiled)
```

---

## Getting started

### 1. Prerequisites

- Python 3.11+
- An [Anthropic API key](https://console.anthropic.com/)
- A [Tavily API key](https://app.tavily.com/)

### 2. Install

```bash
cd agentic_ai
python -m venv .venv
source .venv/bin/activate

pip install -e ".[dev]"
```

### 3. Configure

```bash
cp .env.example .env
# Edit .env and fill in ANTHROPIC_API_KEY and TAVILY_API_KEY
```

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | **required** | Anthropic API key |
| `TAVILY_API_KEY` | **required** | Tavily search API key |
| `LLM_MODEL` | `claude-sonnet-4-6` | Claude model identifier |
| `LLM_TEMPERATURE` | `0.0` | Sampling temperature |
| `MAX_ITERATIONS` | `10` | Max agent loop iterations |
| `QUALITY_THRESHOLD` | `0.8` | Critic score needed to skip re-planning |
| `CORS_ORIGINS` | `["http://localhost:3000"]` | Allowed CORS origins |
| `DEBUG` | `false` | Verbose logging + hot reload |

### 4. Run

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

---

## Docker

```bash
# Build and start
docker compose up --build

# Stop
docker compose down
```

The container exposes port `8000` and reads credentials from `.env`.

---

## Example script

Run the full pipeline interactively from the command line (no HTTP server needed):

```bash
python scripts/run_example.py --query "What are the most significant AI breakthroughs in 2024?"

# Skip the interactive approval prompt
python scripts/run_example.py --auto-approve
```

The script streams Phase 1 events to stdout, pauses at the synthesizer interrupt, and (if approved) streams Phase 2 through to the final report.

---

## Testing

```bash
pytest                          # all tests
pytest -v tests/test_runs.py    # specific module
pytest --cov=app                # with coverage
```

Tests use an `AsyncClient` against the real FastAPI app with the compiled graph mocked out, so they run without API keys.

---

## Project structure

```
agentic_ai/
├── app/
│   ├── main.py                 FastAPI app factory + lifespan
│   ├── config.py               pydantic-settings Settings
│   ├── dependencies.py         FastAPI Depends() injectors
│   ├── api/v1/
│   │   ├── health.py           GET /health, GET /health/ready
│   │   ├── runs.py             Run lifecycle endpoints
│   │   └── threads.py          Thread management endpoints
│   ├── graph/
│   │   ├── state.py            AgentState TypedDict
│   │   ├── prompts.py          System prompts for all 6 agents
│   │   ├── tools.py            Tool definitions (Tavily, scraper, pandas, scipy, REPL)
│   │   ├── nodes.py            Agent node functions
│   │   ├── routing.py          Conditional edge routing functions
│   │   └── builder.py          get_compiled_graph() — lazy singleton
│   ├── models/
│   │   ├── requests.py         CreateRunRequest, ApproveRunRequest, RejectRunRequest
│   │   └── responses.py        RunStatus enum, RunRecord, RunDetail, RunListResponse
│   ├── services/
│   │   └── run_service.py      RunStore — async/sync bridge, SSE queue, ThreadPoolExecutor
│   └── core/
│       ├── logging.py          structlog JSON/console logger
│       └── exceptions.py       Domain exceptions + FastAPI handlers
├── tests/
│   ├── conftest.py             AsyncClient fixture, mocked graph
│   ├── test_health.py
│   ├── test_runs.py
│   └── test_review.py
├── scripts/
│   └── run_example.py          CLI demo — runs graph without the HTTP server
├── .env.example
├── pyproject.toml
├── Dockerfile
└── docker-compose.yml
```

---

## Key design decisions

**SSE + async/sync bridge** — LangGraph's `.stream()` is synchronous. `RunService` runs it in a `ThreadPoolExecutor` and bridges events into an `asyncio.Queue` that the async SSE generator consumes, keeping the FastAPI event loop unblocked.

**Human-in-the-loop** — The graph is compiled with `interrupt_before=["synthesizer"]`. After Phase 1 completes, the run transitions to `AWAITING_APPROVAL`. A `POST /runs/{id}/approve` call resumes the graph from its `MemorySaver` checkpoint.

**Thread-safe lazy init** — `get_compiled_graph()` uses a double-checked lock so the graph is compiled exactly once, even under concurrent startup requests.
