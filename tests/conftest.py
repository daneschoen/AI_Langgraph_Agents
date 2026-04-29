from __future__ import annotations

import asyncio
from typing import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

# ---------------------------------------------------------------------------
# Patch heavy dependencies before importing app code
# ---------------------------------------------------------------------------

# Provide dummy env vars so pydantic-settings won't error
import os

os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-test-key")
os.environ.setdefault("TAVILY_API_KEY", "tvly-test-key")


def _make_mock_graph():
    """Return a mock compiled graph that streams one state event and completes."""

    class _MockGraph:
        def stream(self, input_state, config=None, stream_mode="values"):
            """Yield a single fake state snapshot and stop (no interrupt)."""
            from langchain_core.messages import AIMessage

            fake_state = {
                "messages": [AIMessage(content="Research done.", name="researcher")],
                "query": input_state.get("query", "test") if input_state else "test",
                "research": "Mock research findings.",
                "analysis": "",
                "code_output": "",
                "critique": "",
                "quality_score": 0.9,
                "iteration": 1,
                "plan": "Search the web for information.",
                "next": "synthesizer",
                "final_report": "# Mock Report\n\nThis is a test.",
                "metadata": {},
            }
            yield fake_state
            # No more events — simulates graph reaching END without interrupt

    return _MockGraph()


@pytest.fixture(scope="session", autouse=True)
def mock_compiled_graph():
    """Session-scoped fixture that replaces get_compiled_graph for all tests."""
    mock_graph = _make_mock_graph()
    with patch("app.graph.builder.get_compiled_graph", return_value=mock_graph):
        with patch("app.graph.builder._build_graph", return_value=mock_graph):
            with patch("app.graph.builder._graph_cache", mock_graph):
                yield mock_graph


@pytest.fixture(scope="session")
def event_loop():
    """Use a single event loop for the session."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture(scope="session")
async def test_client() -> AsyncGenerator[AsyncClient, None]:
    """Session-scoped async HTTP client pointed at the FastAPI app."""
    # Import after patching
    from app.main import app

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        yield client


@pytest.fixture
def anyio_backend():
    return "asyncio"
