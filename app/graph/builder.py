from __future__ import annotations

import threading
from typing import Any, Optional

from langchain_anthropic import ChatAnthropic
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from app.graph.nodes import (
    make_analyst_node,
    make_code_executor_node,
    make_critic_node,
    make_planner_node,
    make_researcher_node,
    make_synthesizer_node,
)
from app.graph.routing import (
    route_analyst,
    route_code_executor,
    route_critic,
    route_planner,
    route_researcher,
)
from app.graph.state import AgentState
from app.graph.tools import build_all_tools

# Module-level cache — guarded by a lock so concurrent startup doesn't compile twice
_graph_cache: Optional[Any] = None
_graph_lock = threading.Lock()


def _build_graph() -> Any:
    """Build, compile, and return the LangGraph StateGraph.

    Called exactly once; subsequent calls return the cached instance.
    """
    from app.config import get_settings

    settings = get_settings()

    # ------------------------------------------------------------------
    # 1. Tools
    # ------------------------------------------------------------------
    all_tools = build_all_tools(tavily_api_key=settings.tavily_api_key)

    researcher_tools = [all_tools["web_search"], all_tools["scrape_url"]]
    analyst_tools = [all_tools["load_dataframe"], all_tools["statistical_tests"]]
    executor_tools = [all_tools["python_repl"]]

    # ------------------------------------------------------------------
    # 2. LLM instances (all share the same model, temperature=0)
    # ------------------------------------------------------------------
    base_llm = ChatAnthropic(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        anthropic_api_key=settings.anthropic_api_key,
    )

    researcher_llm = base_llm.bind_tools(researcher_tools)
    analyst_llm = base_llm.bind_tools(analyst_tools)
    executor_llm = base_llm.bind_tools(executor_tools)

    # ------------------------------------------------------------------
    # 3. Node factories
    # ------------------------------------------------------------------
    planner_node = make_planner_node(base_llm)
    researcher_node = make_researcher_node(researcher_llm)
    analyst_node = make_analyst_node(analyst_llm)
    code_executor_node = make_code_executor_node(executor_llm)
    synthesizer_node = make_synthesizer_node(base_llm)
    critic_node = make_critic_node(base_llm, quality_threshold=settings.quality_threshold)

    # Tool executor nodes (ToolNode automatically invokes all tool calls in
    # the last message and appends ToolMessages to the state)
    researcher_tool_node = ToolNode(researcher_tools)
    analyst_tool_node = ToolNode(analyst_tools)
    code_executor_tool_node = ToolNode(executor_tools)

    # ------------------------------------------------------------------
    # 4. Graph construction
    # ------------------------------------------------------------------
    graph = StateGraph(AgentState)

    # Agent nodes
    graph.add_node("planner", planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("analyst", analyst_node)
    graph.add_node("code_executor", code_executor_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("critic", critic_node)

    # Tool sub-nodes
    graph.add_node("researcher_tools", researcher_tool_node)
    graph.add_node("analyst_tools", analyst_tool_node)
    graph.add_node("code_executor_tools", code_executor_tool_node)

    # ------------------------------------------------------------------
    # 5. Edges
    # ------------------------------------------------------------------
    graph.set_entry_point("planner")

    # Planner → conditional dispatch
    graph.add_conditional_edges(
        "planner",
        route_planner,
        {
            "researcher": "researcher",
            "analyst": "analyst",
            "code_executor": "code_executor",
            "synthesizer": "synthesizer",
            "end": END,
        },
    )

    # Researcher → tool node or back to planner
    graph.add_conditional_edges(
        "researcher",
        route_researcher,
        {
            "researcher_tools": "researcher_tools",
            "planner": "planner",
        },
    )
    graph.add_edge("researcher_tools", "researcher")

    # Analyst → tool node or back to planner
    graph.add_conditional_edges(
        "analyst",
        route_analyst,
        {
            "analyst_tools": "analyst_tools",
            "planner": "planner",
        },
    )
    graph.add_edge("analyst_tools", "analyst")

    # Code executor → tool node or back to planner
    graph.add_conditional_edges(
        "code_executor",
        route_code_executor,
        {
            "code_executor_tools": "code_executor_tools",
            "planner": "planner",
        },
    )
    graph.add_edge("code_executor_tools", "code_executor")

    # Synthesizer → critic
    graph.add_edge("synthesizer", "critic")

    # Critic → re-plan or end
    graph.add_conditional_edges(
        "critic",
        route_critic,
        {
            "planner": "planner",
            "end": END,
        },
    )

    # ------------------------------------------------------------------
    # 6. Compile with interrupt_before synthesizer (human-in-the-loop)
    # ------------------------------------------------------------------
    checkpointer = MemorySaver()
    compiled = graph.compile(
        checkpointer=checkpointer,
        interrupt_before=["synthesizer"],
    )
    return compiled


def get_compiled_graph() -> Any:
    """Return the singleton compiled LangGraph instance.

    Thread-safe lazy initialisation — the graph is compiled on the first call
    and cached for all subsequent calls.
    """
    global _graph_cache
    if _graph_cache is not None:
        return _graph_cache
    with _graph_lock:
        # Double-checked locking
        if _graph_cache is None:
            _graph_cache = _build_graph()
    return _graph_cache
