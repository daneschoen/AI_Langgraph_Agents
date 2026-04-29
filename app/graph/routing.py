from __future__ import annotations

from app.graph.state import AgentState


# ---------------------------------------------------------------------------
# Planner routing
# ---------------------------------------------------------------------------

PLANNER_TARGETS = {"researcher", "analyst", "code_executor", "synthesizer", "end"}


def route_planner(state: AgentState) -> str:
    """Decide which agent to call next based on the planner's decision.

    Falls back to 'researcher' if the decision is not recognised, and forces
    'synthesizer' once max_iterations is reached.
    """
    iteration = state.get("iteration", 0)
    from app.config import get_settings

    max_iter = get_settings().max_iterations

    if iteration >= max_iter:
        return "synthesizer"

    next_agent = state.get("next", "researcher")
    if next_agent not in PLANNER_TARGETS:
        return "researcher"
    return next_agent


# ---------------------------------------------------------------------------
# Agent routing (researcher / analyst / code_executor)
# ---------------------------------------------------------------------------


def route_researcher(state: AgentState) -> str:
    """After researcher runs: go to tool node if tool calls present, else planner."""
    messages = state.get("messages", [])
    if messages:
        last = messages[-1]
        if hasattr(last, "tool_calls") and last.tool_calls:
            return "researcher_tools"
    return "planner"


def route_analyst(state: AgentState) -> str:
    """After analyst runs: go to tool node if tool calls present, else planner."""
    messages = state.get("messages", [])
    if messages:
        last = messages[-1]
        if hasattr(last, "tool_calls") and last.tool_calls:
            return "analyst_tools"
    return "planner"


def route_code_executor(state: AgentState) -> str:
    """After code_executor runs: go to tool node if tool calls present, else planner."""
    messages = state.get("messages", [])
    if messages:
        last = messages[-1]
        if hasattr(last, "tool_calls") and last.tool_calls:
            return "code_executor_tools"
    return "planner"


# ---------------------------------------------------------------------------
# Critic routing
# ---------------------------------------------------------------------------


def route_critic(state: AgentState) -> str:
    """Route from critic to planner (re-iterate) or END."""
    return state.get("next", "planner")
