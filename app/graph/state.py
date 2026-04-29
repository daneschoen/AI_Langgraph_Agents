from __future__ import annotations

from typing import Annotated, Any, Optional, Sequence

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    """Shared state passed between all nodes in the research graph."""

    # Conversation / tool message history — uses LangGraph's merge reducer
    messages: Annotated[Sequence[BaseMessage], add_messages]

    # The original user research query
    query: str

    # Accumulated research text from the researcher agent
    research: str

    # Accumulated analysis text from the analyst agent
    analysis: str

    # Output from the code executor agent
    code_output: str

    # Critique text from the critic agent
    critique: str

    # Quality score assigned by the critic (0.0 – 1.0)
    quality_score: float

    # Number of planner→agent→planner cycles completed
    iteration: int

    # High-level plan produced by the planner
    plan: str

    # Routing decision from the planner / critic ("researcher" | "analyst" |
    # "code_executor" | "synthesizer" | "end")
    next: str

    # Final synthesised research report (Markdown)
    final_report: Optional[str]

    # Arbitrary metadata (thread_id, run_id, etc.) — optional, not inspected by nodes
    metadata: Optional[dict[str, Any]]
