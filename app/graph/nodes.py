from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.graph.prompts import (
    ANALYST_SYSTEM,
    CODE_EXECUTOR_SYSTEM,
    CRITIC_SYSTEM,
    PLANNER_SYSTEM,
    RESEARCHER_SYSTEM,
    SYNTHESIZER_SYSTEM,
)
from app.graph.state import AgentState


# ---------------------------------------------------------------------------
# Helper: extract JSON from an LLM response that may have markdown fences
# ---------------------------------------------------------------------------


def _parse_json_response(text: str) -> dict[str, Any]:
    """Try to parse the first JSON object found in ``text``."""
    # Strip markdown code fences if present
    cleaned = re.sub(r"```(?:json)?\s*", "", text).strip().rstrip("```").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback: extract content between first { and last }
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1:
            return json.loads(cleaned[start : end + 1])
        raise


# ---------------------------------------------------------------------------
# Node factory
# The builder module calls these factories and injects the LLM instances so
# that nodes remain decoupled from the graph construction.
# ---------------------------------------------------------------------------


def make_planner_node(llm: Any):
    """Return a planner node function bound to ``llm``."""

    def planner(state: AgentState) -> dict[str, Any]:
        messages = [
            SystemMessage(content=PLANNER_SYSTEM),
            HumanMessage(
                content=(
                    f"Research query: {state['query']}\n\n"
                    f"Current iteration: {state['iteration']}\n"
                    f"Research so far: {state.get('research', '')[:2000]}\n"
                    f"Analysis so far: {state.get('analysis', '')[:2000]}\n"
                    f"Code output so far: {state.get('code_output', '')[:1000]}\n"
                    f"Last critique: {state.get('critique', '')}\n"
                    f"Quality score: {state.get('quality_score', 0.0)}"
                )
            ),
        ]
        response = llm.invoke(messages)
        parsed = _parse_json_response(response.content)
        return {
            "next": parsed.get("next", "researcher"),
            "plan": parsed.get("plan", ""),
            "iteration": state.get("iteration", 0) + 1,
            "messages": [AIMessage(content=response.content, name="planner")],
        }

    return planner


def make_researcher_node(llm_with_tools: Any):
    """Return a researcher node function bound to ``llm_with_tools``."""

    def researcher(state: AgentState) -> dict[str, Any]:
        messages = [
            SystemMessage(content=RESEARCHER_SYSTEM),
            HumanMessage(
                content=(
                    f"Plan: {state.get('plan', '')}\n\n"
                    f"Query: {state['query']}\n\n"
                    "Please research this thoroughly using the available tools."
                )
            ),
        ]
        response = llm_with_tools.invoke(messages)
        new_research = state.get("research", "") + "\n\n" + response.content
        return {
            "research": new_research.strip(),
            "messages": [AIMessage(content=response.content, name="researcher")],
        }

    return researcher


def make_analyst_node(llm_with_tools: Any):
    """Return an analyst node function bound to ``llm_with_tools``."""

    def analyst(state: AgentState) -> dict[str, Any]:
        messages = [
            SystemMessage(content=ANALYST_SYSTEM),
            HumanMessage(
                content=(
                    f"Plan: {state.get('plan', '')}\n\n"
                    f"Query: {state['query']}\n\n"
                    f"Research gathered: {state.get('research', '')[:3000]}\n\n"
                    "Please analyse the data using the available tools."
                )
            ),
        ]
        response = llm_with_tools.invoke(messages)
        new_analysis = state.get("analysis", "") + "\n\n" + response.content
        return {
            "analysis": new_analysis.strip(),
            "messages": [AIMessage(content=response.content, name="analyst")],
        }

    return analyst


def make_code_executor_node(llm_with_tools: Any):
    """Return a code_executor node function bound to ``llm_with_tools``."""

    def code_executor(state: AgentState) -> dict[str, Any]:
        messages = [
            SystemMessage(content=CODE_EXECUTOR_SYSTEM),
            HumanMessage(
                content=(
                    f"Plan: {state.get('plan', '')}\n\n"
                    f"Query: {state['query']}\n\n"
                    f"Research: {state.get('research', '')[:2000]}\n\n"
                    f"Analysis: {state.get('analysis', '')[:2000]}\n\n"
                    "Please write and execute Python code to support the research."
                )
            ),
        ]
        response = llm_with_tools.invoke(messages)
        new_code_output = state.get("code_output", "") + "\n\n" + response.content
        return {
            "code_output": new_code_output.strip(),
            "messages": [AIMessage(content=response.content, name="code_executor")],
        }

    return code_executor


def make_synthesizer_node(llm: Any):
    """Return a synthesizer node function bound to ``llm``.

    This node is placed *after* the human-in-the-loop interrupt so it will
    only execute after approval.
    """

    def synthesizer(state: AgentState) -> dict[str, Any]:
        messages = [
            SystemMessage(content=SYNTHESIZER_SYSTEM),
            HumanMessage(
                content=(
                    f"Research query: {state['query']}\n\n"
                    f"Research findings:\n{state.get('research', '')}\n\n"
                    f"Data analysis:\n{state.get('analysis', '')}\n\n"
                    f"Code outputs:\n{state.get('code_output', '')}\n\n"
                    f"Critique to address:\n{state.get('critique', '')}\n\n"
                    "Please synthesise a comprehensive final report."
                )
            ),
        ]
        response = llm.invoke(messages)
        return {
            "final_report": response.content,
            "messages": [AIMessage(content=response.content, name="synthesizer")],
        }

    return synthesizer


def make_critic_node(llm: Any, quality_threshold: float = 0.8):
    """Return a critic node function bound to ``llm``."""

    def critic(state: AgentState) -> dict[str, Any]:
        report = state.get("final_report") or state.get("research", "")
        messages = [
            SystemMessage(content=CRITIC_SYSTEM),
            HumanMessage(
                content=(
                    f"Research query: {state['query']}\n\n"
                    f"Report to evaluate:\n{report}"
                )
            ),
        ]
        response = llm.invoke(messages)
        try:
            parsed = _parse_json_response(response.content)
            score = float(parsed.get("quality_score", 0.5))
            critique_text = parsed.get("critique", response.content)
            routing = parsed.get("next", "planner" if score < quality_threshold else "end")
        except Exception:
            score = 0.5
            critique_text = response.content
            routing = "planner"

        return {
            "quality_score": score,
            "critique": critique_text,
            "next": routing,
            "messages": [AIMessage(content=response.content, name="critic")],
        }

    return critic
