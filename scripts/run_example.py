#!/usr/bin/env python3
"""Standalone example script — runs the LangGraph research pipeline directly.

Usage:
    python scripts/run_example.py

Requires a valid .env file (or exported environment variables):
    ANTHROPIC_API_KEY=sk-ant-...
    TAVILY_API_KEY=tvly-...

The script:
1. Builds and compiles the graph
2. Streams Phase 1 (planner → agents) and prints each event
3. Pauses at the synthesizer interrupt and asks for human input
4. If approved, streams Phase 2 (synthesizer → critic) and prints the final report
"""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

# Make sure the project root is on sys.path when running directly
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Load .env before importing app modules
from dotenv import load_dotenv

load_dotenv(ROOT / ".env")


def _divider(char: str = "─", width: int = 70) -> str:
    return char * width


def _print_event(event_type: str, data: dict) -> None:
    print(f"\n{'':>2}[{event_type.upper()}]")
    for k, v in data.items():
        if isinstance(v, str) and len(v) > 200:
            print(f"    {k}: {v[:200]}...")
        else:
            print(f"    {k}: {v}")


def run_example(query: str, auto_approve: bool = False) -> None:
    from app.graph.builder import get_compiled_graph
    from app.graph.state import AgentState

    print(_divider("="))
    print("  LangGraph Multi-Agent Research Pipeline — Example Run")
    print(_divider("="))
    print(f"  Query: {query}")
    print(_divider())

    graph = get_compiled_graph()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    initial_state: AgentState = {  # type: ignore[assignment]
        "messages": [],
        "query": query,
        "research": "",
        "analysis": "",
        "code_output": "",
        "critique": "",
        "quality_score": 0.0,
        "iteration": 0,
        "plan": "",
        "next": "researcher",
        "final_report": None,
        "metadata": {"thread_id": thread_id},
    }

    # ----------------------------------------------------------------
    # Phase 1 — stream until interrupt
    # ----------------------------------------------------------------
    print("\n  PHASE 1: Research & Analysis\n")
    last_state = None
    interrupted = False

    try:
        for event in graph.stream(initial_state, config=config, stream_mode="values"):
            last_state = event
            messages = event.get("messages", [])
            node_name = "unknown"
            if messages:
                last_msg = messages[-1]
                node_name = getattr(last_msg, "name", "unknown") or "unknown"

            _print_event(
                "state_update",
                {
                    "node": node_name,
                    "iteration": event.get("iteration", 0),
                    "quality_score": event.get("quality_score", 0.0),
                    "research_len": len(event.get("research", "")),
                    "analysis_len": len(event.get("analysis", "")),
                },
            )
    except Exception as exc:
        print(f"\n  [ERROR] Phase 1 failed: {exc}")
        return

    print(f"\n  {_divider()}")
    print("  PHASE 1 COMPLETE — Graph paused at synthesizer (interrupt).")
    print(f"  {_divider()}")

    if last_state:
        print(f"\n  Iteration count : {last_state.get('iteration', 0)}")
        print(f"  Quality score   : {last_state.get('quality_score', 0.0):.2f}")
        research_preview = (last_state.get("research") or "")[:400]
        if research_preview:
            print(f"\n  Research preview:\n    {research_preview}...")

    # ----------------------------------------------------------------
    # Human-in-the-loop decision
    # ----------------------------------------------------------------
    print(f"\n  {_divider()}")
    if auto_approve:
        approved = True
        print("  [AUTO-APPROVE] Automatically approving for demo purposes.")
    else:
        answer = input("\n  Approve synthesis? [y/N]: ").strip().lower()
        approved = answer in ("y", "yes")

    if not approved:
        print("\n  Run rejected. Exiting.")
        return

    print(f"\n  {_divider()}")
    print("  PHASE 2: Synthesis & Critique\n")

    # ----------------------------------------------------------------
    # Phase 2 — resume from checkpoint
    # ----------------------------------------------------------------
    try:
        for event in graph.stream(None, config=config, stream_mode="values"):
            last_state = event
            messages = event.get("messages", [])
            node_name = "unknown"
            if messages:
                last_msg = messages[-1]
                node_name = getattr(last_msg, "name", "unknown") or "unknown"

            _print_event(
                "state_update",
                {
                    "node": node_name,
                    "quality_score": event.get("quality_score", 0.0),
                    "has_report": bool(event.get("final_report")),
                },
            )
    except Exception as exc:
        print(f"\n  [ERROR] Phase 2 failed: {exc}")
        return

    # ----------------------------------------------------------------
    # Final report
    # ----------------------------------------------------------------
    print(f"\n  {_divider('=')}")
    print("  FINAL REPORT")
    print(f"  {_divider('=')}\n")

    if last_state:
        report = last_state.get("final_report") or "No report generated."
        print(report)
        print(f"\n  {_divider()}")
        print(f"  Quality score: {last_state.get('quality_score', 0.0):.2f}")
        print(f"  Thread ID    : {thread_id}")
    else:
        print("  No state captured from Phase 2.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run the LangGraph research pipeline example.")
    parser.add_argument(
        "--query",
        type=str,
        default="What are the most significant AI breakthroughs in 2024 and their impact on industry?",
        help="Research query to investigate",
    )
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Automatically approve the synthesis step (no interactive prompt)",
    )
    args = parser.parse_args()

    run_example(query=args.query, auto_approve=args.auto_approve)
