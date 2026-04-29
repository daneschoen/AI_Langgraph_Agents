from __future__ import annotations

import asyncio
import json
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, AsyncGenerator, Dict, List, Optional

from app.core.exceptions import RunNotFoundError, RunStateError, ThreadNotFoundError
from app.core.logging import get_logger
from app.models.responses import RunRecord, RunStatus, ThreadRecord

logger = get_logger(__name__)

# Sentinel value written to the queue when the background thread finishes
_QUEUE_DONE = object()


class RunStore:
    """In-process store for runs and their streaming queues.

    Thread-safety model
    -------------------
    * ``_runs`` and ``_thread_index`` are mutated only while holding ``_lock``.
    * ``_queues`` maps run_id → asyncio.Queue; the queue itself is thread-safe.
    * Background threads (sync LangGraph streaming) communicate with the async
      event loop via ``asyncio.run_coroutine_threadsafe``.
    """

    def __init__(self, max_workers: int = 4) -> None:
        self._runs: Dict[str, RunRecord] = {}
        # thread_id → list of run_ids (insertion order)
        self._thread_index: Dict[str, List[str]] = defaultdict(list)
        self._queues: Dict[str, asyncio.Queue] = {}
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="langgraph")
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _update_run(self, run_id: str, **kwargs: Any) -> RunRecord:
        """Atomically update a run record and return the updated record."""
        async with self._lock:
            record = self._runs.get(run_id)
            if record is None:
                raise RunNotFoundError(run_id)
            for key, value in kwargs.items():
                setattr(record, key, value)
            record.updated_at = datetime.utcnow()
            return record

    def _get_run_sync(self, run_id: str) -> RunRecord:
        """Non-async read — safe when called from a thread that holds no lock."""
        record = self._runs.get(run_id)
        if record is None:
            raise RunNotFoundError(run_id)
        return record

    # ------------------------------------------------------------------
    # Public API — run lifecycle
    # ------------------------------------------------------------------

    async def create_run(self, query: str, thread_id: Optional[str] = None) -> RunRecord:
        """Create a new RunRecord in PENDING state."""
        run_id = str(uuid.uuid4())
        tid = thread_id or str(uuid.uuid4())
        record = RunRecord(
            run_id=run_id,
            thread_id=tid,
            query=query,
            status=RunStatus.PENDING,
        )
        async with self._lock:
            self._runs[run_id] = record
            self._thread_index[tid].append(run_id)
            self._queues[run_id] = asyncio.Queue()
        logger.info("run_created", run_id=run_id, thread_id=tid, query=query[:80])
        return record

    async def get_run(self, run_id: str) -> RunRecord:
        """Return the RunRecord or raise RunNotFoundError."""
        async with self._lock:
            record = self._runs.get(run_id)
        if record is None:
            raise RunNotFoundError(run_id)
        return record

    async def list_runs(self, skip: int = 0, limit: int = 20) -> tuple[List[RunRecord], int]:
        """Return a paginated list of runs (newest first) and the total count."""
        async with self._lock:
            all_runs = list(self._runs.values())
        all_runs.sort(key=lambda r: r.created_at, reverse=True)
        return all_runs[skip : skip + limit], len(all_runs)

    # ------------------------------------------------------------------
    # Phase 1: start the graph (PENDING → RUNNING)
    # ------------------------------------------------------------------

    async def start_run(self, run_id: str) -> None:
        """Launch Phase 1 of the graph in a thread-pool executor.

        The graph streams until it hits the interrupt_before=["synthesizer"]
        checkpoint, at which point it signals AWAITING_APPROVAL.
        """
        from app.graph.builder import get_compiled_graph

        record = await self._update_run(run_id, status=RunStatus.RUNNING)
        graph = get_compiled_graph()
        queue = self._queues[run_id]
        loop = asyncio.get_event_loop()

        initial_state: Dict[str, Any] = {
            "messages": [],
            "query": record.query,
            "research": "",
            "analysis": "",
            "code_output": "",
            "critique": "",
            "quality_score": 0.0,
            "iteration": 0,
            "plan": "",
            "next": "researcher",
            "final_report": None,
            "metadata": {"run_id": run_id, "thread_id": record.thread_id},
        }

        def _stream_phase1() -> None:
            config = {"configurable": {"thread_id": record.thread_id}}
            try:
                for event in graph.stream(
                    initial_state,
                    config=config,
                    stream_mode="values",
                ):
                    asyncio.run_coroutine_threadsafe(
                        queue.put(("state", event)), loop
                    ).result(timeout=10)
                # Graph stopped — either reached interrupt or END
                asyncio.run_coroutine_threadsafe(
                    queue.put(("interrupt", None)), loop
                ).result(timeout=10)
            except Exception as exc:
                logger.exception("phase1_stream_error", run_id=run_id, exc=str(exc))
                asyncio.run_coroutine_threadsafe(
                    queue.put(("error", str(exc))), loop
                ).result(timeout=10)

        self._executor.submit(_stream_phase1)
        logger.info("phase1_started", run_id=run_id)

    # ------------------------------------------------------------------
    # Phase 2: resume after human approval (RESUMING → COMPLETED)
    # ------------------------------------------------------------------

    async def resume_run(self, run_id: str, comment: Optional[str] = None) -> None:
        """Resume the graph from the synthesizer interrupt after human approval."""
        from app.graph.builder import get_compiled_graph

        record = await self.get_run(run_id)
        if record.status != RunStatus.AWAITING_APPROVAL:
            raise RunStateError(run_id, record.status, RunStatus.AWAITING_APPROVAL)

        await self._update_run(
            run_id,
            status=RunStatus.RESUMING,
            approval_comment=comment,
        )

        graph = get_compiled_graph()
        queue = self._queues[run_id]
        loop = asyncio.get_event_loop()

        def _stream_phase2() -> None:
            config = {"configurable": {"thread_id": record.thread_id}}
            try:
                # Pass None as input to continue from the checkpoint
                for event in graph.stream(
                    None,
                    config=config,
                    stream_mode="values",
                ):
                    asyncio.run_coroutine_threadsafe(
                        queue.put(("state", event)), loop
                    ).result(timeout=10)
                asyncio.run_coroutine_threadsafe(
                    queue.put(("completed", None)), loop
                ).result(timeout=10)
            except Exception as exc:
                logger.exception("phase2_stream_error", run_id=run_id, exc=str(exc))
                asyncio.run_coroutine_threadsafe(
                    queue.put(("error", str(exc))), loop
                ).result(timeout=10)

        self._executor.submit(_stream_phase2)
        logger.info("phase2_started", run_id=run_id)

    # ------------------------------------------------------------------
    # Reject a run
    # ------------------------------------------------------------------

    async def reject_run(self, run_id: str, feedback: str) -> RunRecord:
        """Mark a run as FAILED with rejection feedback."""
        record = await self.get_run(run_id)
        if record.status != RunStatus.AWAITING_APPROVAL:
            raise RunStateError(run_id, record.status, RunStatus.AWAITING_APPROVAL)
        updated = await self._update_run(
            run_id,
            status=RunStatus.FAILED,
            rejection_feedback=feedback,
            error=f"Rejected by reviewer: {feedback}",
        )
        # Signal any active SSE consumers to stop
        queue = self._queues.get(run_id)
        if queue:
            await queue.put(("error", f"Run rejected: {feedback}"))
        logger.info("run_rejected", run_id=run_id)
        return updated

    # ------------------------------------------------------------------
    # SSE streaming
    # ------------------------------------------------------------------

    async def get_sse_stream(self, run_id: str) -> AsyncGenerator[str, None]:
        """Async generator that yields SSE-formatted strings for a given run.

        Event types
        -----------
        state_update  — a graph state snapshot was emitted
        interrupt     — graph paused at synthesizer (awaiting approval)
        completed     — graph finished successfully
        error         — an error occurred
        heartbeat     — keepalive sent every 30 s when no events arrive
        """
        record = await self.get_run(run_id)  # raises if not found
        queue = self._queues.get(run_id)
        if queue is None:
            yield _sse_event("error", {"message": f"No queue for run {run_id}"})
            return

        while True:
            try:
                event_type, payload = await asyncio.wait_for(queue.get(), timeout=30.0)
            except asyncio.TimeoutError:
                yield _sse_event("heartbeat", {"run_id": run_id})
                continue

            if event_type == "state":
                # Extract the node name from the last message's .name attribute
                node_name = _extract_node_name(payload)
                iteration = payload.get("iteration", 0)
                quality_score = payload.get("quality_score", 0.0)

                # Persist partial state snapshot
                await self._update_run(
                    run_id,
                    iteration=iteration,
                    quality_score=quality_score,
                    last_state_snapshot=_safe_snapshot(payload),
                )

                yield _sse_event(
                    "state_update",
                    {
                        "run_id": run_id,
                        "node": node_name,
                        "iteration": iteration,
                        "quality_score": quality_score,
                    },
                )

            elif event_type == "interrupt":
                await self._update_run(run_id, status=RunStatus.AWAITING_APPROVAL)
                yield _sse_event("interrupt", {"run_id": run_id, "message": "Awaiting human approval"})
                return  # SSE consumer should re-connect after approval

            elif event_type == "completed":
                # Extract final report from the last state snapshot
                record = await self.get_run(run_id)
                snapshot = record.last_state_snapshot or {}
                final_report = snapshot.get("final_report")
                await self._update_run(
                    run_id,
                    status=RunStatus.COMPLETED,
                    final_report=final_report,
                )
                yield _sse_event("completed", {"run_id": run_id})
                return

            elif event_type == "error":
                await self._update_run(run_id, status=RunStatus.FAILED, error=str(payload))
                yield _sse_event("error", {"run_id": run_id, "message": str(payload)})
                return

    # ------------------------------------------------------------------
    # Thread operations
    # ------------------------------------------------------------------

    async def list_threads(self) -> List[ThreadRecord]:
        """Return a summary record for every known thread."""
        async with self._lock:
            snapshot = dict(self._thread_index)
            runs_snapshot = dict(self._runs)

        result: List[ThreadRecord] = []
        for tid, run_ids in snapshot.items():
            runs = [runs_snapshot[rid] for rid in run_ids if rid in runs_snapshot]
            runs.sort(key=lambda r: r.created_at)
            latest = runs[-1] if runs else None
            result.append(
                ThreadRecord(
                    thread_id=tid,
                    run_count=len(runs),
                    run_ids=[r.run_id for r in runs],
                    latest_status=latest.status if latest else None,
                    created_at=runs[0].created_at if runs else None,
                )
            )
        return result

    async def delete_thread(self, thread_id: str) -> None:
        """Delete a thread and all its associated runs from the store."""
        async with self._lock:
            run_ids = self._thread_index.pop(thread_id, None)
            if run_ids is None:
                raise ThreadNotFoundError(thread_id)
            for rid in run_ids:
                self._runs.pop(rid, None)
                self._queues.pop(rid, None)
        logger.info("thread_deleted", thread_id=thread_id, run_ids=run_ids)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def shutdown(self) -> None:
        """Shutdown the thread-pool executor gracefully."""
        self._executor.shutdown(wait=False)


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_run_store: Optional[RunStore] = None


def get_run_store() -> RunStore:
    """Return the application-level RunStore singleton."""
    global _run_store
    if _run_store is None:
        _run_store = RunStore()
    return _run_store


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _sse_event(event_type: str, data: Any) -> str:
    """Format a Server-Sent Event string."""
    return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"


def _extract_node_name(state: Dict[str, Any]) -> str:
    """Best-effort extraction of the node that produced the last message."""
    messages = state.get("messages", [])
    if messages:
        last = messages[-1]
        if hasattr(last, "name") and last.name:
            return last.name
    return "unknown"


def _safe_snapshot(state: Dict[str, Any]) -> Dict[str, Any]:
    """Return a JSON-serialisable subset of the graph state."""
    safe_keys = {
        "query", "research", "analysis", "code_output",
        "critique", "quality_score", "iteration", "plan",
        "next", "final_report",
    }
    return {k: v for k, v in state.items() if k in safe_keys}
