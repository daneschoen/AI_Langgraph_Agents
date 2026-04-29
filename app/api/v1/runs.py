from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse, StreamingResponse

from app.core.exceptions import RunStateError
from app.dependencies import run_store_dep
from app.models.requests import ApproveRunRequest, CreateRunRequest, RejectRunRequest
from app.models.responses import RunDetail, RunListResponse, RunStatus
from app.services.run_service import RunStore

router = APIRouter()

StoreDep = Annotated[RunStore, Depends(run_store_dep)]


# ---------------------------------------------------------------------------
# POST /runs  — create & start
# ---------------------------------------------------------------------------


@router.post(
    "",
    status_code=201,
    response_model=RunDetail,
    summary="Create and start a research run",
    description=(
        "Creates a new run for the given query and immediately starts Phase 1 "
        "(the planner→agents loop). The run will transition to AWAITING_APPROVAL "
        "when the graph reaches the synthesizer interrupt."
    ),
)
async def create_run(body: CreateRunRequest, store: StoreDep) -> RunDetail:
    record = await store.create_run(query=body.query, thread_id=body.thread_id)
    await store.start_run(record.run_id)
    # Re-fetch after start so the status reflects RUNNING
    record = await store.get_run(record.run_id)
    return RunDetail.from_record(record)


# ---------------------------------------------------------------------------
# GET /runs  — paginated list
# ---------------------------------------------------------------------------


@router.get(
    "",
    response_model=RunListResponse,
    summary="List research runs",
    description="Returns a paginated list of all runs, newest first.",
)
async def list_runs(
    store: StoreDep,
    skip: int = Query(default=0, ge=0, description="Number of records to skip"),
    limit: int = Query(default=20, ge=1, le=100, description="Maximum records to return"),
) -> RunListResponse:
    runs, total = await store.list_runs(skip=skip, limit=limit)
    return RunListResponse(
        items=[RunDetail.from_record(r) for r in runs],
        total=total,
        skip=skip,
        limit=limit,
    )


# ---------------------------------------------------------------------------
# GET /runs/{run_id}  — single run detail
# ---------------------------------------------------------------------------


@router.get(
    "/{run_id}",
    response_model=RunDetail,
    summary="Get a run by ID",
)
async def get_run(run_id: str, store: StoreDep) -> RunDetail:
    record = await store.get_run(run_id)
    return RunDetail.from_record(record)


# ---------------------------------------------------------------------------
# GET /runs/{run_id}/stream  — SSE stream
# ---------------------------------------------------------------------------


@router.get(
    "/{run_id}/stream",
    summary="Stream run events via SSE",
    description=(
        "Opens a Server-Sent Events stream for a run. Streams state_update events "
        "for each graph node execution, then an 'interrupt' event when human approval "
        "is needed, or a 'completed' event on successful completion."
    ),
    response_class=StreamingResponse,
)
async def stream_run(run_id: str, store: StoreDep) -> StreamingResponse:
    return StreamingResponse(
        store.get_sse_stream(run_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# ---------------------------------------------------------------------------
# POST /runs/{run_id}/approve
# ---------------------------------------------------------------------------


@router.post(
    "/{run_id}/approve",
    response_model=RunDetail,
    summary="Approve a run and continue to synthesis",
    description=(
        "Resumes a run that is AWAITING_APPROVAL. The graph continues from the "
        "synthesizer node. Connect to /stream again to receive the remaining events."
    ),
)
async def approve_run(run_id: str, body: ApproveRunRequest, store: StoreDep) -> RunDetail:
    record = await store.get_run(run_id)
    if record.status != RunStatus.AWAITING_APPROVAL:
        raise RunStateError(run_id, record.status, RunStatus.AWAITING_APPROVAL)
    await store.resume_run(run_id, comment=body.comment)
    record = await store.get_run(run_id)
    return RunDetail.from_record(record)


# ---------------------------------------------------------------------------
# POST /runs/{run_id}/reject
# ---------------------------------------------------------------------------


@router.post(
    "/{run_id}/reject",
    response_model=RunDetail,
    summary="Reject a run",
    description=(
        "Marks a run as FAILED with the provided feedback. "
        "The run must be in AWAITING_APPROVAL status."
    ),
)
async def reject_run(run_id: str, body: RejectRunRequest, store: StoreDep) -> RunDetail:
    record = await store.reject_run(run_id, feedback=body.feedback)
    return RunDetail.from_record(record)


# ---------------------------------------------------------------------------
# GET /runs/{run_id}/report
# ---------------------------------------------------------------------------


@router.get(
    "/{run_id}/report",
    summary="Get the final research report",
    description="Returns the Markdown report generated by the synthesizer. Only available for COMPLETED runs.",
)
async def get_report(run_id: str, store: StoreDep) -> JSONResponse:
    record = await store.get_run(run_id)
    if record.status != RunStatus.COMPLETED or record.final_report is None:
        return JSONResponse(
            status_code=404,
            content={
                "error": f"No report available for run '{run_id}'. Status: {record.status}",
                "code": "REPORT_NOT_AVAILABLE",
            },
        )
    return JSONResponse(content={"run_id": run_id, "report": record.final_report})
