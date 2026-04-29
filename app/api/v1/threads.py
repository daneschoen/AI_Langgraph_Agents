from __future__ import annotations

from typing import Annotated, List

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from app.dependencies import run_store_dep
from app.models.responses import ThreadRecord
from app.services.run_service import RunStore

router = APIRouter()

StoreDep = Annotated[RunStore, Depends(run_store_dep)]


@router.get(
    "",
    response_model=List[ThreadRecord],
    summary="List all threads",
    description="Returns all known threads with their associated run IDs and statuses.",
)
async def list_threads(store: StoreDep) -> List[ThreadRecord]:
    return await store.list_threads()


@router.delete(
    "/{thread_id}",
    status_code=204,
    summary="Delete a thread and all its runs",
    description=(
        "Removes a thread and all associated run records from the in-memory store. "
        "This does NOT delete the LangGraph checkpoint data."
    ),
)
async def delete_thread(thread_id: str, store: StoreDep) -> JSONResponse:
    await store.delete_thread(thread_id)
    return JSONResponse(status_code=204, content=None)
