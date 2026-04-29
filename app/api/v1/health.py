from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse

router = APIRouter()


@router.get(
    "",
    summary="Liveness probe",
    description="Returns 200 OK if the service is running.",
    response_description="Service is alive",
)
async def health_liveness() -> JSONResponse:
    return JSONResponse(content={"status": "ok"})


@router.get(
    "/ready",
    summary="Readiness probe",
    description="Returns 200 OK if the LangGraph is compiled and ready to handle requests.",
    response_description="Service is ready",
)
async def health_readiness() -> JSONResponse:
    try:
        from app.graph.builder import get_compiled_graph

        graph = get_compiled_graph()
        ready = graph is not None
    except Exception as exc:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "reason": str(exc)},
        )
    if ready:
        return JSONResponse(content={"status": "ready"})
    return JSONResponse(status_code=503, content={"status": "not_ready"})
