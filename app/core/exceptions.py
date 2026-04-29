from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


# ---------------------------------------------------------------------------
# Domain exceptions
# ---------------------------------------------------------------------------


class AgenticAIError(Exception):
    """Base error for all application exceptions."""


class RunNotFoundError(AgenticAIError):
    """Raised when a requested run_id does not exist in the store."""

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        super().__init__(f"Run '{run_id}' not found")


class ThreadNotFoundError(AgenticAIError):
    """Raised when a requested thread_id does not exist."""

    def __init__(self, thread_id: str) -> None:
        self.thread_id = thread_id
        super().__init__(f"Thread '{thread_id}' not found")


class RunStateError(AgenticAIError):
    """Raised when an operation is invalid for the current run state."""

    def __init__(self, run_id: str, current_status: str, expected_status: str) -> None:
        self.run_id = run_id
        self.current_status = current_status
        self.expected_status = expected_status
        super().__init__(
            f"Run '{run_id}' is in status '{current_status}' but must be '{expected_status}'"
        )


class GraphError(AgenticAIError):
    """Raised when the LangGraph compilation or execution fails."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(f"Graph error: {detail}")


# ---------------------------------------------------------------------------
# FastAPI exception handlers
# ---------------------------------------------------------------------------


def _request_id(request: Request) -> str:
    return request.headers.get("X-Request-ID", "unknown")


async def run_not_found_handler(request: Request, exc: RunNotFoundError) -> JSONResponse:
    return JSONResponse(
        status_code=404,
        content={
            "error": str(exc),
            "code": "RUN_NOT_FOUND",
            "request_id": _request_id(request),
        },
    )


async def thread_not_found_handler(request: Request, exc: ThreadNotFoundError) -> JSONResponse:
    return JSONResponse(
        status_code=404,
        content={
            "error": str(exc),
            "code": "THREAD_NOT_FOUND",
            "request_id": _request_id(request),
        },
    )


async def run_state_handler(request: Request, exc: RunStateError) -> JSONResponse:
    return JSONResponse(
        status_code=409,
        content={
            "error": str(exc),
            "code": "INVALID_RUN_STATE",
            "request_id": _request_id(request),
        },
    )


async def graph_error_handler(request: Request, exc: GraphError) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content={
            "error": str(exc),
            "code": "GRAPH_ERROR",
            "request_id": _request_id(request),
        },
    )


async def generic_error_handler(request: Request, _: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content={
            "error": "An unexpected error occurred",
            "code": "INTERNAL_ERROR",
            "request_id": _request_id(request),
        },
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Attach all domain exception handlers to the FastAPI app."""
    app.add_exception_handler(RunNotFoundError, run_not_found_handler)  # type: ignore[arg-type]
    app.add_exception_handler(ThreadNotFoundError, thread_not_found_handler)  # type: ignore[arg-type]
    app.add_exception_handler(RunStateError, run_state_handler)  # type: ignore[arg-type]
    app.add_exception_handler(GraphError, graph_error_handler)  # type: ignore[arg-type]
    app.add_exception_handler(Exception, generic_error_handler)  # type: ignore[arg-type]
