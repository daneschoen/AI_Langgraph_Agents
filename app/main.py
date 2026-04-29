from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging, get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan: warm up the graph at startup, clean up on shutdown."""
    settings = get_settings()
    configure_logging(debug=settings.debug)
    logger.info("application_starting", debug=settings.debug, prefix=settings.api_prefix)

    # Warm up: compile the graph so the first request is not slow
    try:
        from app.graph.builder import get_compiled_graph

        get_compiled_graph()
        logger.info("graph_warmed_up")
    except Exception as exc:
        logger.error("graph_warmup_failed", error=str(exc))
        # Do NOT raise — let the app start and return 503 on readiness checks

    yield  # Application is running

    # Shutdown
    from app.services.run_service import get_run_store

    get_run_store().shutdown()
    logger.info("application_shutdown")


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="Agentic AI — LangGraph Research API",
        description=(
            "Production-grade multi-agent research pipeline powered by LangGraph and Claude. "
            "Supports human-in-the-loop approval via Server-Sent Events."
        ),
        version="0.1.0",
        docs_url=f"{settings.api_prefix}/docs",
        redoc_url=f"{settings.api_prefix}/redoc",
        openapi_url=f"{settings.api_prefix}/openapi.json",
        lifespan=lifespan,
        openapi_tags=[
            {"name": "health", "description": "Liveness and readiness probes"},
            {"name": "runs", "description": "Research run lifecycle management"},
            {"name": "threads", "description": "Thread management"},
        ],
    )

    # ------------------------------------------------------------------
    # CORS
    # ------------------------------------------------------------------
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------
    # X-Request-ID middleware
    # ------------------------------------------------------------------
    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        import structlog

        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)

        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    # ------------------------------------------------------------------
    # Exception handlers
    # ------------------------------------------------------------------
    register_exception_handlers(app)

    # ------------------------------------------------------------------
    # Routers
    # ------------------------------------------------------------------
    from app.api.v1 import router as v1_router

    app.include_router(v1_router, prefix=settings.api_prefix)

    return app


app = create_app()
