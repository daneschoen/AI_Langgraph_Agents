# api/v1 package
from fastapi import APIRouter

from app.api.v1 import health, runs, threads

router = APIRouter()
router.include_router(health.router, prefix="/health", tags=["health"])
router.include_router(runs.router, prefix="/runs", tags=["runs"])
router.include_router(threads.router, prefix="/threads", tags=["threads"])

__all__ = ["router"]
