from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class RunStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    RESUMING = "RESUMING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class RunRecord(BaseModel):
    """Internal representation of a research run (also used as API response)."""

    model_config = ConfigDict(use_enum_values=True)

    run_id: str
    thread_id: str
    query: str
    status: RunStatus = RunStatus.PENDING
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    iteration: int = 0
    quality_score: float = 0.0
    error: Optional[str] = None
    rejection_feedback: Optional[str] = None
    approval_comment: Optional[str] = None
    final_report: Optional[str] = None
    # Latest snapshot of the graph state (partial — safe keys only)
    last_state_snapshot: Optional[Dict[str, Any]] = None


class RunDetail(BaseModel):
    """Full run detail returned by POST /runs and GET /runs/{run_id}."""

    model_config = ConfigDict(use_enum_values=True)

    run_id: str
    thread_id: str
    query: str
    status: RunStatus
    created_at: datetime
    updated_at: datetime
    iteration: int
    quality_score: float
    error: Optional[str] = None
    rejection_feedback: Optional[str] = None
    approval_comment: Optional[str] = None
    has_report: bool = False

    @classmethod
    def from_record(cls, record: RunRecord) -> "RunDetail":
        return cls(
            run_id=record.run_id,
            thread_id=record.thread_id,
            query=record.query,
            status=record.status,
            created_at=record.created_at,
            updated_at=record.updated_at,
            iteration=record.iteration,
            quality_score=record.quality_score,
            error=record.error,
            rejection_feedback=record.rejection_feedback,
            approval_comment=record.approval_comment,
            has_report=record.final_report is not None,
        )


class RunListResponse(BaseModel):
    """Paginated list of runs."""

    model_config = ConfigDict(use_enum_values=True)

    items: List[RunDetail]
    total: int
    skip: int
    limit: int


class ThreadRecord(BaseModel):
    """Summary of a thread and its runs."""

    model_config = ConfigDict(use_enum_values=True)

    thread_id: str
    run_count: int
    run_ids: List[str]
    latest_status: Optional[RunStatus] = None
    created_at: Optional[datetime] = None
