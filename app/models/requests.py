from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class CreateRunRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="The research question / topic to investigate.",
    )
    thread_id: Optional[str] = Field(
        default=None,
        description=(
            "Optional thread identifier. If omitted a new UUID is generated. "
            "Supplying an existing thread_id resumes that conversation context."
        ),
    )


class ApproveRunRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    comment: Optional[str] = Field(
        default=None,
        max_length=2000,
        description="Optional human reviewer comment that will be appended to the state.",
    )


class RejectRunRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    feedback: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Reason for rejection. Stored in the run record.",
    )
