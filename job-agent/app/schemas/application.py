from datetime import datetime
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ApplicationStatus(StrEnum):
    DRAFT = "draft"
    FILLING = "filling"
    READY_FOR_REVIEW = "ready_for_review"
    MANUAL_CONFIRMATION_REQUIRED = "manual_confirmation_required"
    COMPLETED = "completed"
    FAILED = "failed"


class ApplicationState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: ApplicationStatus = ApplicationStatus.DRAFT
    job_url_hash: str = Field(min_length=64, max_length=64)
    filled_fields: list[str] = Field(default_factory=list)
    missing_selectors: list[str] = Field(default_factory=list)
    screenshot_path: str | None = None
    video_path: str | None = None
    error: str | None = None
    updated_at: datetime | None = None


class ApplicationStateRecord(ApplicationState):
    id: UUID
