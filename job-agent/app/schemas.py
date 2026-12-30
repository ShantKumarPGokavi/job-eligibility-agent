import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


def canonical_payload_hash(payload: dict[str, object]) -> str:
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ApplicationPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resume_skills: list[str] = Field(min_length=1)
    job_title: str = Field(min_length=1)
    company: str = Field(min_length=1)
    job_requirements: list[str] = Field(min_length=1)


class RequirementExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requirements: list[str] = Field(min_length=1)


class FitAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    score: float = Field(ge=0, le=1)
    matched_skills: list[str]
    missing_skills: list[str]
    rationale: str = Field(min_length=1)


class ApplicationPacket(BaseModel):
    model_config = ConfigDict(extra="forbid")

    company: str = Field(min_length=1)
    job_title: str = Field(min_length=1)
    score: float = Field(ge=0, le=1)
    matched_skills: list[str]
    missing_skills: list[str]
    cover_note: str = Field(min_length=1)
    risk_flags: list[str] = Field(default_factory=list)


class RunResponse(BaseModel):
    thread_id: str
    status: str
    payload_hash: str
    score: float | None = None
    packet: ApplicationPacket | None = None
    interrupts: list[dict[str, object]] = Field(default_factory=list)
    fallback_used: bool = False


class ResumeAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["approve", "reject", "edit"]
    payload_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    reviewer_note: str | None = None
    edited_payload: ApplicationPayload | None = None

    @model_validator(mode="after")
    def require_edit_payload(self) -> "ResumeAction":
        if self.action == "edit" and self.edited_payload is None:
            raise ValueError("edited_payload is required for edit")
        if self.action != "edit" and self.edited_payload is not None:
            raise ValueError("edited_payload is only valid for edit")
        return self
