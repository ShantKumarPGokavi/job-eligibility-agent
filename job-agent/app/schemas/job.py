from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.resume import LockedResumeFacts


class JobInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=1, max_length=2048)
    title: str = Field(min_length=1, max_length=255)
    company: str | None = Field(default=None, max_length=255)
    description: str = Field(min_length=1)
    location: str | None = Field(default=None, max_length=255)


class EligibilityScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    score: float = Field(ge=0.0, le=100.0)
    summary: str = Field(min_length=1)
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    experience_gaps: list[str] = Field(default_factory=list)


class TailoredBullet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bullet: str = Field(min_length=1)
    grounded_in: list[str] = Field(default_factory=list)


class JobMatchResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    eligibility: EligibilityScore
    tailored_bullets: list[TailoredBullet] = Field(default_factory=list)


class MatchJobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resume_id: UUID
    job: JobInput
    locked_facts: LockedResumeFacts
