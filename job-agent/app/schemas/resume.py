from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class LockedResumeFacts(BaseModel):
    model_config = ConfigDict(extra="forbid")

    full_name: str
    email: str | None = None
    phone: str | None = None
    location: str | None = None
    links: list[str] = Field(default_factory=list)
    summary: str | None = None
    skills: list[str] = Field(default_factory=list)
    experience: list[str] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)


class ResumeChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resume_id: UUID
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    embedding: list[float] | None = None
