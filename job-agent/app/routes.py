from uuid import uuid4
from fastapi import APIRouter, Header, HTTPException, status
from pydantic import BaseModel, Field

from app.config import get_settings
from app.db import get_audit
from app.graph import approve_agent, run_agent

router = APIRouter(prefix="/agent", tags=["agent"])


class RunRequest(BaseModel):
    resume_skills: list[str] = Field(min_length=1)
    job_title: str = Field(min_length=1)
    company: str = Field(min_length=1)
    job_requirements: list[str] = Field(min_length=1)


class ApproveRequest(BaseModel):
    approved: bool
    reviewer_note: str | None = None


def _require_api_key(x_api_key: str | None) -> None:
    expected = get_settings().api_key
    if expected and x_api_key != expected:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")


@router.post("/run")
def agent_run(req: RunRequest, x_api_key: str | None = Header(default=None)):
    _require_api_key(x_api_key)
    thread_id = str(uuid4())
    return run_agent(thread_id, req.model_dump())


@router.post("/approve/{thread_id}")
def agent_approve(thread_id: str, req: ApproveRequest, x_api_key: str | None = Header(default=None)):
    _require_api_key(x_api_key)
    out = approve_agent(thread_id, req.approved, req.reviewer_note)
    if out.get("error") == "not_found":
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Thread not found")
    if out.get("error") == "conflict":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Thread already finalized as '{out['current_status']}'",
        )
    return out


@router.get("/state/{thread_id}")
def agent_state(thread_id: str, x_api_key: str | None = Header(default=None)):
    _require_api_key(x_api_key)
    row = get_audit(thread_id)
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Thread not found")
    return row