import asyncio
import hmac
from uuid import uuid4

from fastapi import APIRouter, Depends, Header, HTTPException, status

from app.config import get_settings
from app.db import get_audit
from app.graph import process_resume_action, run_agent
from app.integrations.n8n import notify_n8n
from app.schemas import ApplicationPayload, ResumeAction, RunResponse

router = APIRouter(prefix="/agent", tags=["agent"])


def require_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    expected = get_settings().agent_api_key
    if not expected or not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key.",
        )


@router.post("/run", response_model=RunResponse)
async def agent_run(
    payload: ApplicationPayload,
    _: None = Depends(require_api_key),
) -> dict:
    result = await asyncio.to_thread(run_agent, str(uuid4()), payload)
    await notify_n8n({"event": "agent_run", "thread_id": result["thread_id"], "status": result["status"]})
    return result


@router.post("/resume/{thread_id}")
async def agent_resume(
    thread_id: str,
    action: ResumeAction,
    _: None = Depends(require_api_key),
) -> dict:
    try:
        result = await asyncio.to_thread(
            process_resume_action,
            thread_id,
            action.action,
            action.payload_hash,
            action.reviewer_note,
            action.edited_payload,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Thread not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    await notify_n8n({
        "event": action.action,
        "thread_id": thread_id,
        "status": result.get("status"),
    })
    return result


@router.get("/state/{thread_id}")
def agent_state(
    thread_id: str,
    _: None = Depends(require_api_key),
) -> dict:
    row = get_audit(thread_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Thread not found")
    return row
