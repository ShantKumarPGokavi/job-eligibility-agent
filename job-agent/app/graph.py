from typing import Any, Literal, TypedDict
from urllib import request as urlrequest
import json

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from app.config import get_settings
from app.db import finalize_audit, get_audit, payload_hash, upsert_audit


class CoverNotePacket(BaseModel):
    cover_note: str = Field(description="Concise 3-5 sentence note citing ONLY matched_skills.")
    risk_flags: list[str] = Field(default_factory=list)


class AgentState(TypedDict, total=False):
    thread_id: str
    payload_hash: str
    resume_skills: list[str]
    job_title: str
    company: str
    job_requirements: list[str]
    matched_skills: list[str]
    missing_skills: list[str]
    score: float
    packet: dict[str, Any]
    decision: dict[str, Any]
    status: str
    submission_ref: str | None


def _score_node(state: AgentState) -> AgentState:
    resume = {s.strip().lower(): s.strip() for s in state["resume_skills"] if s.strip()}
    reqs = [r.strip() for r in state["job_requirements"] if r.strip()]

    matched = [r for r in reqs if r.lower() in resume]
    missing = [r for r in reqs if r.lower() not in resume]
    score = round(len(matched) / len(reqs), 2) if reqs else 0.0

    upsert_audit(
        thread_id=state["thread_id"],
        company=state["company"],
        job_title=state["job_title"],
        score=score,
        status="scored",
        p_hash=state["payload_hash"],
    )
    return {"matched_skills": matched, "missing_skills": missing, "score": score}


def _route_after_score(state: AgentState) -> Literal["auto_reject", "draft_packet"]:
    min_score = get_settings().min_score
    return "draft_packet" if state["score"] >= min_score else "auto_reject"


def _auto_reject_node(state: AgentState) -> AgentState:
    finalize_audit(
        thread_id=state["thread_id"],
        status="auto_rejected",
        approved=False,
        reviewer_note=f"Score {state['score']} below threshold {get_settings().min_score}.",
    )
    return {"status": "auto_rejected"}


def _draft_packet_node(state: AgentState) -> AgentState:
    settings = get_settings()
    packet: dict[str, Any] = {
        "company": state["company"],
        "job_title": state["job_title"],
        "score": state["score"],
        "matched_skills": state["matched_skills"],
        "missing_skills": state["missing_skills"],
        "cover_note": "",
        "risk_flags": [],
    }

    if settings.groq_api_key:
        llm = ChatGroq(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            temperature=0.2,
        ).with_structured_output(CoverNotePacket)
        result = llm.invoke(
            [
                SystemMessage(
                    content=(
                        "Draft a factual cover note citing ONLY matched_skills. "
                        "Never claim missing_skills as experience. List missing_skills in risk_flags."
                    )
                ),
                HumanMessage(
                    content=json.dumps(
                        {
                            "company": state["company"],
                            "job_title": state["job_title"],
                            "matched_skills": state["matched_skills"],
                            "missing_skills": state["missing_skills"],
                        }
                    )
                ),
            ]
        )
        packet["cover_note"] = result.cover_note
        packet["risk_flags"] = result.risk_flags or state["missing_skills"]
    else:
        packet["cover_note"] = (
            f"Matched {', '.join(state['matched_skills']) or 'none'} for {state['job_title']} at {state['company']}."
        )
        packet["risk_flags"] = state["missing_skills"]

    upsert_audit(
        thread_id=state["thread_id"],
        company=state["company"],
        job_title=state["job_title"],
        score=state["score"],
        status="pending_approval",
        p_hash=state["payload_hash"],
        packet=packet,
    )
    return {"packet": packet, "status": "pending_approval"}


def _human_review_node(state: AgentState) -> AgentState:
    decision = interrupt(
        {
            "action": "submit_job_application",
            "thread_id": state["thread_id"],
            "packet": state["packet"],
        }
    )
    approved = bool(decision.get("approved", False))
    note = decision.get("reviewer_note")
    return {
        "decision": {"approved": approved, "note": note},
        "status": "approved" if approved else "rejected",
    }


def _route_after_review(state: AgentState) -> Literal["execute_submission", "reject_end"]:
    return "execute_submission" if state.get("decision", {}).get("approved") else "reject_end"


def _execute_submission_node(state: AgentState) -> AgentState:
    settings = get_settings()
    ref = f"sub_{state['thread_id'][:12]}"

    if settings.submit_webhook_url:
        body = json.dumps(
            {
                "thread_id": state["thread_id"],
                "submission_ref": ref,
                "packet": state["packet"],
                "decision": state["decision"],
            }
        ).encode("utf-8")
        req = urlrequest.Request(
            settings.submit_webhook_url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Idempotency-Key": state["thread_id"],
            },
            method="POST",
        )
        with urlrequest.urlopen(req, timeout=15) as resp:
            if resp.status >= 400:
                raise RuntimeError(f"Webhook failed with HTTP {resp.status}")

    finalize_audit(
        thread_id=state["thread_id"],
        status="submitted",
        approved=True,
        reviewer_note=state.get("decision", {}).get("note"),
        submission_ref=ref,
    )
    return {"status": "submitted", "submission_ref": ref}


def _reject_end_node(state: AgentState) -> AgentState:
    finalize_audit(
        thread_id=state["thread_id"],
        status="rejected",
        approved=False,
        reviewer_note=state.get("decision", {}).get("note"),
    )
    return {"status": "rejected"}


def _build_graph(checkpointer: PostgresSaver):
    builder = StateGraph(AgentState)
    builder.add_node("score", _score_node)
    builder.add_node("auto_reject", _auto_reject_node)
    builder.add_node("draft_packet", _draft_packet_node)
    builder.add_node("human_review", _human_review_node)
    builder.add_node("execute_submission", _execute_submission_node)
    builder.add_node("reject_end", _reject_end_node)

    builder.add_edge(START, "score")
    builder.add_conditional_edges("score", _route_after_score)
    builder.add_edge("auto_reject", END)
    builder.add_edge("draft_packet", "human_review")
    builder.add_conditional_edges("human_review", _route_after_review)
    builder.add_edge("execute_submission", END)
    builder.add_edge("reject_end", END)

    return builder.compile(checkpointer=checkpointer)


def run_agent(thread_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    uri = get_settings().database_url
    p_hash = payload_hash(payload)
    config = {"configurable": {"thread_id": thread_id}}

    with PostgresSaver.from_conn_string(uri) as checkpointer:
        checkpointer.setup()
        graph = _build_graph(checkpointer)
        state_in: AgentState = {
            "thread_id": thread_id,
            "payload_hash": p_hash,
            **payload,
        }
        result = graph.invoke(state_in, config=config)
        snapshot = graph.get_state(config)

    interrupts = [item.value for task in snapshot.tasks for item in task.interrupts]
    status = "pending_approval" if interrupts else result.get("status", "completed")
    return {
        "thread_id": thread_id,
        "status": status,
        "score": result.get("score"),
        "packet": result.get("packet"),
        "interrupts": interrupts,
    }


def approve_agent(thread_id: str, approved: bool, reviewer_note: str | None) -> dict[str, Any]:
    audit = get_audit(thread_id)
    if not audit:
        return {"error": "not_found", "thread_id": thread_id}
    if audit["status"] in ("submitted", "rejected", "auto_rejected"):
        return {
            "error": "conflict",
            "thread_id": thread_id,
            "current_status": audit["status"],
        }

    uri = get_settings().database_url
    config = {"configurable": {"thread_id": thread_id}}

    with PostgresSaver.from_conn_string(uri) as checkpointer:
        graph = _build_graph(checkpointer)
        result = graph.invoke(
            Command(resume={"approved": approved, "reviewer_note": reviewer_note}),
            config=config,
        )

    return {
        "thread_id": thread_id,
        "status": result.get("status"),
        "submission_ref": result.get("submission_ref"),
        "decision": result.get("decision"),
    }
