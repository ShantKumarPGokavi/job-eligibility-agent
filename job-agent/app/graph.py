from typing import Any, Literal, TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.config import get_settings
from app.db import (
    checkpointer,
    edit_audit,
    finalize_audit,
    get_audit,
    payload_hash,
    upsert_audit,
)
from app.llm import get_llm
from app.schemas import (
    ApplicationPacket,
    ApplicationPayload,
    FitAssessment,
    RequirementExtraction,
)


class AgentState(TypedDict, total=False):
    thread_id: str
    checkpoint_thread: str
    payload_hash: str
    payload: dict[str, Any]
    resume_skills: list[str]
    job_title: str
    company: str
    job_requirements: list[str]
    requirements: list[str]
    matched_skills: list[str]
    missing_skills: list[str]
    score: float
    rationale: str
    packet: dict[str, Any]
    decision: dict[str, Any]
    status: str
    submission_ref: str | None
    retry_count: int
    retry_stage: str
    last_error: str
    fallback_used: bool


def _gate_node(state: AgentState) -> AgentState:
    payload = ApplicationPayload.model_validate(state["payload"])
    return {
        "payload": payload.model_dump(mode="json"),
        "resume_skills": payload.resume_skills,
        "job_title": payload.job_title,
        "company": payload.company,
        "job_requirements": payload.job_requirements,
        "status": "processing",
        "retry_count": 0,
    }


def _hash_node(state: AgentState) -> AgentState:
    p_hash = payload_hash(state["payload"])
    checkpoint_id = state.get("checkpoint_thread") or f"{state['thread_id']}:{p_hash[:12]}"
    upsert_audit(
        thread_id=state["thread_id"],
        checkpoint_id=checkpoint_id,
        company=state["company"],
        job_title=state["job_title"],
        score=0,
        status="processing",
        p_hash=p_hash,
        payload=state["payload"],
    )
    return {"payload_hash": p_hash, "checkpoint_thread": checkpoint_id}


def _extract_requirements_node(state: AgentState) -> AgentState:
    try:
        extracted = get_llm().extract_requirements(
            state["job_title"],
            state["company"],
            state["job_requirements"],
        )
        if not isinstance(extracted, RequirementExtraction):
            raise TypeError("LLM returned an invalid requirement extraction")
        allowed = {item.casefold() for item in state["job_requirements"]}
        if any(item.casefold() not in allowed for item in extracted.requirements):
            raise ValueError("LLM added a requirement not present in the input")
        return {
            "requirements": extracted.requirements,
            "retry_count": 0,
            "last_error": "",
        }
    except Exception as exc:
        return {
            "retry_count": state.get("retry_count", 0) + 1,
            "retry_stage": "extract_requirements",
            "last_error": str(exc),
        }


def _score_fit_node(state: AgentState) -> AgentState:
    try:
        assessment = get_llm().score_fit(
            state["resume_skills"],
            state["requirements"],
        )
        if not isinstance(assessment, FitAssessment):
            raise TypeError("LLM returned an invalid fit assessment")
        resume = {item.casefold() for item in state["resume_skills"]}
        required = {item.casefold() for item in state["requirements"]}
        matched = {item.casefold() for item in assessment.matched_skills}
        missing = {item.casefold() for item in assessment.missing_skills}
        if matched & missing or matched | missing != required:
            raise ValueError("LLM matched/missing skills are not a complete partition")
        if not matched.issubset(resume):
            raise ValueError("LLM claimed skills absent from locked resume facts")
        score = round(len(matched) / len(required), 4) if required else 0
        return {
            "matched_skills": assessment.matched_skills,
            "missing_skills": assessment.missing_skills,
            "score": score,
            "rationale": assessment.rationale,
            "retry_count": 0,
            "last_error": "",
        }
    except Exception as exc:
        return {
            "retry_count": state.get("retry_count", 0) + 1,
            "retry_stage": "score_fit",
            "last_error": str(exc),
        }


def _validate_packet_node(state: AgentState) -> AgentState:
    try:
        draft = ApplicationPacket(
            company=state["company"],
            job_title=state["job_title"],
            score=state["score"],
            matched_skills=state["matched_skills"],
            missing_skills=state["missing_skills"],
            cover_note=(
                f"Your requirements align with my documented skills in "
                f"{', '.join(state['matched_skills']) or 'none of the listed areas'}."
            ),
            risk_flags=state["missing_skills"],
        )
        packet = get_llm().validate_packet(draft)
        if not isinstance(packet, ApplicationPacket):
            raise TypeError("LLM returned an invalid application packet")
        if (
            packet.company != draft.company
            or packet.job_title != draft.job_title
            or packet.score != draft.score
            or packet.matched_skills != draft.matched_skills
            or packet.missing_skills != draft.missing_skills
        ):
            raise ValueError("LLM changed deterministic packet facts")
        return {
            "packet": packet.model_dump(mode="json"),
            "retry_count": 0,
            "last_error": "",
            "status": "pending_approval",
            "fallback_used": False,
        }
    except Exception as exc:
        return {
            "retry_count": state.get("retry_count", 0) + 1,
            "retry_stage": "validate_packet",
            "last_error": str(exc),
        }


def _route_after_llm(state: AgentState) -> str:
    if not state.get("last_error"):
        return "continue"
    if state["retry_count"] <= get_settings().max_retries:
        return state["retry_stage"]
    return "fallback"


def _deterministic_fallback_node(state: AgentState) -> AgentState:
    requirements = state.get("requirements") or state["job_requirements"]
    resume = {item.casefold(): item for item in state["resume_skills"]}
    matched = [item for item in requirements if item.casefold() in resume]
    missing = [item for item in requirements if item.casefold() not in resume]
    score = round(len(matched) / len(requirements), 4) if requirements else 0
    packet = ApplicationPacket(
        company=state["company"],
        job_title=state["job_title"],
        score=score,
        matched_skills=matched,
        missing_skills=missing,
        cover_note=(
            f"Documented skills matching this role: {', '.join(matched) or 'none'}."
        ),
        risk_flags=missing + ["LLM validation unavailable; human review required."],
    )
    return {
        "requirements": requirements,
        "matched_skills": matched,
        "missing_skills": missing,
        "score": score,
        "packet": packet.model_dump(mode="json"),
        "status": "pending_approval",
        "fallback_used": True,
    }


def _pending_review_node(state: AgentState) -> AgentState:
    upsert_audit(
        thread_id=state["thread_id"],
        checkpoint_id=state["checkpoint_thread"],
        company=state["company"],
        job_title=state["job_title"],
        score=state["score"],
        status="pending_approval",
        p_hash=state["payload_hash"],
        payload=state["payload"],
        packet=state["packet"],
    )
    return {"status": "pending_approval"}


def _review_node(state: AgentState) -> AgentState:
    decision = interrupt({
        "action": "approve_or_reject",
        "thread_id": state["thread_id"],
        "payload_hash": state["payload_hash"],
        "packet": state["packet"],
    })
    return {
        "decision": decision,
        "status": "approved" if decision.get("approved") else "rejected",
    }


def _route_after_review(state: AgentState) -> Literal["approved", "rejected"]:
    return "approved" if state.get("decision", {}).get("approved") else "rejected"


def _build_graph(saver: Any):
    builder = StateGraph(AgentState)
    builder.add_node("gate", _gate_node)
    builder.add_node("hash_payload", _hash_node)
    builder.add_node("extract_requirements", _extract_requirements_node)
    builder.add_node("score_fit", _score_fit_node)
    builder.add_node("validate_packet", _validate_packet_node)
    builder.add_node("fallback", _deterministic_fallback_node)
    builder.add_node("pending_review", _pending_review_node)
    builder.add_node("review", _review_node)
    builder.add_edge(START, "gate")
    builder.add_edge("gate", "hash_payload")
    builder.add_edge("hash_payload", "extract_requirements")
    builder.add_conditional_edges(
        "extract_requirements",
        _route_after_llm,
        {
            "continue": "score_fit",
            "extract_requirements": "extract_requirements",
            "fallback": "fallback",
        },
    )
    builder.add_conditional_edges(
        "score_fit",
        _route_after_llm,
        {
            "continue": "validate_packet",
            "score_fit": "score_fit",
            "fallback": "fallback",
        },
    )
    builder.add_conditional_edges(
        "validate_packet",
        _route_after_llm,
        {
            "continue": "pending_review",
            "validate_packet": "validate_packet",
            "fallback": "fallback",
        },
    )
    builder.add_edge("fallback", "pending_review")
    builder.add_edge("pending_review", "review")
    builder.add_conditional_edges(
        "review",
        _route_after_review,
        {"approved": END, "rejected": END},
    )
    return builder.compile(checkpointer=saver)


def run_agent(thread_id: str, payload: ApplicationPayload) -> dict[str, Any]:
    validated = ApplicationPayload.model_validate(payload)
    p_hash = payload_hash(validated.model_dump(mode="json"))
    checkpoint_id = f"{thread_id}:{p_hash[:12]}"
    config = {"configurable": {"thread_id": checkpoint_id}}
    with checkpointer() as saver:
        graph = _build_graph(saver)
        result = graph.invoke(
            {
                "thread_id": thread_id,
                "checkpoint_thread": checkpoint_id,
                "payload": validated.model_dump(mode="json"),
            },
            config=config,
        )
        snapshot = graph.get_state(config)
    interrupts = [
        item.value
        for task in snapshot.tasks
        for item in task.interrupts
    ]
    return {
        "thread_id": thread_id,
        "status": result.get("status", "pending_approval"),
        "payload_hash": p_hash,
        "score": result.get("score"),
        "packet": result.get("packet"),
        "interrupts": interrupts,
        "fallback_used": result.get("fallback_used", False),
    }


def resume_agent(
    thread_id: str,
    expected_hash: str,
    approved: bool,
    reviewer_note: str | None,
) -> dict[str, Any]:
    audit = get_audit(thread_id)
    if audit is None:
        raise KeyError(thread_id)
    if audit["payload_hash"] != expected_hash:
        raise ValueError("payload_hash mismatch")
    desired_status = "approved" if approved else "rejected"
    if audit["status"] == desired_status and bool(audit["approved"]) is approved:
        return audit
    if audit["status"] != "pending_approval":
        raise RuntimeError(f"Application already finalized as {audit['status']}")

    config = {"configurable": {"thread_id": audit["checkpoint_id"]}}
    with checkpointer() as saver:
        graph = _build_graph(saver)
        result = graph.invoke(
            Command(resume={
                "approved": approved,
                "reviewer_note": reviewer_note,
            }),
            config=config,
        )
    final = finalize_audit(
        thread_id=thread_id,
        expected_hash=expected_hash,
        status=desired_status,
        approved=approved,
        reviewer_note=reviewer_note,
        submission_ref=(
            result.get("submission_ref") or f"sub_{thread_id[:12]}"
            if approved
            else None
        ),
    )
    return final or {"thread_id": thread_id, "status": desired_status}


def edit_agent(
    thread_id: str,
    expected_hash: str,
    payload: ApplicationPayload,
) -> dict[str, Any]:
    validated = ApplicationPayload.model_validate(payload)
    data = validated.model_dump(mode="json")
    new_hash = payload_hash(data)
    checkpoint_id = f"{thread_id}:{new_hash[:12]}:{uuid4().hex[:6]}"
    current = get_audit(thread_id)
    if current is None:
        raise KeyError(thread_id)
    if (
        current["payload_hash"] == new_hash
        and current["payload"] == data
        and expected_hash
        in {current["payload_hash"], current.get("previous_payload_hash")}
    ):
        return current
    if current["payload_hash"] != expected_hash:
        raise ValueError("payload_hash mismatch")
    if current["status"] != "pending_approval":
        raise RuntimeError(f"Application cannot be edited in status {current['status']}")
    edited = edit_audit(thread_id, expected_hash, data, new_hash, checkpoint_id)
    if edited is None:
        raise KeyError(thread_id)
    if edited["payload_hash"] != new_hash:
        raise ValueError("payload_hash mismatch")
    if edited["status"] != "editing":
        if edited["payload_hash"] == new_hash and edited["payload"] == data:
            return edited
        raise RuntimeError(f"Application cannot be edited in status {edited['status']}")
    return run_agent(thread_id, validated)


def process_resume_action(
    thread_id: str,
    action: str,
    expected_hash: str,
    reviewer_note: str | None = None,
    edited_payload: ApplicationPayload | None = None,
) -> dict[str, Any]:
    if action == "edit":
        if edited_payload is None:
            raise ValueError("edited_payload is required for edit")
        return edit_agent(thread_id, expected_hash, edited_payload)
    if action not in {"approve", "reject"}:
        raise ValueError(f"Unsupported action: {action}")
    return resume_agent(
        thread_id,
        expected_hash,
        approved=action == "approve",
        reviewer_note=reviewer_note,
    )
