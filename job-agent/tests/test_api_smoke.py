import importlib
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def api(tmp_path, monkeypatch):
    database_url = f"sqlite:///{(tmp_path / 'agent.sqlite').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.setenv("AGENT_API_KEY", "test-secret")
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("MAX_RETRIES", "1")
    monkeypatch.delenv("N8N_WEBHOOK_URL", raising=False)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    existing_db = sys.modules.get("app.db")
    if existing_db is not None:
        existing_db._engine().dispose()
        existing_db._engine.cache_clear()
    for module_name in [name for name in sys.modules if name == "app" or name.startswith("app.")]:
        del sys.modules[module_name]
    app_module = importlib.import_module("app.main")
    with TestClient(app_module.app) as client:
        yield client
    current_db = importlib.import_module("app.db")
    current_db._engine().dispose()
    current_db._engine.cache_clear()


def _payload() -> dict:
    return {
        "resume_skills": ["Python", "FastAPI"],
        "job_title": "Backend Engineer",
        "company": "Example Co",
        "job_requirements": ["Python", "PostgreSQL"],
    }


def _run(client: TestClient) -> tuple[str, str]:
    response = client.post(
        "/agent/run",
        headers={"X-API-Key": "test-secret"},
        json=_payload(),
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "pending_approval"
    assert data["payload_hash"]
    return data["thread_id"], data["payload_hash"]


def test_health_is_public_and_agent_requires_key(
    api: TestClient,
    monkeypatch,
) -> None:
    assert api.get("/health").status_code == 200
    assert api.get("/agent/state/1").status_code == 401
    assert api.get(
        "/agent/state/1",
        headers={"X-API-Key": "invalid"},
    ).status_code == 401
    monkeypatch.setenv("AGENT_API_KEY", "")
    assert api.get(
        "/agent/state/1",
        headers={"X-API-Key": "test-secret"},
    ).status_code == 401


def test_run_creates_pending_approval_interrupt(api: TestClient) -> None:
    thread_id, p_hash = _run(api)
    response = api.get(
        f"/agent/state/{thread_id}",
        headers={"X-API-Key": "test-secret"},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "pending_approval"
    assert response.json()["payload_hash"] == p_hash


def test_approve_persists_audit_and_is_idempotent(api: TestClient) -> None:
    thread_id, p_hash = _run(api)
    body = {
        "action": "approve",
        "payload_hash": p_hash,
        "reviewer_note": "Reviewed and approved",
    }
    headers = {"X-API-Key": "test-secret"}
    first = api.post(f"/agent/resume/{thread_id}", json=body, headers=headers)
    replay = api.post(f"/agent/resume/{thread_id}", json=body, headers=headers)
    assert first.status_code == replay.status_code == 200
    state = api.get(f"/agent/state/{thread_id}", headers=headers).json()
    assert state["status"] == "approved"
    assert state["approved"] is True
    assert state["reviewer_note"] == "Reviewed and approved"
    assert state["submission_ref"]


def test_reject_persists_audit_fields(api: TestClient) -> None:
    thread_id, p_hash = _run(api)
    response = api.post(
        f"/agent/resume/{thread_id}",
        headers={"X-API-Key": "test-secret"},
        json={
            "action": "reject",
            "payload_hash": p_hash,
            "reviewer_note": "Not a fit",
        },
    )
    replay = api.post(
        f"/agent/resume/{thread_id}",
        headers={"X-API-Key": "test-secret"},
        json={
            "action": "reject",
            "payload_hash": p_hash,
            "reviewer_note": "Not a fit",
        },
    )
    assert response.status_code == replay.status_code == 200
    state = api.get(
        f"/agent/state/{thread_id}",
        headers={"X-API-Key": "test-secret"},
    ).json()
    assert state["status"] == "rejected"
    assert state["approved"] is False
    assert state["reviewer_note"] == "Not a fit"


def test_edit_rehashes_payload_and_replays_idempotently(api: TestClient) -> None:
    thread_id, p_hash = _run(api)
    edited = {
        **_payload(),
        "job_requirements": ["Python", "PostgreSQL", "Docker"],
    }
    body = {
        "action": "edit",
        "payload_hash": p_hash,
        "edited_payload": edited,
    }
    headers = {"X-API-Key": "test-secret"}
    first = api.post(f"/agent/resume/{thread_id}", json=body, headers=headers)
    replay = api.post(f"/agent/resume/{thread_id}", json=body, headers=headers)
    assert first.status_code == replay.status_code == 200
    assert first.json()["payload_hash"] != p_hash
    assert replay.json()["payload_hash"] == first.json()["payload_hash"]
    assert replay.json()["status"] == "pending_approval"


def test_payload_hash_mismatch_returns_conflict(api: TestClient) -> None:
    thread_id, _ = _run(api)
    response = api.post(
        f"/agent/resume/{thread_id}",
        headers={"X-API-Key": "test-secret"},
        json={"action": "approve", "payload_hash": "0" * 64},
    )
    assert response.status_code == 409


def test_edit_payload_hash_mismatch_returns_conflict(api: TestClient) -> None:
    thread_id, _ = _run(api)
    response = api.post(
        f"/agent/resume/{thread_id}",
        headers={"X-API-Key": "test-secret"},
        json={
            "action": "edit",
            "payload_hash": "0" * 64,
            "edited_payload": _payload(),
        },
    )
    assert response.status_code == 409


def test_malformed_llm_output_retries_then_falls_back_to_review(
    api: TestClient,
    monkeypatch,
) -> None:
    import app.graph as graph

    class MalformedLLM:
        calls = 0

        def extract_requirements(self, job_title, company, requirements):
            _ = job_title, company, requirements
            self.calls += 1
            return {"requirements": "not-a-list"}

    fake = MalformedLLM()
    monkeypatch.setattr(graph, "get_llm", lambda: fake)
    response = api.post(
        "/agent/run",
        headers={"X-API-Key": "test-secret"},
        json=_payload(),
    )
    assert response.status_code == 200
    assert response.json()["status"] == "pending_approval"
    assert response.json()["fallback_used"] is True
    assert len(response.json()["interrupts"]) == 1
    assert fake.calls == 2
