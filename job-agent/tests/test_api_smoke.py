import importlib
import sys
from pathlib import Path
from fastapi.testclient import TestClient


def _load_app(monkeypatch, api_key: str | None = "test-key"):
    job_agent_dir = str(Path(__file__).resolve().parents[1])
    if job_agent_dir not in sys.path:
        sys.path.insert(0, job_agent_dir)
    if api_key is None:
        monkeypatch.delenv("AGENT_API_KEY", raising=False)
    else:
        monkeypatch.setenv("AGENT_API_KEY", api_key)
    for mod in [k for k in sys.modules if k == "app" or k.startswith("app.")]:
        del sys.modules[mod]
    module = importlib.import_module("app.main")
    return module.app


def test_health_is_public(monkeypatch):
    client = TestClient(_load_app(monkeypatch))
    res = client.get("/health")
    assert res.status_code == 200


def test_agent_requires_api_key(monkeypatch):
    client = TestClient(_load_app(monkeypatch, api_key="secret-key"))
    assert client.get("/agent/state/1").status_code == 401
    assert client.get("/agent/state/1", headers={"X-API-Key": "wrong"}).status_code == 401