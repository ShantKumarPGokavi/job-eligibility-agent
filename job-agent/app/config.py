import os
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


@dataclass(frozen=True)
class Settings:
    agent_api_key: str
    database_url: str
    llm_provider: str
    google_api_key: str
    groq_api_key: str
    llm_model: str
    n8n_webhook_url: str | None
    max_retries: int


def get_settings() -> Settings:
    return Settings(
        agent_api_key=os.getenv("AGENT_API_KEY", "").strip(),
        database_url=os.getenv("DATABASE_URL", "sqlite:///./job-agent.db").strip(),
        llm_provider=os.getenv("LLM_PROVIDER", "").strip().lower(),
        google_api_key=os.getenv("GOOGLE_API_KEY", "").strip(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        llm_model=os.getenv("LLM_MODEL", "").strip(),
        n8n_webhook_url=os.getenv("N8N_WEBHOOK_URL", "").strip() or None,
        max_retries=max(0, int(os.getenv("MAX_RETRIES", "2"))),
    )


def checkpoint_database_url(database_url: str) -> str:
    parts = urlsplit(database_url)
    if parts.scheme.startswith("postgres"):
        scheme = "postgresql"
        host = parts.hostname or ""
        query = dict(parse_qsl(parts.query, keep_blank_values=True))
        if host not in {"localhost", "127.0.0.1", "::1"}:
            query.setdefault("sslmode", "require")
        return urlunsplit((
            scheme,
            parts.netloc,
            parts.path,
            urlencode(query),
            parts.fragment,
        ))
    return database_url
