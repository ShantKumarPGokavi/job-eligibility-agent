import os
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


@dataclass(frozen=True)
class Settings:
    database_url: str
    groq_api_key: str
    groq_model: str
    api_key: str
    min_score: float
    submit_webhook_url: str | None


def normalize_db_uri(raw: str) -> str:
    uri = (raw or "").strip()
    if not uri:
        raise RuntimeError("DATABASE_URL is required.")

    for prefix in ("postgresql+asyncpg://", "postgresql+psycopg://", "postgres://"):
        if uri.startswith(prefix):
            uri = "postgresql://" + uri[len(prefix) :]
            break

    parts = urlsplit(uri)
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    if "ssl" in query and "sslmode" not in query:
        query.pop("ssl")
        query["sslmode"] = "require"
    query.setdefault("sslmode", "require")

    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))


def get_settings() -> Settings:
    return Settings(
        database_url=normalize_db_uri(os.getenv("DATABASE_URL", "")),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip(),
        api_key=os.getenv("AGENT_API_KEY", "").strip(),
        min_score=float(os.getenv("MIN_ELIGIBILITY_SCORE", "0.5")),
        submit_webhook_url=(os.getenv("N8N_SUBMIT_WEBHOOK_URL") or "").strip() or None,
    )