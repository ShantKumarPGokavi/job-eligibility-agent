import json
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from functools import lru_cache
from typing import Any

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine

from app.config import checkpoint_database_url, get_settings


@lru_cache(maxsize=1)
def _engine() -> Engine:
    url = checkpoint_database_url(get_settings().database_url)
    if url.startswith("postgresql+asyncpg://"):
        url = "postgresql://" + url[len("postgresql+asyncpg://"):]
    elif url.startswith("postgresql+psycopg://"):
        url = "postgresql://" + url[len("postgresql+psycopg://"):]
    elif url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    return create_engine(url, pool_pre_ping=True)


def init_db() -> None:
    with _engine().begin() as connection:
        connection.execute(text("""
            CREATE TABLE IF NOT EXISTS application_audit (
                thread_id TEXT PRIMARY KEY,
                checkpoint_id TEXT NOT NULL,
                company TEXT NOT NULL,
                job_title TEXT NOT NULL,
                score DOUBLE PRECISION NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                payload_hash TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                packet_json TEXT NOT NULL DEFAULT '{}',
                approved BOOLEAN,
                reviewer_note TEXT,
                submission_ref TEXT,
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """))
        columns = {
            column["name"]
            for column in inspect(connection).get_columns("application_audit")
        }
        if "previous_payload_hash" not in columns:
            connection.execute(
                text("ALTER TABLE application_audit ADD COLUMN previous_payload_hash TEXT")
            )


@contextmanager
def checkpointer() -> Generator[Any, None, None]:
    url = checkpoint_database_url(get_settings().database_url)
    if url.startswith(("postgresql://", "postgres://")):
        from langgraph.checkpoint.postgres import PostgresSaver

        with PostgresSaver.from_conn_string(url) as saver:
            saver.setup()
            yield saver
        return

    from langgraph.checkpoint.sqlite import SqliteSaver

    path = url.removeprefix("sqlite:///")
    connection = sqlite3.connect(path, check_same_thread=False)
    try:
        saver = SqliteSaver(connection)
        saver.setup()
        yield saver
    finally:
        connection.close()


def payload_hash(data: dict[str, Any]) -> str:
    from app.schemas import canonical_payload_hash

    return canonical_payload_hash(data)


def upsert_audit(
    *,
    thread_id: str,
    checkpoint_id: str,
    company: str,
    job_title: str,
    score: float,
    status: str,
    p_hash: str,
    payload: dict[str, Any],
    packet: dict[str, Any] | None = None,
) -> None:
    with _engine().begin() as connection:
        connection.execute(
            text("""
                INSERT INTO application_audit (
                    thread_id, checkpoint_id, company, job_title, score, status,
                    payload_hash, payload_json, packet_json, updated_at
                )
                VALUES (
                    :thread_id, :checkpoint_id, :company, :job_title, :score,
                    :status, :payload_hash, :payload_json, :packet_json,
                    CURRENT_TIMESTAMP
                )
                ON CONFLICT (thread_id) DO UPDATE SET
                    checkpoint_id = excluded.checkpoint_id,
                    company = excluded.company,
                    job_title = excluded.job_title,
                    score = excluded.score,
                    status = excluded.status,
                    payload_hash = excluded.payload_hash,
                    payload_json = excluded.payload_json,
                    packet_json = excluded.packet_json,
                    approved = NULL,
                    reviewer_note = NULL,
                    submission_ref = NULL,
                    updated_at = CURRENT_TIMESTAMP
            """),
            {
                "thread_id": thread_id,
                "checkpoint_id": checkpoint_id,
                "company": company,
                "job_title": job_title,
                "score": score,
                "status": status,
                "payload_hash": p_hash,
                "payload_json": json.dumps(payload, sort_keys=True),
                "packet_json": json.dumps(packet or {}, sort_keys=True),
            },
        )


def get_audit(thread_id: str) -> dict[str, Any] | None:
    with _engine().connect() as connection:
        row = connection.execute(
            text("SELECT * FROM application_audit WHERE thread_id = :thread_id"),
            {"thread_id": thread_id},
        ).mappings().first()
    if row is None:
        return None
    result = dict(row)
    result["packet"] = json.loads(result.pop("packet_json"))
    result["payload"] = json.loads(result.pop("payload_json"))
    if result["approved"] is not None:
        result["approved"] = bool(result["approved"])
    return result


def finalize_audit(
    *,
    thread_id: str,
    expected_hash: str,
    status: str,
    approved: bool,
    reviewer_note: str | None,
    submission_ref: str | None = None,
) -> dict[str, Any] | None:
    with _engine().begin() as connection:
        connection.execute(
            text("""
                UPDATE application_audit
                SET status = :status, approved = :approved,
                    reviewer_note = :reviewer_note,
                    submission_ref = COALESCE(:submission_ref, submission_ref),
                    updated_at = CURRENT_TIMESTAMP
                WHERE thread_id = :thread_id AND payload_hash = :payload_hash
                    AND status = 'pending_approval'
            """),
            {
                "thread_id": thread_id,
                "payload_hash": expected_hash,
                "status": status,
                "approved": approved,
                "reviewer_note": reviewer_note,
                "submission_ref": submission_ref,
            },
        )
    return get_audit(thread_id)


def edit_audit(
    thread_id: str,
    expected_hash: str,
    payload: dict[str, Any],
    new_hash: str,
    checkpoint_id: str,
) -> dict[str, Any] | None:
    with _engine().begin() as connection:
        connection.execute(
            text("""
                UPDATE application_audit
                SET checkpoint_id = :checkpoint_id,
                    company = :company, job_title = :job_title,
                    score = 0, status = 'editing',
                    previous_payload_hash = :expected_hash,
                    payload_hash = :new_hash, payload_json = :payload_json,
                    packet_json = '{}', approved = NULL, reviewer_note = NULL,
                    submission_ref = NULL, updated_at = CURRENT_TIMESTAMP
                WHERE thread_id = :thread_id AND payload_hash = :expected_hash
                    AND status = 'pending_approval'
            """),
            {
                "thread_id": thread_id,
                "expected_hash": expected_hash,
                "new_hash": new_hash,
                "payload_json": json.dumps(payload, sort_keys=True),
                "checkpoint_id": checkpoint_id,
                "company": payload["company"],
                "job_title": payload["job_title"],
            },
        )
    return get_audit(thread_id)
