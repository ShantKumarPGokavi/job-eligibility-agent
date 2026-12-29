import hashlib
import json
from typing import Any
import psycopg
from psycopg.rows import dict_row

from app.config import get_settings


def payload_hash(data: dict[str, Any]) -> str:
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def init_audit_table() -> None:
    uri = get_settings().database_url
    sql = """
    CREATE TABLE IF NOT EXISTS application_audit (
        thread_id TEXT PRIMARY KEY,
        company TEXT NOT NULL,
        job_title TEXT NOT NULL,
        score DOUBLE PRECISION NOT NULL,
        status TEXT NOT NULL,
        payload_hash TEXT NOT NULL,
        packet_json JSONB NOT NULL DEFAULT '{}'::jsonb,
        approved BOOLEAN,
        reviewer_note TEXT,
        submission_ref TEXT,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """
    with psycopg.connect(uri, autocommit=True) as conn:
        conn.execute(sql)


def upsert_audit(
    *,
    thread_id: str,
    company: str,
    job_title: str,
    score: float,
    status: str,
    p_hash: str,
    packet: dict[str, Any] | None = None,
) -> None:
    uri = get_settings().database_url
    sql = """
    INSERT INTO application_audit (
        thread_id, company, job_title, score, status, payload_hash, packet_json, updated_at
    )
    VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, NOW())
    ON CONFLICT (thread_id) DO UPDATE SET
        status = EXCLUDED.status,
        packet_json = COALESCE(EXCLUDED.packet_json, application_audit.packet_json),
        updated_at = NOW();
    """
    with psycopg.connect(uri, autocommit=True) as conn:
        conn.execute(
            sql,
            (
                thread_id,
                company,
                job_title,
                score,
                status,
                p_hash,
                json.dumps(packet or {}),
            ),
        )


def finalize_audit(
    *,
    thread_id: str,
    status: str,
    approved: bool,
    reviewer_note: str | None,
    submission_ref: str | None = None,
) -> None:
    uri = get_settings().database_url
    sql = """
    UPDATE application_audit
    SET status = %s,
        approved = %s,
        reviewer_note = %s,
        submission_ref = COALESCE(%s, submission_ref),
        updated_at = NOW()
    WHERE thread_id = %s;
    """
    with psycopg.connect(uri, autocommit=True) as conn:
        conn.execute(sql, (status, approved, reviewer_note, submission_ref, thread_id))


def get_audit(thread_id: str) -> dict[str, Any] | None:
    uri = get_settings().database_url
    with psycopg.connect(uri, row_factory=dict_row) as conn:
        row = conn.execute(
            "SELECT * FROM application_audit WHERE thread_id = %s;",
            (thread_id,),
        ).fetchone()
        return dict(row) if row else None