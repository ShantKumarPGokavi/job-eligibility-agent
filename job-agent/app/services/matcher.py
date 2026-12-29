import asyncio
import hashlib
import os
from typing import Sequence

from pydantic import BaseModel, ConfigDict, Field
from sentence_transformers import SentenceTransformer
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.models import Application, Job, ResumeChunk as DbResumeChunk
from app.schemas.job import (
    EligibilityScore,
    JobInput,
    JobMatchResult,
    TailoredBullet,
)
from app.schemas.resume import LockedResumeFacts
from app.services.groq_client import generate_structured_json


class TailoredBulletSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bullets: list[TailoredBullet] = Field(default_factory=list)


class DuplicateJobError(RuntimeError):
    pass


class MatcherError(RuntimeError):
    pass


def job_url_hash(url: str) -> str:
    return hashlib.sha256(url.strip().encode("utf-8")).hexdigest()


class Matcher:
    def __init__(
        self,
        embedding_model: SentenceTransformer | None = None,
        embedding_model_name: str | None = None,
    ) -> None:
        self._embedding = embedding_model
        self._embedding_model_name = (
            embedding_model_name or settings.embedding_model
        )

    async def prefilter(
        self,
        session: AsyncSession,
        resume_id: object,
        job_description: str,
        limit: int = 8,
    ) -> list[DbResumeChunk]:
        if not job_description.strip():
            raise MatcherError("Job description cannot be empty")

        model = await asyncio.to_thread(self._get_embedding_model)
        embedding = await asyncio.to_thread(
            model.encode,
            job_description,
            normalize_embeddings=True,
        )
        stmt = (
            select(DbResumeChunk)
            .where(DbResumeChunk.resume_id == resume_id)
            .order_by(DbResumeChunk.embedding.cosine_distance(embedding.tolist()))
            .limit(limit)
        )
        result = await session.execute(stmt)
        return list(result.scalars().all())

    @staticmethod
    def rank_chunks(
        job_embedding: list[float],
        chunks: Sequence[tuple[str, list[float]]],
        limit: int = 8,
    ) -> list[str]:
        def cosine(left: Sequence[float], right: Sequence[float]) -> float:
            if len(left) != len(right) or not left:
                raise MatcherError("Embedding dimensions are invalid")
            dot = sum(a * b for a, b in zip(left, right))
            left_norm = sum(a * a for a in left) ** 0.5
            right_norm = sum(b * b for b in right) ** 0.5
            if left_norm == 0 or right_norm == 0:
                return 0.0
            return dot / (left_norm * right_norm)

        ranked = sorted(
            ((cosine(job_embedding, embedding), text) for text, embedding in chunks),
            key=lambda item: item[0],
            reverse=True,
        )
        return [text for _, text in ranked[:limit]]

    async def score_job(
        self,
        session: AsyncSession,
        job: JobInput,
        locked_facts: LockedResumeFacts,
        resume_id: object,
    ) -> JobMatchResult:
        url_hash = job_url_hash(job.url)
        existing = await session.execute(
            select(Job.id).where(Job.url_hash == url_hash)
        )
        if existing.scalar_one_or_none() is not None:
            raise DuplicateJobError(f"Job has already been scored: {job.url}")

        api_key = getattr(settings, "groq_api_key", "") or os.environ.get("GROQ_API_KEY", "")
        if not api_key:
            raise MatcherError("GROQ_API_KEY is required for eligibility scoring")

        prefiltered = await self.prefilter(
            session=session,
            resume_id=resume_id,
            job_description=job.description,
        )
        resume_context = "\n\n".join(
            chunk.text for chunk in prefiltered
        ) or locked_facts.model_dump_json()

        eligibility = await self._generate(
            EligibilityScore,
            (
                "Score the candidate against the job using only the LOCKED RESUME "
                "FACTS below. Never infer a skill, certification, employer, degree, "
                "or experience that is not explicitly present. Missing requirements "
                "must appear in missing_skills or experience_gaps. "
                "Use the resume context only to verify evidence already present in "
                "the locked facts.\n\n"
                f"LOCKED RESUME FACTS:\n{locked_facts.model_dump_json()}\n\n"
                f"SEMANTIC RESUME CONTEXT:\n{resume_context}\n\n"
                f"JOB:\n{job.model_dump_json()}"
            ),
        )
        bullets = await self._generate(
            TailoredBulletSet,
            (
                "Create at most five concise resume bullets for this job using only "
                "the LOCKED RESUME FACTS. Every grounded_in entry must quote or name "
                "specific evidence from those locked facts. Do not invent results, "
                "technologies, employers, metrics, or achievements.\n\n"
                f"LOCKED RESUME FACTS:\n{locked_facts.model_dump_json()}\n\n"
                f"JOB:\n{job.model_dump_json()}"
            ),
        )
        result = JobMatchResult(
            eligibility=eligibility,
            tailored_bullets=bullets.bullets,
        )
        record = Job(
            url=job.url,
            url_hash=url_hash,
            title=job.title,
            company=job.company,
            description=job.description,
            location=job.location,
            eligibility_score=eligibility.score,
            eligibility_json=result.model_dump(mode="json"),
        )
        session.add(record)
        try:
            await session.flush()
            for chunk in prefiltered:
                chunk.job_id = record.id
            session.add(
                Application(
                    job_id=record.id,
                    job_url_hash=url_hash,
                    status="draft",
                    state={
                        "status": "draft",
                        "job_url_hash": url_hash,
                        "filled_fields": [],
                        "missing_selectors": [],
                    },
                )
            )
            await session.commit()
        except IntegrityError as exc:
            await session.rollback()
            raise DuplicateJobError(
                f"Job has already been scored: {job.url}"
            ) from exc
        return result

    async def _generate(
        self,
        schema: type[EligibilityScore] | type[TailoredBulletSet],
        prompt: str,
    ) -> EligibilityScore | TailoredBulletSet:
        model = getattr(settings, "groq_model", "") or os.environ.get(
            "GROQ_MODEL", "openai/gpt-oss-120b"
        )
        system_prompt = (
            "Return only valid JSON matching the requested schema. "
            "Follow instructions strictly and do not invent facts."
        )
        try:
            result = await asyncio.wait_for(
                generate_structured_json(
                    system_prompt=system_prompt,
                    user_prompt=prompt,
                    schema_model=schema,
                    model=model,
                ),
                timeout=60,
            )
        except Exception as exc:
            raise MatcherError(f"Groq structured matching failed: {exc}") from exc

        if not isinstance(result, schema):
            try:
                return schema.model_validate(result)
            except Exception as exc:
                raise MatcherError(
                    f"Groq returned malformed {schema.__name__}: {exc}"
                ) from exc
        return result

    def _get_embedding_model(self) -> SentenceTransformer:
        if self._embedding is None:
            self._embedding = SentenceTransformer(self._embedding_model_name)
        return self._embedding