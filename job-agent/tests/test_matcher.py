from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.config import settings
from app.schemas.job import EligibilityScore, JobInput
from app.schemas.resume import LockedResumeFacts
from app.services.matcher import DuplicateJobError, Matcher


class FakeEmbedding:
    def encode(self, value, normalize_embeddings=True):
        import numpy as np

        if isinstance(value, list):
            return np.array([[1.0, 0.0] for _ in value])
        return np.array([1.0, 0.0])


class FakeResult:
    def __init__(self, scalar=None, rows=None) -> None:
        self._scalar = scalar
        self._rows = rows or []

    def scalar_one_or_none(self):
        return self._scalar

    def scalars(self):
        return SimpleNamespace(all=lambda: self._rows)


class FakeSession:
    def __init__(self, existing_job=None) -> None:
        self.existing_job = existing_job
        self.added = []
        self.committed = False

    async def execute(self, statement):
        return FakeResult(scalar=self.existing_job)

    def add(self, value) -> None:
        self.added.append(value)

    async def flush(self) -> None:
        return None

    async def commit(self) -> None:
        self.committed = True

    async def rollback(self) -> None:
        return None


class FakeGemini:
    class Aio:
        class Models:
            async def generate_content(self, **kwargs):
                schema = kwargs["config"].response_schema
                if schema is EligibilityScore:
                    parsed = EligibilityScore(
                        score=82,
                        summary="Strong grounded match",
                        matched_skills=["Python"],
                        missing_skills=["Kubernetes"],
                        experience_gaps=[],
                    )
                else:
                    from app.services.matcher import TailoredBulletSet

                    parsed = TailoredBulletSet(
                        bullets=[
                            {
                                "bullet": "Built Python services.",
                                "grounded_in": ["Python"],
                            }
                        ]
                    )

                return SimpleNamespace(parsed=parsed, text=None)

        models = Models()

    aio = Aio()


def test_rank_chunks_prefers_matching_embedding() -> None:
    ranked = Matcher.rank_chunks(
        job_embedding=[1.0, 0.0],
        chunks=[
            ("Python service", [1.0, 0.0]),
            ("Sales campaign", [0.0, 1.0]),
        ],
        limit=1,
    )
    assert ranked == ["Python service"]


@pytest.mark.asyncio
async def test_prefilter_uses_embedding_and_database(monkeypatch) -> None:
    session = FakeSession()
    matcher = Matcher(
        embedding_model=FakeEmbedding(),
        gemini_client=FakeGemini(),
    )
    rows = [SimpleNamespace(text="Python experience")]
    session.execute = lambda statement: _async_result(rows)

    result = await matcher.prefilter(
        session=session,
        resume_id=uuid4(),
        job_description="Python backend role",
        limit=3,
    )
    assert result == rows


async def _async_result(rows):
    return FakeResult(rows=rows)


@pytest.mark.asyncio
async def test_duplicate_job_is_rejected(monkeypatch) -> None:
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    matcher = Matcher(
        embedding_model=FakeEmbedding(),
        gemini_client=FakeGemini(),
    )
    session = FakeSession(existing_job=uuid4())
    job = JobInput(
        url="https://example.com/jobs/123",
        title="Python Engineer",
        description="Build Python services",
    )

    with pytest.raises(DuplicateJobError, match="already been scored"):
        await matcher.score_job(
            session=session,
            job=job,
            locked_facts=LockedResumeFacts(full_name="Ada", skills=["Python"]),
            resume_id=uuid4(),
        )


@pytest.mark.asyncio
async def test_scoring_returns_valid_pydantic_result(monkeypatch) -> None:
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    matcher = Matcher(
        embedding_model=FakeEmbedding(),
        gemini_client=FakeGemini(),
    )
    session = FakeSession()
    matcher.prefilter = _empty_prefilter
    job = JobInput(
        url="https://example.com/jobs/456",
        title="Python Engineer",
        description="Build Python services",
    )

    result = await matcher.score_job(
        session=session,
        job=job,
        locked_facts=LockedResumeFacts(full_name="Ada", skills=["Python"]),
        resume_id=uuid4(),
    )

    assert result.eligibility.score == 82
    assert result.tailored_bullets[0].grounded_in == ["Python"]
    assert session.committed is True


async def _empty_prefilter(*args, **kwargs):
    return []
