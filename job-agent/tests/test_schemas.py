import pytest
from pydantic import ValidationError

from app.schemas.application import ApplicationState, ApplicationStatus
from app.schemas.job import EligibilityScore, JobInput
from app.schemas.resume import LockedResumeFacts
from app.services.matcher import Matcher, MatcherError


def test_locked_resume_facts_reject_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        LockedResumeFacts(full_name="Ada", invented_field="not allowed")


def test_eligibility_score_rejects_out_of_range_score() -> None:
    with pytest.raises(ValidationError):
        EligibilityScore(
            score=101,
            summary="Too high",
            matched_skills=[],
            missing_skills=[],
            experience_gaps=[],
        )


def test_application_state_uses_locked_status_values() -> None:
    state = ApplicationState(
        status=ApplicationStatus.DRAFT,
        job_url_hash="a" * 64,
    )
    assert state.status is ApplicationStatus.DRAFT


def test_job_input_requires_description_and_valid_url_shape() -> None:
    with pytest.raises(ValidationError):
        JobInput(url="", title="Engineer", description="")


class FakeMalformedGemini:
    class Aio:
        class Models:
            async def generate_content(self, **kwargs):
                class Response:
                    parsed = None
                    text = '{"score": "not-a-number"}'

                return Response()

        models = Models()

    aio = Aio()


@pytest.mark.asyncio
async def test_bad_llm_output_is_rejected_as_structured_error() -> None:
    matcher = Matcher(gemini_client=FakeMalformedGemini())

    with pytest.raises(MatcherError, match="malformed EligibilityScore"):
        await matcher._generate(EligibilityScore, "invalid test response")
