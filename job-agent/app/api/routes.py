from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_session
from app.schemas.job import JobMatchResult, MatchJobRequest
from app.services.matcher import Matcher
from app.services.resume_parser import ParsedResume, ResumeParser

router = APIRouter()


@router.post("/resumes", response_model=ParsedResume)
async def upload_resume(
    file: UploadFile = File(...),
    session: AsyncSession = Depends(get_session),
) -> ParsedResume:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="A PDF resume file is required")

    temporary = NamedTemporaryFile(delete=False, suffix=".pdf")
    temp_path = Path(temporary.name)
    try:
        temporary.write(await file.read())
        temporary.close()
        parser = ResumeParser()
        parsed = await parser.parse_pdf(temp_path)
        return await parser.persist_chunks(session, parsed)
    finally:
        try:
            temporary.close()
        except OSError:
            pass
        try:
            temp_path.unlink(missing_ok=True)
        except PermissionError:
            pass


@router.post("/jobs/match", response_model=JobMatchResult)
async def match_job(
    request: MatchJobRequest,
    session: AsyncSession = Depends(get_session),
) -> JobMatchResult:
    return await Matcher().score_job(
        session=session,
        job=request.job,
        locked_facts=request.locked_facts,
        resume_id=request.resume_id,
    )