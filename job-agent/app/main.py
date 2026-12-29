from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.config import settings
from app.services.matcher import DuplicateJobError, MatcherError
from app.services.resume_parser import ResumeParseError

app = FastAPI(title=settings.app_name)
app.include_router(router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.exception_handler(ResumeParseError)
async def resume_parse_error(
    request: Request,
    exc: ResumeParseError,
) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.exception_handler(DuplicateJobError)
async def duplicate_job_error(
    request: Request,
    exc: DuplicateJobError,
) -> JSONResponse:
    return JSONResponse(status_code=409, content={"detail": str(exc)})


@app.exception_handler(MatcherError)
async def matcher_error(
    request: Request,
    exc: MatcherError,
) -> JSONResponse:
    return JSONResponse(status_code=502, content={"detail": str(exc)})


@app.exception_handler(ValueError)
async def input_error(
    request: Request,
    exc: ValueError,
) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})
