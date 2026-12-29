import asyncio
import os
import re
from pathlib import Path
from uuid import UUID, uuid4

import pymupdf as fitz
from pydantic import BaseModel, ConfigDict, Field
from sentence_transformers import SentenceTransformer
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.models import ResumeChunk as DbResumeChunk
from app.schemas.resume import LockedResumeFacts, ResumeChunk
from app.services.groq_client import generate_structured_json


class ParsedResume(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resume_id: UUID
    text: str = Field(min_length=1)
    facts: LockedResumeFacts
    chunks: list[ResumeChunk] = Field(default_factory=list)


class ResumeParseError(RuntimeError):
    pass


class ResumeParser:
    def __init__(
        self,
        embedding_model: SentenceTransformer | None = None,
        embedding_model_name: str | None = None,
    ) -> None:
        self._embedding = embedding_model
        self._embedding_model_name = (
            embedding_model_name or settings.embedding_model
        )

    async def persist_chunks(
        self,
        session: AsyncSession,
        parsed: ParsedResume,
    ) -> ParsedResume:
        rows = [
            DbResumeChunk(
                resume_id=chunk.resume_id,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                embedding=chunk.embedding,
            )
            for chunk in parsed.chunks
        ]
        session.add_all(rows)
        await session.commit()
        return parsed

    async def parse_pdf(self, pdf_path: str | Path) -> ParsedResume:
        path = Path(pdf_path)
        if not path.is_file():
            raise ResumeParseError(f"Resume PDF not found: {path}")

        try:
            text = await asyncio.to_thread(self._extract_text, path)
        except Exception as exc:
            raise ResumeParseError(f"Unable to read resume PDF '{path}': {exc}") from exc

        text = self._clean_text(text)
        if not text:
            raise ResumeParseError(f"Resume PDF contains no readable text: {path}")

        facts = await self._extract_locked_facts(text)
        resume_id = uuid4()
        chunks = await self._chunk_and_embed(resume_id, text)
        return ParsedResume(
            resume_id=resume_id,
            text=text,
            facts=facts,
            chunks=chunks,
        )

    def _extract_text(self, path: Path) -> str:
        with fitz.open(path) as document:
            if document.is_encrypted:
                raise ResumeParseError("Encrypted resume PDFs are not supported")
            return "\n".join(page.get_text("text") for page in document)

    @staticmethod
    def _clean_text(text: str) -> str:
        text = text.replace("\x00", " ")
        text = re.sub(r"[ \t]+", " ", text)
        return re.sub(r"\n{3,}", "\n\n", text).strip()

    async def _extract_locked_facts(self, text: str) -> LockedResumeFacts:
        api_key = getattr(settings, "groq_api_key", "") or os.environ.get("GROQ_API_KEY", "")
        if not api_key:
            raise ResumeParseError("GROQ_API_KEY is required to extract locked resume facts")

        model = getattr(settings, "groq_model", "") or os.environ.get(
            "GROQ_MODEL", "openai/gpt-oss-120b"
        )

        system_prompt = (
            "Extract resume facts only from the supplied resume text. "
            "Use null or empty lists for information that is absent. "
            "Do not infer, normalize beyond explicit text, or add facts. "
            "The returned JSON will become locked resume facts and must not be changed later."
        )
        user_prompt = f"RESUME TEXT:\n{text}"

        try:
            facts = await asyncio.wait_for(
                generate_structured_json(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    schema_model=LockedResumeFacts,
                    model=model,
                ),
                timeout=60,
            )
        except Exception as exc:
            raise ResumeParseError(f"Groq resume fact extraction failed: {exc}") from exc

        if not isinstance(facts, LockedResumeFacts):
            try:
                return LockedResumeFacts.model_validate(facts)
            except Exception as exc:
                raise ResumeParseError(
                    f"Groq returned invalid locked resume facts: {exc}"
                ) from exc

        return facts

    async def _chunk_and_embed(
        self,
        resume_id: UUID,
        text: str,
    ) -> list[ResumeChunk]:
        chunks = self._split_text(text)
        if not chunks:
            raise ResumeParseError("Resume text could not be chunked")

        model = await asyncio.to_thread(self._get_embedding_model)
        embeddings = await asyncio.to_thread(
            model.encode,
            chunks,
            normalize_embeddings=True,
        )

        return [
            ResumeChunk(
                resume_id=resume_id,
                chunk_index=index,
                text=chunk,
                embedding=embedding.tolist(),
            )
            for index, (chunk, embedding) in enumerate(zip(chunks, embeddings))
        ]

    def _get_embedding_model(self) -> SentenceTransformer:
        if self._embedding is None:
            self._embedding = SentenceTransformer(self._embedding_model_name)
        return self._embedding

    @staticmethod
    def _split_text(text: str, size: int = 800, overlap: int = 120) -> list[str]:
        if size <= overlap:
            raise ValueError("Chunk size must be greater than overlap")

        chunks: list[str] = []
        for start in range(0, len(text), size - overlap):
            chunk = text[start:start + size].strip()
            if chunk:
                chunks.append(chunk)
            if start + size >= len(text):
                break
        return chunks