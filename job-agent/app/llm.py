from typing import Protocol

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool

from app.config import get_settings
from app.schemas import (
    ApplicationPacket,
    FitAssessment,
    RequirementExtraction,
)


@tool
def exact_skill_overlap(resume_skills: list[str], requirements: list[str]) -> list[str]:
    """Return exact case-insensitive skill matches; do not infer synonyms."""
    known = {skill.strip().casefold() for skill in resume_skills}
    return [item for item in requirements if item.strip().casefold() in known]


class AgentLLM(Protocol):
    def extract_requirements(
        self,
        job_title: str,
        company: str,
        requirements: list[str],
    ) -> RequirementExtraction: ...

    def score_fit(
        self,
        resume_skills: list[str],
        requirements: list[str],
    ) -> FitAssessment: ...

    def validate_packet(self, packet: ApplicationPacket) -> ApplicationPacket: ...


class FakeAgentLLM:
    def extract_requirements(
        self,
        job_title: str,
        company: str,
        requirements: list[str],
    ) -> RequirementExtraction:
        _ = job_title, company
        return RequirementExtraction(requirements=requirements)

    def score_fit(
        self,
        resume_skills: list[str],
        requirements: list[str],
    ) -> FitAssessment:
        matched = exact_skill_overlap.invoke(
            {"resume_skills": resume_skills, "requirements": requirements}
        )
        missing = [item for item in requirements if item not in matched]
        score = len(matched) / len(requirements) if requirements else 0
        return FitAssessment(
            score=score,
            matched_skills=matched,
            missing_skills=missing,
            rationale="Deterministic exact skill comparison.",
        )

    def validate_packet(self, packet: ApplicationPacket) -> ApplicationPacket:
        return packet


class LangChainAgentLLM:
    def __init__(self) -> None:
        settings = get_settings()
        if settings.llm_provider == "google" or (
            not settings.llm_provider and settings.google_api_key
        ):
            from langchain_google_genai import ChatGoogleGenerativeAI

            model = settings.llm_model or "gemini-2.0-flash"
            chat = ChatGoogleGenerativeAI(
                model=model,
                google_api_key=settings.google_api_key,
                temperature=0,
            )
        else:
            from langchain_groq import ChatGroq

            model = settings.llm_model or "llama-3.3-70b-versatile"
            chat = ChatGroq(
                model=model,
                api_key=settings.groq_api_key,
                temperature=0,
            )

        self._chat = chat.bind_tools([exact_skill_overlap])

    def extract_requirements(
        self,
        job_title: str,
        company: str,
        requirements: list[str],
    ) -> RequirementExtraction:
        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "Extract explicit job requirements only. Keep each requirement "
                "distinct and do not add skills that are not in the input.",
            ),
            (
                "human",
                "Job: {job_title} at {company}\nRequirements:\n{requirements}",
            ),
        ])
        chain = prompt | self._chat.with_structured_output(RequirementExtraction)
        return chain.invoke({
            "job_title": job_title,
            "company": company,
            "requirements": "\n".join(requirements),
        })

    def score_fit(
        self,
        resume_skills: list[str],
        requirements: list[str],
    ) -> FitAssessment:
        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "Compare only explicitly listed skills. Never infer equivalence. "
                "Return matched and missing requirements as a disjoint, complete "
                "partition. Score is matched count divided by requirement count.",
            ),
            (
                "human",
                "Resume skills: {resume_skills}\nRequirements: {requirements}",
            ),
        ])
        chain = prompt | self._chat.with_structured_output(FitAssessment)
        return chain.invoke({
            "resume_skills": "\n".join(resume_skills),
            "requirements": "\n".join(requirements),
        })

    def validate_packet(self, packet: ApplicationPacket) -> ApplicationPacket:
        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "Validate the application packet against its supplied data. Do not "
                "add candidate claims or alter scores, matched skills, or missing "
                "skills. Correct unsupported cover-note claims.",
            ),
            ("human", "{packet}"),
        ])
        chain = prompt | self._chat.with_structured_output(ApplicationPacket)
        return chain.invoke({"packet": packet.model_dump_json()})


def get_llm() -> AgentLLM:
    settings = get_settings()
    if settings.llm_provider == "fake" or not (
        settings.google_api_key or settings.groq_api_key
    ):
        return FakeAgentLLM()
    return LangChainAgentLLM()
