import asyncio
import copy
import json
import os
import random
from typing import Any, Type, TypeVar

from openai import APIStatusError, AsyncOpenAI
from pydantic import BaseModel

from app.config import settings

T = TypeVar("T", bound=BaseModel)

_client: AsyncOpenAI | None = None


def _resolve_groq_api_key() -> str:
    key = (
        getattr(settings, "groq_api_key", "")
        or os.environ.get("GROQ_API_KEY", "")
    ).strip()
    if not key or key == "gsk_YOUR_NEW_KEY":
        raise RuntimeError("GROQ_API_KEY is missing or still set to the placeholder")
    return key


def get_groq_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(
            api_key=_resolve_groq_api_key(),
            base_url="https://api.groq.com/openai/v1",
        )
    return _client


def _make_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    node = copy.deepcopy(schema)

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            if obj.get("type") == "object" or "properties" in obj:
                props = obj.get("properties")
                if isinstance(props, dict):
                    obj["required"] = list(props.keys())
                obj.setdefault("additionalProperties", False)
            for value in obj.values():
                _walk(value)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    _walk(node)
    return node


def _extract_json_text(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = (
            text.removeprefix("```json")
            .removeprefix("```")
            .removesuffix("```")
            .strip()
        )
    return text


def _is_schema_error(exc: APIStatusError) -> bool:
    if exc.status_code != 400:
        return False
    msg = str(exc).lower()
    return "json_schema" in msg or "response_format" in msg or "schema" in msg


async def generate_structured_json(
    *,
    system_prompt: str,
    user_prompt: str,
    schema_model: Type[T],
    model: str | None = None,
    max_retries: int = 3,
) -> T:
    client = get_groq_client()
    target_model = (
        model
        or getattr(settings, "groq_model", "")
        or os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
    )

    strict_schema = _make_strict_schema(schema_model.model_json_schema())
    strict_mode = True

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": schema_model.__name__,
                "strict": strict_mode,
                "schema": strict_schema,
            },
        }
        try:
            resp = await client.chat.completions.create(
                model=target_model,
                temperature=0,
                response_format=response_format,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            raw_content = resp.choices[0].message.content or "{}"
            cleaned = _extract_json_text(raw_content)
            return schema_model.model_validate(json.loads(cleaned))
        except APIStatusError as exc:
            last_exc = exc
            if strict_mode and _is_schema_error(exc):
                strict_mode = False
                continue
            if exc.status_code not in (429, 500, 502, 503, 504) or attempt == max_retries - 1:
                raise
            await asyncio.sleep((2 ** attempt) + random.uniform(0, 0.4))

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Groq structured generation failed without an exception")