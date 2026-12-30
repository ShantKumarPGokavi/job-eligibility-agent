import logging

import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)


async def notify_n8n(event: dict[str, object]) -> None:
    webhook_url = get_settings().n8n_webhook_url
    if not webhook_url:
        return
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            response = await client.post(webhook_url, json=event)
            response.raise_for_status()
    except (httpx.HTTPError, ValueError):
        logger.exception("n8n notification failed")
