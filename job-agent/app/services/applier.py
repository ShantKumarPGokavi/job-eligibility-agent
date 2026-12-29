import asyncio
import hashlib
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from playwright.async_api import (
    Browser,
    BrowserContext,
    Page,
    Playwright,
    async_playwright,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Application
from app.schemas.application import ApplicationState, ApplicationStatus
from app.schemas.resume import LockedResumeFacts


class ApplierError(RuntimeError):
    def __init__(self, message: str, state: ApplicationState) -> None:
        super().__init__(message)
        self.state = state


class MissingPlaywrightSelectorsError(ApplierError):
    pass


class Applier:
    def __init__(
        self,
        artifacts_dir: str | Path = "artifacts",
        headless: bool = False,
        record_video: bool = False,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.headless = headless
        self.record_video = record_video

    async def fill_application(
        self,
        session: AsyncSession,
        application_id: UUID,
        job_url: str,
        facts: LockedResumeFacts,
        confirmation: Callable[[], Awaitable[bool]] | None = None,
    ) -> ApplicationState:
        url_hash = hashlib.sha256(job_url.strip().encode("utf-8")).hexdigest()
        record = await session.scalar(
            select(Application).where(Application.id == application_id)
        )
        if record is None:
            raise ApplierError(
                f"Application not found: {application_id}",
                ApplicationState(job_url_hash=url_hash, status=ApplicationStatus.FAILED),
            )

        state = ApplicationState(
            status=ApplicationStatus.FILLING,
            job_url_hash=url_hash,
            updated_at=datetime.now(UTC),
        )
        await self._persist(session, record, state)

        browser: Browser | None = None
        context: BrowserContext | None = None
        page: Page | None = None
        playwright: Playwright | None = None

        try:
            playwright = await async_playwright().start()
            browser = await playwright.chromium.launch(headless=self.headless)
            context_options: dict[str, Any] = {}
            if self.record_video:
                self.artifacts_dir.mkdir(parents=True, exist_ok=True)
                context_options["record_video_dir"] = str(self.artifacts_dir)
                context_options["record_video_size"] = {"width": 1280, "height": 720}

            context = await browser.new_context(**context_options)
            page = await context.new_page()
            await page.goto(job_url, wait_until="domcontentloaded", timeout=30_000)
            await self._wait_for_stability(page)

            filled, missing = await self._fill_supported_fields(page, facts)
            state = ApplicationState(
                status=ApplicationStatus.MANUAL_CONFIRMATION_REQUIRED,
                job_url_hash=url_hash,
                filled_fields=filled,
                missing_selectors=missing,
                updated_at=datetime.now(UTC),
            )

            self.artifacts_dir.mkdir(parents=True, exist_ok=True)
            screenshot = self.artifacts_dir / f"{url_hash[:16]}-application.png"
            await page.screenshot(path=str(screenshot), full_page=True)
            state.screenshot_path = str(screenshot)
            await self._persist(session, record, state)

            confirmed = await (
                confirmation()
                if confirmation is not None
                else asyncio.to_thread(self._default_confirmation)
            )
            if confirmed:
                state.status = ApplicationStatus.COMPLETED
            else:
                state.status = ApplicationStatus.MANUAL_CONFIRMATION_REQUIRED
            state.updated_at = datetime.now(UTC)
            await self._persist(session, record, state)

            if missing:
                raise MissingPlaywrightSelectorsError(
                    f"Could not find supported form fields: {', '.join(missing)}",
                    state,
                )
            return state
        except MissingPlaywrightSelectorsError:
            raise
        except Exception as exc:
            state.status = ApplicationStatus.FAILED
            state.error = str(exc)
            state.updated_at = datetime.now(UTC)
            await self._persist(session, record, state)
            raise ApplierError(f"Application fill failed: {exc}", state) from exc
        finally:
            if context is not None:
                await context.close()
                if self.record_video and page is not None:
                    video = page.video
                    if video is not None:
                        video_path = await video.path()
                        state.video_path = video_path
                        await self._persist(session, record, state)
            if browser is not None:
                await browser.close()
            if playwright is not None:
                await playwright.stop()

    async def _wait_for_stability(self, page: Page) -> None:
        try:
            await page.wait_for_load_state("networkidle", timeout=15_000)
        except Exception:
            await page.wait_for_timeout(1_000)

        try:
            await page.wait_for_selector(
                "input, select, textarea, form",
                state="visible",
                timeout=15_000,
            )
        except Exception as exc:
            raise ApplierError(
                f"No visible form controls found on loaded page: {exc}",
                ApplicationState(
                    status=ApplicationStatus.FAILED,
                    job_url_hash="",
                ),
            ) from exc
        await page.wait_for_timeout(750)

    async def _fill_supported_fields(
        self,
        page: Page,
        facts: LockedResumeFacts,
    ) -> tuple[list[str], list[str]]:
        field_values: dict[str, str | None] = {
            "full_name": facts.full_name,
            "email": facts.email,
            "phone": facts.phone,
            "location": facts.location,
            "summary": facts.summary,
        }
        selector_sets: dict[str, tuple[str, ...]] = {
            "full_name": (
                "input[name*='name' i]",
                "input[id*='name' i]",
                "input[placeholder*='name' i]",
                "input[aria-label*='name' i]",
            ),
            "email": (
                "input[type='email']",
                "input[name*='email' i]",
                "input[id*='email' i]",
                "input[aria-label*='email' i]",
            ),
            "phone": (
                "input[type='tel']",
                "input[name*='phone' i]",
                "input[name*='mobile' i]",
                "input[id*='phone' i]",
                "input[aria-label*='phone' i]",
            ),
            "location": (
                "input[name*='location' i]",
                "input[name*='city' i]",
                "input[id*='location' i]",
                "input[aria-label*='location' i]",
            ),
            "summary": (
                "textarea[name*='summary' i]",
                "textarea[name*='about' i]",
                "textarea[id*='summary' i]",
                "textarea[aria-label*='summary' i]",
            ),
        }

        filled: list[str] = []
        missing: list[str] = []
        for field, value in field_values.items():
            if not value:
                continue
            target = None
            for selector in selector_sets[field]:
                locator = page.locator(selector)
                if await locator.count() > 0:
                    candidate = locator.first
                    if await candidate.is_visible():
                        target = candidate
                        break
            if target is None:
                missing.append(field)
                continue
            try:
                await target.wait_for(state="visible", timeout=5_000)
                await target.fill(value)
                filled.append(field)
            except Exception:
                missing.append(field)
        return filled, missing

    @staticmethod
    def _default_confirmation() -> bool:
        return input(
            "Review the filled form in the browser. "
            "No submit button was clicked. Type CONFIRM to record completion: "
        ).strip().upper() == "CONFIRM"

    @staticmethod
    async def _persist(
        session: AsyncSession,
        record: Application,
        state: ApplicationState,
    ) -> None:
        record.status = state.status.value
        record.state = state.model_dump(mode="json")
        record.screenshot_path = state.screenshot_path
        await session.commit()
