"""
Browser lifecycle manager.
Handles Playwright browser/context creation with stealth defaults.
"""

import asyncio
from playwright.async_api import async_playwright, Browser, BrowserContext, Page, Playwright
from config.settings import settings


class BrowserManager:
    """Manages the Playwright browser instance and creates isolated contexts."""

    def __init__(self, headless: bool | None = None):
        self.headless = headless if headless is not None else settings.headless
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None

    async def start(self) -> None:
        """Launch the Playwright browser."""
        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(
            headless=self.headless,
            args=[
                "--disable-blink-features=AutomationControlled",
                "--no-sandbox",
                "--disable-dev-shm-usage",
            ],
        )

    async def new_context(self, **kwargs) -> BrowserContext:
        """Create an isolated browser context with realistic fingerprint."""
        if not self._browser:
            await self.start()

        default_opts = {
            "viewport": {
                "width": settings.viewport_width,
                "height": settings.viewport_height,
            },
            "user_agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Safari/537.36"
            ),
            "locale": "en-US",
            "timezone_id": "America/New_York",
            "color_scheme": "light",
        }
        default_opts.update(kwargs)
        return await self._browser.new_context(**default_opts)

    async def new_page(self, context: BrowserContext | None = None) -> Page:
        """Create a new page, optionally inside an existing context."""
        if context is None:
            context = await self.new_context()
        page = await context.new_page()

        # Inject stealth script to remove webdriver flag
        await page.add_init_script("""
            Object.defineProperty(navigator, 'webdriver', { get: () => undefined });
        """)
        return page

    async def shutdown(self) -> None:
        """Gracefully close everything."""
        if self._browser:
            await self._browser.close()
            self._browser = None
        if self._playwright:
            await self._playwright.stop()
            self._playwright = None

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, *args):
        await self.shutdown()
