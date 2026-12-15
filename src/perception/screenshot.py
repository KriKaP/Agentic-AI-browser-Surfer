"""
Screenshot capturer — provides visual perception when DOM parsing isn't enough.
Used as a fallback for complex UIs or when the agent is stuck.
"""

import base64
from playwright.async_api import Page


class ScreenshotCapturer:
    """Captures screenshots of the page or specific elements."""

    def __init__(self, page: Page):
        self.page = page

    async def capture_viewport(self) -> str:
        """Capture the current viewport as a base64-encoded PNG."""
        screenshot_bytes = await self.page.screenshot(
            full_page=False,
            type="png",
        )
        return base64.b64encode(screenshot_bytes).decode("utf-8")

    async def capture_full_page(self) -> str:
        """Capture the entire page (may be very tall)."""
        screenshot_bytes = await self.page.screenshot(
            full_page=True,
            type="png",
        )
        return base64.b64encode(screenshot_bytes).decode("utf-8")

    async def capture_element(self, selector: str) -> str | None:
        """Capture a specific element. Returns None if element not found."""
        try:
            element = self.page.locator(selector)
            screenshot_bytes = await element.screenshot(type="png")
            return base64.b64encode(screenshot_bytes).decode("utf-8")
        except Exception:
            return None
