"""
Atomic browser actions that the LLM can invoke.
Each action is a validated, self-contained operation that returns a structured result.
"""

from dataclasses import dataclass, field
from playwright.async_api import Page
from config.settings import settings


@dataclass
class ActionResult:
    """Structured result from any browser action."""
    success: bool
    action: str
    message: str
    data: dict = field(default_factory=dict)

    def __str__(self) -> str:
        icon = "✅" if self.success else "❌"
        return f"{icon} {self.action}: {self.message}"


class ActionExecutor:
    """Executes atomic browser actions against a Playwright page."""

    def __init__(self, page: Page):
        self.page = page
        self.timeout = settings.action_timeout_ms

    async def click(self, selector: str) -> ActionResult:
        """Click on an element."""
        try:
            await self.page.locator(selector).click(timeout=self.timeout)
            return ActionResult(
                success=True, action="click",
                message=f"Clicked element: {selector}"
            )
        except Exception as e:
            return ActionResult(
                success=False, action="click",
                message=f"Failed to click '{selector}': {type(e).__name__}: {e}"
            )

    async def type_text(self, selector: str, text: str, clear_first: bool = True) -> ActionResult:
        """Type text into an input field using human-like keystrokes."""
        try:
            loc = self.page.locator(selector)
            # Click to focus the element
            await loc.click(timeout=self.timeout)
            if clear_first:
                # Select all existing text and delete it
                await self.page.keyboard.press("Control+a")
                await self.page.keyboard.press("Backspace")
            # Type character by character with small delays (more human-like)
            await self.page.keyboard.type(text, delay=30)
            return ActionResult(
                success=True, action="type_text",
                message=f"Typed '{text[:50]}...' into {selector}" if len(text) > 50 else f"Typed '{text}' into {selector}"
            )
        except Exception as e:
            return ActionResult(
                success=False, action="type_text",
                message=f"Failed to type into '{selector}': {type(e).__name__}: {e}"
            )

    async def navigate(self, url: str) -> ActionResult:
        """Navigate to a URL."""
        try:
            response = await self.page.goto(url, wait_until="domcontentloaded", timeout=30000)
            status = response.status if response else "unknown"
            return ActionResult(
                success=True, action="navigate",
                message=f"Navigated to {url} (status: {status})",
                data={"status_code": status},
            )
        except Exception as e:
            return ActionResult(
                success=False, action="navigate",
                message=f"Navigation to '{url}' failed: {type(e).__name__}: {e}"
            )

    async def scroll(self, direction: str = "down", amount: int = 500) -> ActionResult:
        """Scroll the page up or down."""
        try:
            delta = amount if direction == "down" else -amount
            await self.page.mouse.wheel(0, delta)
            await self.page.wait_for_timeout(300)
            return ActionResult(
                success=True, action="scroll",
                message=f"Scrolled {direction} by {amount}px"
            )
        except Exception as e:
            return ActionResult(
                success=False, action="scroll",
                message=f"Scroll failed: {type(e).__name__}: {e}"
            )

    async def select_option(self, selector: str, value: str) -> ActionResult:
        """Select an option from a dropdown."""
        try:
            await self.page.locator(selector).select_option(value, timeout=self.timeout)
            return ActionResult(
                success=True, action="select_option",
                message=f"Selected '{value}' in {selector}"
            )
        except Exception as e:
            return ActionResult(
                success=False, action="select_option",
                message=f"Select failed on '{selector}': {type(e).__name__}: {e}"
            )

    async def press_key(self, key: str) -> ActionResult:
        """Press a keyboard key."""
        try:
            await self.page.keyboard.press(key)
            return ActionResult(
                success=True, action="press_key",
                message=f"Pressed key: {key}"
            )
        except Exception as e:
            return ActionResult(
                success=False, action="press_key",
                message=f"Key press failed for '{key}': {type(e).__name__}: {e}"
            )

    async def hover(self, selector: str) -> ActionResult:
        """Hover over an element."""
        try:
            await self.page.locator(selector).hover(timeout=self.timeout)
            return ActionResult(
                success=True, action="hover",
                message=f"Hovered over {selector}"
            )
        except Exception as e:
            return ActionResult(
                success=False, action="hover",
                message=f"Hover failed on '{selector}': {type(e).__name__}: {e}"
            )

    async def wait(self, ms: int = 2000) -> ActionResult:
        """Wait for a specified duration."""
        await self.page.wait_for_timeout(ms)
        return ActionResult(
            success=True, action="wait",
            message=f"Waited {ms}ms"
        )

    async def go_back(self) -> ActionResult:
        """Navigate back in browser history."""
        try:
            await self.page.go_back(wait_until="domcontentloaded", timeout=15000)
            return ActionResult(
                success=True, action="go_back",
                message=f"Navigated back to {self.page.url}"
            )
        except Exception as e:
            return ActionResult(
                success=False, action="go_back",
                message=f"Go back failed: {type(e).__name__}: {e}"
            )

    async def extract_text(self, selector: str) -> ActionResult:
        """Extract text content from an element."""
        try:
            text = await self.page.locator(selector).inner_text(timeout=self.timeout)
            return ActionResult(
                success=True, action="extract_text",
                message=f"Extracted text from {selector}",
                data={"text": text},
            )
        except Exception as e:
            return ActionResult(
                success=False, action="extract_text",
                message=f"Text extraction failed for '{selector}': {type(e).__name__}: {e}"
            )
