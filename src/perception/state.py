"""
Unified page state representation.
Combines DOM elements + visual data into a single object for the LLM.
"""

from dataclasses import dataclass, field


@dataclass
class ElementRef:
    """A single interactive element on the page."""
    ref_id: str            # Short ID like "@e1", "@e2"
    role: str              # Semantic role: button, textbox, link, etc.
    name: str              # Accessible name / visible label
    tag: str = ""          # HTML tag name
    value: str | None = None       # Current value (for inputs)
    placeholder: str | None = None # Placeholder text
    states: list[str] = field(default_factory=list)  # focused, disabled, checked, etc.
    selector: str = ""     # Playwright-compatible selector for execution
    text_content: str = "" # Inner text content (for links, buttons)

    def to_prompt_line(self) -> str:
        """Format this element as a compact line for the LLM prompt."""
        parts = [f'{self.ref_id} [{self.role}]']

        label = self.name or self.text_content or self.placeholder or ""
        if label:
            parts.append(f'"{label[:80]}"')

        if self.value:
            parts.append(f'value="{self.value[:50]}"')
        if self.placeholder and not self.value:
            parts.append(f'placeholder="{self.placeholder[:40]}"')
        if self.states:
            parts.append(f'[{", ".join(self.states)}]')

        return " ".join(parts)


@dataclass
class PageState:
    """Complete snapshot of the current page state for the LLM."""
    url: str
    title: str
    elements: list[ElementRef]
    elements_text: str          # Pre-formatted for LLM prompt
    screenshot_b64: str | None  # Base64 PNG (optional, for vision mode)
    scroll_position: dict = field(default_factory=dict)
    visible_text: str = ""      # Key text content on screen
    error_message: str | None = None  # Any page error

    @property
    def element_count(self) -> int:
        return len(self.elements)

    @property
    def token_estimate(self) -> int:
        """Rough estimate of how many LLM tokens this state consumes."""
        text_len = len(self.elements_text) + len(self.visible_text)
        return text_len // 4  # ~4 chars per token on average

    def get_element_by_ref(self, ref_id: str) -> ElementRef | None:
        """Look up an element by its reference ID."""
        for el in self.elements:
            if el.ref_id == ref_id:
                return el
        return None
