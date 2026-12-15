"""
Agent memory — tracks the session across pages and actions.
Implements a sliding window to stay within LLM context limits.
"""

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class AgentMemory:
    """Persistent session memory for the agent."""
    task: str
    action_history: list[str] = field(default_factory=list)
    visited_urls: list[str] = field(default_factory=list)
    extracted_data: dict = field(default_factory=dict)
    error_log: list[str] = field(default_factory=list)
    start_time: str = field(default_factory=lambda: datetime.now().isoformat())
    max_history_length: int = 25

    def add_action(self, action_summary: str) -> None:
        """Record an action. Slides the window if history is too long."""
        self.action_history.append(action_summary)
        if len(self.action_history) > self.max_history_length:
            self.action_history = self.action_history[-self.max_history_length:]

    def add_url(self, url: str) -> None:
        """Track a visited URL (dedup consecutive same-URL)."""
        if not self.visited_urls or self.visited_urls[-1] != url:
            self.visited_urls.append(url)

    def add_error(self, error: str) -> None:
        """Record an error."""
        self.error_log.append(error)

    def store_data(self, key: str, value) -> None:
        """Store extracted data."""
        self.extracted_data[key] = value

    @property
    def step_count(self) -> int:
        return len(self.action_history)

    def get_summary(self) -> str:
        """Compact summary for debugging."""
        return (
            f"Task: {self.task}\n"
            f"Steps: {self.step_count}\n"
            f"Pages visited: {len(self.visited_urls)}\n"
            f"Errors: {len(self.error_log)}\n"
            f"Started: {self.start_time}\n"
        )
