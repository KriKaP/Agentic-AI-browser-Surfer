"""
Retry logic, exponential backoff, and circuit breaker patterns.
"""

import asyncio
import random
import structlog
from config.settings import settings

logger = structlog.get_logger()


class RetryHandler:
    """Manages retry logic with exponential backoff and jitter."""

    def __init__(
        self,
        max_retries: int | None = None,
        max_consecutive_failures: int | None = None,
    ):
        self.max_retries = max_retries or settings.max_retries_per_action
        self.max_consecutive_failures = max_consecutive_failures or settings.max_consecutive_failures
        self._attempt_counts: dict[str, int] = {}

    def should_retry(self, action_key: str) -> bool:
        """Check if an action should be retried."""
        count = self._attempt_counts.get(action_key, 0)
        return count < self.max_retries

    def record_attempt(self, action_key: str) -> int:
        """Record an attempt and return the current count."""
        self._attempt_counts[action_key] = self._attempt_counts.get(action_key, 0) + 1
        return self._attempt_counts[action_key]

    def reset(self, action_key: str) -> None:
        """Reset retry count for an action."""
        self._attempt_counts.pop(action_key, None)

    def should_escalate(self, consecutive_failures: int) -> bool:
        """Check if the agent should escalate to a human."""
        return consecutive_failures >= self.max_consecutive_failures

    async def backoff(self, attempt: int) -> None:
        """Wait with exponential backoff + jitter."""
        base_delay = 0.5 * (2 ** min(attempt, 5))  # Cap at ~16s
        jitter = random.uniform(0, base_delay * 0.5)
        delay = base_delay + jitter
        logger.info("retry.backoff", attempt=attempt, delay_s=round(delay, 2))
        await asyncio.sleep(delay)


class CircuitBreaker:
    """
    Trips if a specific action/element fails too many times.
    Prevents the agent from burning tokens in an infinite loop.
    """

    def __init__(self, threshold: int = 5, reset_after: int = 30):
        self.threshold = threshold
        self.reset_after = reset_after  # seconds
        self._failure_counts: dict[str, int] = {}
        self._tripped_at: dict[str, float] = {}

    def record_failure(self, key: str) -> None:
        """Record a failure for a given key (e.g., selector or action)."""
        self._failure_counts[key] = self._failure_counts.get(key, 0) + 1
        if self.is_tripped(key):
            import time
            self._tripped_at[key] = time.time()
            logger.warning("circuit_breaker.tripped", key=key, failures=self._failure_counts[key])

    def record_success(self, key: str) -> None:
        """Reset failure count on success."""
        self._failure_counts.pop(key, None)
        self._tripped_at.pop(key, None)

    def is_tripped(self, key: str) -> bool:
        """Check if the circuit breaker has tripped for this key."""
        count = self._failure_counts.get(key, 0)
        if count < self.threshold:
            return False

        # Auto-reset after timeout
        import time
        tripped_time = self._tripped_at.get(key, 0)
        if tripped_time and (time.time() - tripped_time) > self.reset_after:
            self.reset(key)
            return False

        return True

    def reset(self, key: str) -> None:
        """Manually reset a tripped breaker."""
        self._failure_counts.pop(key, None)
        self._tripped_at.pop(key, None)
