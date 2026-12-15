"""
Human-in-the-loop escalation handler.
When the agent can't proceed, it escalates to a human.
"""

import structlog
from dataclasses import dataclass

logger = structlog.get_logger()


@dataclass
class EscalationRequest:
    """Data sent when the agent escalates to a human."""
    reason: str
    task: str
    current_url: str
    steps_taken: int
    last_actions: list[str]
    screenshot_b64: str | None = None


class EscalationHandler:
    """Handles escalation when the agent is stuck or encounters a barrier."""

    async def escalate(self, request: EscalationRequest) -> str:
        """
        Handle an escalation. In production, this could:
          - Send a Slack/Teams notification
          - Post to a webhook
          - Block and wait for human input via a queue/websocket

        For now, logs the escalation and returns ABORT.
        """
        logger.warning(
            "agent.escalation",
            reason=request.reason,
            task=request.task,
            url=request.current_url,
            steps=request.steps_taken,
        )

        print("\n" + "=" * 60)
        print("⚠️  AGENT ESCALATION — Human help needed")
        print("=" * 60)
        print(f"Task:   {request.task}")
        print(f"Reason: {request.reason}")
        print(f"URL:    {request.current_url}")
        print(f"Steps:  {request.steps_taken}")
        if request.last_actions:
            print("Last actions:")
            for a in request.last_actions[-5:]:
                print(f"  - {a}")
        print("=" * 60)

        return "ABORT"
