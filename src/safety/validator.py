"""
Action validator — pre/post-action safety checks.
"""

from urllib.parse import urlparse
import structlog

logger = structlog.get_logger()


class ActionValidator:
    """Validates actions before execution to enforce safety constraints."""

    # Domains that should never be navigated to
    BLOCKED_DOMAINS = {
        "malware.com", "phishing.site",
    }

    # Input fields that require explicit user confirmation
    SENSITIVE_FIELD_KEYWORDS = {
        "password", "ssn", "social_security", "credit_card",
        "card_number", "cvv", "cvc", "expiry", "bank_account",
        "routing_number", "pin",
    }

    def __init__(self, allowed_domains: list[str] | None = None):
        self.allowed_domains = allowed_domains

    def validate_navigation(self, url: str) -> tuple[bool, str]:
        """Check if navigation to a URL is allowed."""
        try:
            parsed = urlparse(url)
        except Exception:
            return False, f"Invalid URL: {url}"

        hostname = parsed.hostname or ""

        if hostname in self.BLOCKED_DOMAINS:
            return False, f"Blocked domain: {hostname}"

        if self.allowed_domains and hostname not in self.allowed_domains:
            return False, f"Domain '{hostname}' not in allowed list: {self.allowed_domains}"

        if parsed.scheme not in ("http", "https", ""):
            return False, f"Blocked URL scheme: {parsed.scheme}"

        return True, "OK"

    def validate_input(self, field_name: str, value: str) -> tuple[bool, str]:
        """Check if typing into a field is safe."""
        field_lower = field_name.lower()
        for keyword in self.SENSITIVE_FIELD_KEYWORDS:
            if keyword in field_lower:
                logger.warning(
                    "validator.sensitive_field",
                    field=field_name, keyword=keyword,
                )
                return False, f"Sensitive field detected: '{field_name}' matches '{keyword}'. Requires explicit user approval."

        return True, "OK"

    def validate_action(self, action_name: str, args: dict) -> tuple[bool, str]:
        """General action validation router."""
        if action_name == "navigate":
            return self.validate_navigation(args.get("url", ""))
        if action_name == "type_text":
            return self.validate_input(
                args.get("field_name", args.get("ref_id", "")),
                args.get("text", ""),
            )
        return True, "OK"
