"""
Agent Controller — the heart of the system.

Implements the core Perceive → Reason → Act loop:
  1. PERCEIVE: Extract interactive elements + page text via DOM parser
  2. REASON:  Send state to LLM, get a tool call back
  3. ACT:     Execute the action via Playwright
  4. EVALUATE: Check if done, failed, or needs another iteration
"""

import json
import structlog
from playwright.async_api import Page

from src.perception.dom_parser import DOMParser
from src.perception.screenshot import ScreenshotCapturer
from src.perception.state import PageState
from src.execution.actions import ActionExecutor, ActionResult
from src.reasoning.llm_client import LLMResponse, RateLimitError, create_llm_client
from src.reasoning.prompts import SYSTEM_PROMPT, build_user_message
from src.reasoning.tools import get_tools_for_gemini, get_tools_for_ollama
from src.safety.validator import ActionValidator
from src.safety.retry import RetryHandler, CircuitBreaker
from src.safety.escalation import EscalationHandler, EscalationRequest
from src.agent.memory import AgentMemory
from config.settings import settings

logger = structlog.get_logger()


class AgentController:
    """
    The main agent loop. Given a task in natural language and a Playwright page,
    it autonomously navigates, interacts, and completes the task.
    """

    # Use vision screenshots after this many consecutive failures
    VISION_FALLBACK_AFTER = 3

    def __init__(
        self,
        page: Page,
        llm_provider: str = "",
        allowed_domains: list[str] | None = None,
    ):
        self.page = page
        self.llm = create_llm_client(llm_provider)
        self.actions = ActionExecutor(page)
        # Smaller local models need shorter prompts — reduce max elements
        provider = llm_provider or settings.llm_provider
        max_elements = 50 if provider == "ollama" else 120
        self.dom_parser = DOMParser(page, max_elements=max_elements)
        self.screenshotter = ScreenshotCapturer(page)
        self.validator = ActionValidator(allowed_domains=allowed_domains)
        self.retry_handler = RetryHandler()
        self.circuit_breaker = CircuitBreaker()
        self.escalation = EscalationHandler()
        self.memory: AgentMemory | None = None
        self.tools = get_tools_for_gemini()  # Same dict format works for both providers
        self.consecutive_failures = 0

    async def run(self, task: str, start_url: str | None = None) -> dict:
        """
        Execute a task autonomously.

        Args:
            task: Natural language description of the task.
            start_url: Optional URL to navigate to first.

        Returns:
            dict with keys: status, result, steps, errors
        """
        self.memory = AgentMemory(task=task)
        self.consecutive_failures = 0
        max_steps = settings.max_steps

        logger.info("agent.start", task=task, max_steps=max_steps)
        self._print_banner(task)

        # Navigate to start URL if provided
        if start_url:
            result = await self.actions.navigate(start_url)
            if not result.success:
                return {
                    "status": "failed",
                    "result": f"Could not navigate to start URL: {result.message}",
                    "steps": 0,
                    "errors": [result.message],
                }
            self.memory.add_action(f"Navigated to {start_url}")
            self.memory.add_url(start_url)
            await self.page.wait_for_timeout(1000)

        # ── Main Agent Loop ──────────────────────────────────────
        last_actions: list[str] = []  # Track recent action signatures for loop detection

        for step in range(max_steps):
            logger.info("agent.step", step=step + 1, url=self.page.url)

            try:
                # 1. PERCEIVE
                page_state = await self._perceive()
                self.memory.add_url(page_state.url)

                # 1.3 AUTO-RECOVERY: detect blocked search engine pages
                current_url = self.page.url
                is_blocked = (
                    "google.com/sorry" in current_url
                    or "google.com/recaptcha" in current_url
                    or "duckduckgo.com/static-pages/418" in current_url
                )
                if is_blocked:
                    logger.warning("agent.search_blocked", url=current_url)
                    print(f"  🔄  Search engine blocked us — switching to Bing")
                    self.memory.add_action("🔄 Search engine blocked — switching to Bing")
                    await self.actions.navigate("https://www.bing.com")
                    await self.page.wait_for_timeout(1000)
                    page_state = await self._perceive()
                    self.memory.add_url(page_state.url)

                # 1.5 LOOP DETECTION — if same action repeated 3+ times, auto-complete
                if len(last_actions) >= 3 and len(set(last_actions[-3:])) == 1:
                    logger.warning("agent.loop_detected", repeated_action=last_actions[-1])
                    print(f"  ⚠️  Loop detected (repeated: {last_actions[-1]}) — auto-completing with page content")
                    result_text = f"Information from {page_state.url}:\n\n{page_state.visible_text[:2000]}"
                    # Include any previously extracted data
                    if self.memory.extracted_data:
                        for key, val in self.memory.extracted_data.items():
                            result_text += f"\n\n{key}: {val[:1000]}"
                    self._print_done(result_text[:500], step + 1)
                    return {
                        "status": "success",
                        "result": result_text,
                        "extracted_data": self.memory.extracted_data or None,
                        "steps": step + 1,
                        "errors": self.memory.error_log,
                    }

                # 2. REASON
                llm_response = await self._reason(task, page_state)
                self._print_action(step + 1, llm_response)

                # Track action signature for loop detection
                action_sig = f"{llm_response.tool_name}({json.dumps(llm_response.tool_args, sort_keys=True)})"
                last_actions.append(action_sig)
                if len(last_actions) > 5:
                    last_actions = last_actions[-5:]

                # 3. Handle terminal actions
                if llm_response.tool_name == "done":
                    result_text = llm_response.tool_args.get("result", "Task completed")

                    # Guard: reject premature "done" calls — the LLM hasn't done
                    # any real work yet (common with small models like Mistral 7B
                    # that describe plans instead of acting)
                    has_real_data = bool(self.memory.extracted_data)
                    is_too_early = step < 2 and not has_real_data
                    looks_like_plan = any(phrase in result_text.lower() for phrase in [
                        "i will", "i would", "let me", "here's how", "here is how",
                        "step 1", "first,", "then,", "my plan",
                    ])

                    if is_too_early or looks_like_plan:
                        logger.warning("agent.premature_done_blocked", step=step+1)
                        print(f"  ⚠️  Blocked premature 'done' — LLM must actually perform actions first")
                        self.memory.add_action("⚠️ Blocked premature 'done' call — need to actually browse first")
                        self.memory.add_error("LLM tried to call done without performing actions")
                        self.consecutive_failures += 1
                        continue

                    # Append any extracted data to the result
                    if self.memory.extracted_data:
                        result_text += "\n\nExtracted Data:\n"
                        for key, val in self.memory.extracted_data.items():
                            result_text += f"{val[:1500]}\n"
                    self.memory.add_action(f"✅ DONE: {result_text[:200]}")
                    self._print_done(result_text, step + 1)
                    return {
                        "status": "success",
                        "result": result_text,
                        "extracted_data": self.memory.extracted_data or llm_response.tool_args.get("extracted_data"),
                        "steps": step + 1,
                        "errors": self.memory.error_log,
                    }

                if llm_response.tool_name == "fail":
                    reason = llm_response.tool_args.get("reason", "Unknown failure")
                    self.memory.add_action(f"❌ FAIL: {reason}")
                    self._print_fail(reason, step + 1)
                    return {
                        "status": "failed",
                        "result": reason,
                        "steps": step + 1,
                        "errors": self.memory.error_log,
                    }

                # 4. VALIDATE
                is_valid, validation_msg = self._validate_action(
                    llm_response.tool_name, llm_response.tool_args, page_state
                )
                if not is_valid:
                    self.memory.add_action(f"⚠️ Blocked: {validation_msg}")
                    self.memory.add_error(validation_msg)
                    self.consecutive_failures += 1
                    continue

                # 5. ACT
                action_result = await self._execute_action(
                    llm_response.tool_name, llm_response.tool_args, page_state
                )

                # 5.2 AUTO-SUBMIT: if we just typed into a search box, auto-press Enter
                # Small models often forget to press Enter after typing a search query
                if llm_response.tool_name == "type_text" and action_result.success:
                    ref_id = llm_response.tool_args.get("ref_id", "")
                    element = page_state.get_element_by_ref(ref_id) if ref_id else None
                    should_auto_submit = False

                    if element:
                        # Check by role
                        if element.role in ("searchbox", "search"):
                            should_auto_submit = True
                        # Check by element name/placeholder for search-related keywords
                        search_hints = ("search", "query", "q", "buscar", "recherche")
                        el_name_lower = (element.name or "").lower()
                        el_placeholder_lower = (element.placeholder or "").lower()
                        if any(h in el_name_lower for h in search_hints):
                            should_auto_submit = True
                        if any(h in el_placeholder_lower for h in search_hints):
                            should_auto_submit = True
                        # Check if we're on a search engine homepage
                        search_engines = ("duckduckgo.com", "google.com", "bing.com", "search.yahoo.com")
                        current_url = self.page.url.lower()
                        if any(se in current_url for se in search_engines) and element.role == "textbox":
                            should_auto_submit = True

                    if should_auto_submit:
                        logger.info("agent.auto_submit_search", ref_id=ref_id)
                        print(f"          🔍 Auto-pressing Enter to submit search")
                        await self.page.keyboard.press("Enter")
                        await self.page.wait_for_timeout(2000)  # Wait for results to load

                # 5.5 If extract_text succeeded, store the text and include it in history
                if llm_response.tool_name == "extract_text" and action_result.success:
                    extracted = action_result.data.get("text", "")
                    if extracted:
                        short_text = extracted[:500]
                        self.memory.store_data(f"extract_{step}", extracted)
                        self.memory.add_action(f"✅ extract_text: Got text: {short_text}")
                        print(f"          📄 Extracted {len(extracted)} chars")
                    else:
                        self.memory.add_action(str(action_result))
                else:
                    self.memory.add_action(str(action_result))

                # 6. EVALUATE
                if action_result.success:
                    self.consecutive_failures = 0
                    self.circuit_breaker.record_success(llm_response.tool_name)
                else:
                    self.consecutive_failures += 1
                    self.circuit_breaker.record_failure(llm_response.tool_name)
                    self.memory.add_error(action_result.message)

                    if self.retry_handler.should_escalate(self.consecutive_failures):
                        esc_result = await self._handle_escalation(task)
                        return esc_result

                # Brief pause for page to settle
                await self.page.wait_for_timeout(500)

            except RateLimitError as e:
                # Rate limit — stop immediately, don't waste steps
                retry_after = int(e.retry_after)
                logger.warning("agent.rate_limited", retry_after=retry_after)
                print(f"\n  🚫 API rate limit reached. Please wait ~{retry_after}s and try again.")
                if settings.llm_provider == "gemini":
                    print(f"     Your free Gemini quota has been exhausted for this minute/day.")
                    print(f"     Tip: check usage at https://ai.dev/rate-limit")
                else:
                    print(f"     The LLM provider returned a rate limit error.")
                return {
                    "status": "rate_limited",
                    "result": f"Rate limited — retry after {retry_after}s. {e}",
                    "steps": step + 1,
                    "errors": self.memory.error_log,
                }

            except Exception as e:
                error_msg = f"Step {step+1} error: {type(e).__name__}: {e}"
                logger.error("agent.step_error", error=error_msg)
                self.memory.add_error(error_msg)
                self.consecutive_failures += 1

                if self.consecutive_failures >= settings.max_consecutive_failures:
                    return {
                        "status": "error",
                        "result": f"Too many errors: {error_msg}",
                        "steps": step + 1,
                        "errors": self.memory.error_log,
                    }

        # Max steps exceeded
        self._print_timeout(max_steps)
        return {
            "status": "timeout",
            "result": f"Exceeded maximum {max_steps} steps",
            "steps": max_steps,
            "errors": self.memory.error_log,
        }

    # ── Private Methods ─────────────────────────────────────────

    async def _perceive(self) -> PageState:
        """Build a complete snapshot of the current page state."""
        # Extract interactive elements — gracefully handle failures
        try:
            elements = await self.dom_parser.extract_elements()
            elements_text = self.dom_parser.format_for_llm(elements)
        except Exception as e:
            logger.warning("agent.perceive_elements_failed", error=str(e))
            elements = []
            elements_text = "(Element extraction failed — using page text only)"

        # Local models need shorter prompts
        max_text = 1500 if settings.llm_provider == "ollama" else 2500
        visible_text = await self.dom_parser.get_page_text(max_chars=max_text)

        # Only capture screenshot if agent is struggling (saves time)
        screenshot = None
        if self.consecutive_failures >= self.VISION_FALLBACK_AFTER:
            screenshot = await self.screenshotter.capture_viewport()

        scroll_pos = await self.page.evaluate("""
            () => ({
                x: window.scrollX,
                y: window.scrollY,
                maxX: document.body.scrollWidth,
                maxY: document.body.scrollHeight
            })
        """)

        return PageState(
            url=self.page.url,
            title=await self.page.title(),
            elements=elements,
            elements_text=elements_text,
            screenshot_b64=screenshot,
            scroll_position=scroll_pos,
            visible_text=visible_text,
        )

    async def _reason(self, task: str, page_state: PageState) -> LLMResponse:
        """Send page state to LLM and get a tool call back."""
        user_msg = build_user_message(
            task=task,
            page_url=page_state.url,
            page_title=page_state.title,
            elements_text=page_state.elements_text,
            visible_text=page_state.visible_text,
            action_history=self.memory.action_history if self.memory else [],
            scroll_info=page_state.scroll_position,
        )

        return await self.llm.reason(
            system_prompt=SYSTEM_PROMPT,
            user_message=user_msg,
            tools=self.tools,
        )

    def _validate_action(
        self, action_name: str, args: dict, page_state: PageState
    ) -> tuple[bool, str]:
        """Run safety checks before executing an action."""
        # Check circuit breaker
        if self.circuit_breaker.is_tripped(action_name):
            return False, f"Circuit breaker tripped for '{action_name}' — too many failures"

        # Run action-specific validation
        return self.validator.validate_action(action_name, args)

    async def _execute_action(
        self, action_name: str, args: dict, page_state: PageState
    ) -> ActionResult:
        """Resolve references and execute the action."""
        resolved_args = dict(args)

        # Resolve @eN reference IDs to Playwright selectors
        if "ref_id" in resolved_args:
            ref_id = resolved_args.pop("ref_id")
            element = page_state.get_element_by_ref(ref_id)
            if not element:
                return ActionResult(
                    success=False,
                    action=action_name,
                    message=f"Element '{ref_id}' not found on page. Available: {[e.ref_id for e in page_state.elements[:10]]}",
                )
            resolved_args["selector"] = element.selector

        # Get the action method
        action_method = getattr(self.actions, action_name, None)
        if not action_method:
            return ActionResult(
                success=False,
                action=action_name,
                message=f"Unknown action: {action_name}",
            )

        # Execute
        return await action_method(**resolved_args)

    async def _handle_escalation(self, task: str) -> dict:
        """Handle escalation when the agent is stuck."""
        screenshot = await self.screenshotter.capture_viewport()

        request = EscalationRequest(
            reason=f"Agent failed {self.consecutive_failures} consecutive times",
            task=task,
            current_url=self.page.url,
            steps_taken=self.memory.step_count if self.memory else 0,
            last_actions=self.memory.action_history[-5:] if self.memory else [],
            screenshot_b64=screenshot,
        )

        await self.escalation.escalate(request)

        return {
            "status": "escalated",
            "result": f"Escalated: {request.reason}",
            "steps": self.memory.step_count if self.memory else 0,
            "errors": self.memory.error_log if self.memory else [],
        }

    # ── Console Output ──────────────────────────────────────────

    def _print_banner(self, task: str) -> None:
        print("\n" + "=" * 60)
        print("🤖 AI Browser Agent")
        print("=" * 60)
        print(f"📋 Task: {task}")
        print(f"🧠 LLM:  {settings.llm_provider}")
        print(f"🔄 Max steps: {settings.max_steps}")
        print("-" * 60)

    def _print_action(self, step: int, response: LLMResponse) -> None:
        args_str = json.dumps(response.tool_args, ensure_ascii=False)
        if len(args_str) > 80:
            args_str = args_str[:80] + "..."
        print(f"  Step {step:>2}: {response.tool_name}({args_str})")
        if response.reasoning:
            reasoning_short = response.reasoning[:120].replace("\n", " ")
            print(f"          💭 {reasoning_short}")

    def _print_done(self, result: str, steps: int) -> None:
        print("-" * 60)
        print(f"✅ Task completed in {steps} steps!")
        print(f"   Result: {result}")
        print("=" * 60 + "\n")

    def _print_fail(self, reason: str, steps: int) -> None:
        print("-" * 60)
        print(f"❌ Task failed after {steps} steps")
        print(f"   Reason: {reason}")
        print("=" * 60 + "\n")

    def _print_timeout(self, max_steps: int) -> None:
        print("-" * 60)
        print(f"⏰ Timeout: exceeded {max_steps} steps")
        print("=" * 60 + "\n")
