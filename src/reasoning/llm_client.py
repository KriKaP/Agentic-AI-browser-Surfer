"""
LLM client — supports free providers:
  1. Google Gemini (free tier, default) — using the new google-genai SDK
  2. Ollama (local, 100% free)

Handles function/tool calling, response parsing, and rate-limit retries.
"""

import json
import re
import asyncio
import time
import structlog
from config.settings import settings

logger = structlog.get_logger()


# ── Custom exception for rate limits ────────────────────────────

class RateLimitError(Exception):
    """Raised when the LLM API returns a 429 rate limit error."""
    def __init__(self, message: str, retry_after: float = 60.0):
        super().__init__(message)
        self.retry_after = retry_after


# ── Parsed response ─────────────────────────────────────────────

class LLMResponse:
    """Parsed LLM response containing a tool call."""
    def __init__(self, tool_name: str, tool_args: dict, reasoning: str = ""):
        self.tool_name = tool_name
        self.tool_args = tool_args
        self.reasoning = reasoning

    def __repr__(self):
        return f"LLMResponse(tool={self.tool_name}, args={self.tool_args})"


# ── Google Gemini Client (new google-genai SDK) ─────────────────

class GeminiClient:
    """Google Gemini client using the NEW google-genai SDK (free tier)."""

    # Retry config for rate limits
    MAX_RATE_LIMIT_RETRIES = 3
    DEFAULT_RETRY_DELAY = 50.0  # seconds

    def __init__(self, api_key: str = "", model: str = ""):
        self.api_key = api_key or settings.gemini_api_key
        self.model = model or settings.gemini_model

        from google import genai
        self._client = genai.Client(api_key=self.api_key)
        self._genai_types = None

    def _get_types(self):
        """Lazy-load google.genai.types."""
        if self._genai_types is None:
            from google.genai import types
            self._genai_types = types
        return self._genai_types

    def _build_tools(self, tools: list[dict]):
        """Convert our tool definitions to google-genai format."""
        types = self._get_types()

        func_declarations = []
        for tool_def in tools:
            params = tool_def.get("parameters", {})
            properties = params.get("properties", {})
            required = params.get("required", [])

            # Build property schemas
            genai_props = {}
            for prop_name, prop_def in properties.items():
                schema_kwargs = {}

                # Map JSON type to genai Type
                json_type = prop_def.get("type", "string").upper()
                type_map = {
                    "STRING": "STRING",
                    "INTEGER": "INTEGER",
                    "NUMBER": "NUMBER",
                    "BOOLEAN": "BOOLEAN",
                    "OBJECT": "OBJECT",
                    "ARRAY": "ARRAY",
                }
                schema_kwargs["type"] = type_map.get(json_type, "STRING")

                if "description" in prop_def:
                    schema_kwargs["description"] = prop_def["description"]
                if "enum" in prop_def:
                    schema_kwargs["enum"] = prop_def["enum"]

                genai_props[prop_name] = types.Schema(**schema_kwargs)

            # Build function declaration
            func_decl_kwargs = {
                "name": tool_def["name"],
                "description": tool_def.get("description", ""),
            }
            if genai_props:
                func_decl_kwargs["parameters"] = types.Schema(
                    type="OBJECT",
                    properties=genai_props,
                    required=required if required else None,
                )

            func_declarations.append(types.FunctionDeclaration(**func_decl_kwargs))

        return [types.Tool(function_declarations=func_declarations)]

    async def reason(
        self,
        system_prompt: str,
        user_message: str,
        tools: list[dict],
    ) -> LLMResponse:
        """
        Send page state to Gemini and get a tool call back.
        Automatically retries on 429 rate limit errors with the delay
        specified by the API.
        """
        types = self._get_types()
        genai_tools = self._build_tools(tools)

        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=genai_tools,
            temperature=0.1,
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="ANY")
            ),
        )

        last_error = None
        for attempt in range(self.MAX_RATE_LIMIT_RETRIES + 1):
            try:
                # Run the synchronous SDK call in a thread executor
                loop = asyncio.get_event_loop()
                response = await loop.run_in_executor(
                    None,
                    lambda: self._client.models.generate_content(
                        model=self.model,
                        contents=user_message,
                        config=config,
                    ),
                )
                return self._parse_response(response)

            except Exception as e:
                error_str = str(e)

                # Check if this is a rate limit error (429)
                if "429" in error_str or "ResourceExhausted" in error_str or "quota" in error_str.lower():
                    # If limit is literally 0, don't bother retrying — quota is gone
                    if "limit: 0" in error_str or "'limit': 0" in error_str:
                        print("\n  🚫 Your Gemini API quota is completely exhausted (limit: 0).")
                        print("     → Generate a NEW API key at: https://aistudio.google.com/apikey")
                        print("     → Or switch to Ollama (free, local): set LLM_PROVIDER=ollama in .env")
                        raise RateLimitError(
                            f"Gemini quota is 0 — need a new API key or use Ollama. Error: {e}",
                            retry_after=0,
                        ) from e

                    retry_delay = self._extract_retry_delay(error_str)
                    last_error = e

                    if attempt < self.MAX_RATE_LIMIT_RETRIES:
                        print(f"\n  ⏳ Rate limited — waiting {retry_delay:.0f}s before retry "
                              f"(attempt {attempt + 1}/{self.MAX_RATE_LIMIT_RETRIES})...")
                        logger.warning(
                            "llm.rate_limited",
                            attempt=attempt + 1,
                            retry_delay=retry_delay,
                        )
                        await asyncio.sleep(retry_delay)
                        continue
                    else:
                        # Exhausted retries — raise so the controller can handle it
                        raise RateLimitError(
                            f"Rate limited after {self.MAX_RATE_LIMIT_RETRIES} retries: {e}",
                            retry_after=retry_delay,
                        ) from e
                else:
                    # Non-rate-limit error — raise immediately
                    raise

        # Should not reach here, but just in case
        raise RateLimitError(
            f"Rate limited after all retries: {last_error}",
            retry_after=self.DEFAULT_RETRY_DELAY,
        )

    def _extract_retry_delay(self, error_str: str) -> float:
        """Extract the retry delay from a 429 error message."""
        # Look for patterns like "retry in 47.288429287s" or "seconds: 47"
        match = re.search(r'retry in ([\d.]+)s', error_str)
        if match:
            return float(match.group(1)) + 2.0  # Add 2s buffer

        match = re.search(r'seconds:\s*(\d+)', error_str)
        if match:
            return float(match.group(1)) + 2.0

        return self.DEFAULT_RETRY_DELAY

    def _parse_response(self, response) -> LLMResponse:
        """Extract tool call from Gemini response."""
        candidate = response.candidates[0]

        # Check for function calls in the response parts
        for part in candidate.content.parts:
            if hasattr(part, 'function_call') and part.function_call:
                fc = part.function_call
                # Convert args to regular dict
                args = dict(fc.args) if fc.args else {}

                # Get any text reasoning from other parts
                reasoning = ""
                for p in candidate.content.parts:
                    if hasattr(p, 'text') and p.text:
                        reasoning = p.text
                        break

                logger.info("llm.function_call", tool=fc.name, args=args)
                return LLMResponse(
                    tool_name=fc.name,
                    tool_args=args,
                    reasoning=reasoning,
                )

        # No function call found — try to parse from text
        text = ""
        for part in candidate.content.parts:
            if hasattr(part, 'text') and part.text:
                text += part.text

        if text:
            logger.warning("llm.no_function_call", text=text[:200])
            return self._parse_text_fallback(text)

        # Absolute fallback
        return LLMResponse(
            tool_name="fail",
            tool_args={"reason": "LLM did not produce a valid action"},
            reasoning="No function call in response",
        )

    def _parse_text_fallback(self, text: str) -> LLMResponse:
        """Attempt to parse a tool call from plain text when function calling fails."""
        text_lower = text.lower()

        if any(phrase in text_lower for phrase in ["task is complete", "task has been completed", "successfully completed"]):
            return LLMResponse(tool_name="done", tool_args={"result": text[:500]})

        if any(phrase in text_lower for phrase in ["cannot complete", "unable to", "not possible", "captcha"]):
            return LLMResponse(tool_name="fail", tool_args={"reason": text[:500]})

        json_match = re.search(r'\{[^{}]*"name"\s*:\s*"(\w+)"[^{}]*\}', text)
        if json_match:
            try:
                data = json.loads(json_match.group(0))
                return LLMResponse(
                    tool_name=data.get("name", "wait"),
                    tool_args={k: v for k, v in data.items() if k != "name"},
                )
            except json.JSONDecodeError:
                pass

        return LLMResponse(
            tool_name="wait",
            tool_args={"ms": 1000},
            reasoning=f"Could not parse action from text, waiting. LLM said: {text[:200]}",
        )


# ── Ollama Client (local) ──────────────────────────────────────

class OllamaClient:
    """
    Ollama client for local LLM inference.

    Uses httpx to call the Ollama REST API directly (more reliable
    than the ollama Python package, which has breaking changes between versions).
    """

    # If tool calling fails, we retry with a structured prompt
    MAX_TOOL_CALL_RETRIES = 2

    def __init__(self, model: str = "", base_url: str = ""):
        self.model = model or settings.ollama_model
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")

    async def reason(
        self,
        system_prompt: str,
        user_message: str,
        tools: list[dict],
    ) -> LLMResponse:
        """Send page state to Ollama and get a tool call back."""
        import httpx

        # Build the request payload
        ollama_tools = [{"type": "function", "function": t} for t in tools]

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "tools": ollama_tools,
            "stream": False,
            "options": {
                "temperature": 0.1,
                "num_predict": 512,
            },
        }

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                response = await client.post(
                    f"{self.base_url}/api/chat",
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()

        except httpx.ConnectError:
            print("\n  ❌ Cannot connect to Ollama!")
            print(f"     Make sure Ollama is running: open the Ollama app or run 'ollama serve'")
            print(f"     Expected at: {self.base_url}")
            raise RuntimeError(f"Cannot connect to Ollama at {self.base_url}. Is it running?")

        except httpx.HTTPStatusError as e:
            error_text = e.response.text if e.response else str(e)
            if "not found" in error_text.lower() or "404" in str(e.response.status_code):
                print(f"\n  ❌ Model '{self.model}' not found in Ollama!")
                print(f"     Pull it first: ollama pull {self.model}")
                raise RuntimeError(f"Model '{self.model}' not found. Run: ollama pull {self.model}")
            raise

        result = self._parse_response(data)

        # If the model didn't produce a tool call, retry with a more explicit prompt
        if result.tool_name == "wait" and result.reasoning and "Unparseable" in result.reasoning:
            logger.warning("ollama.no_tool_call_retry", model=self.model)
            result = await self._retry_with_structured_prompt(
                system_prompt, user_message, tools
            )

        return result

    async def _retry_with_structured_prompt(
        self,
        system_prompt: str,
        user_message: str,
        tools: list[dict],
    ) -> LLMResponse:
        """
        Retry without tool calling but with explicit JSON instructions.
        Some smaller models don't support native tool calling well.
        """
        import httpx

        # Build a list of available tool names and their params for the prompt
        tool_descriptions = []
        for t in tools:
            params = t.get("parameters", {}).get("properties", {})
            param_str = ", ".join(
                f'"{k}": "<{v.get("description", k)}>"'
                for k, v in params.items()
            )
            tool_descriptions.append(
                f'  - {t["name"]}: {t.get("description", "")} '
                f'→ {{"name": "{t["name"]}", {param_str}}}'
            )
        tools_text = "\n".join(tool_descriptions)

        structured_prompt = f"""{user_message}

## CRITICAL INSTRUCTIONS — READ CAREFULLY

You MUST respond with ONLY a single valid JSON object. NO explanations. NO plans. NO markdown. NO descriptions of what you "would" do.

You are performing ONE action at a time. Pick the NEXT single action to take RIGHT NOW.

Available actions:
{tools_text}

Response format — output ONLY this, nothing else:
{{"name": "<tool_name>", "ref_id": "<element_ref>", ...params}}

Examples:
- To type a search query: {{"name": "type_text", "ref_id": "@e3", "text": "search query"}}
- To click a button: {{"name": "click", "ref_id": "@e5"}}
- To press Enter: {{"name": "press_key", "key": "Enter"}}
- To navigate: {{"name": "navigate", "url": "https://example.com"}}

RULES:
- Do NOT call "done" unless you have ALREADY gathered the information the user asked for.
- Do NOT describe what you plan to do — just DO the next single action.
- If you're on a search page, type the query and press Enter first.
- If you see the information on the page, use extract_text to get it, THEN call done.

JSON response:"""

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": structured_prompt},
            ],
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.0,
                "num_predict": 256,
            },
        }

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                response = await client.post(
                    f"{self.base_url}/api/chat",
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()
        except Exception as e:
            logger.error("ollama.structured_retry_failed", error=str(e))
            return LLMResponse(
                tool_name="wait",
                tool_args={"ms": 2000},
                reasoning=f"Structured retry failed: {e}",
            )

        message = data.get("message", {})
        text = message.get("content", "")

        if text:
            return self._parse_json_text(text)

        return LLMResponse(
            tool_name="wait",
            tool_args={"ms": 2000},
            reasoning="No content in structured retry response",
        )

    def _parse_response(self, data: dict) -> LLMResponse:
        """Extract tool call from Ollama API response."""
        message = data.get("message", {})
        tool_calls = message.get("tool_calls", [])

        if tool_calls:
            tc = tool_calls[0]
            fn = tc.get("function", {})
            tool_name = fn.get("name", "wait")
            tool_args = fn.get("arguments", {})

            # Some models return arguments as a JSON string
            if isinstance(tool_args, str):
                try:
                    tool_args = json.loads(tool_args)
                except json.JSONDecodeError:
                    tool_args = {}

            logger.info("ollama.tool_call", tool=tool_name, args=tool_args)
            return LLMResponse(
                tool_name=tool_name,
                tool_args=tool_args,
                reasoning=message.get("content", ""),
            )

        # No native tool call — try to parse from text content
        text = message.get("content", "")
        if text:
            return self._parse_json_text(text)

        return LLMResponse(
            tool_name="fail",
            tool_args={"reason": "Ollama did not produce a valid action"},
        )

    def _parse_json_text(self, text: str) -> LLMResponse:
        """Parse a tool call from text/JSON response."""
        text = text.strip()

        # Try direct JSON parse first
        try:
            data = json.loads(text)
            if isinstance(data, dict) and "name" in data:
                tool_name = data.pop("name")
                return LLMResponse(
                    tool_name=tool_name,
                    tool_args=data,
                )
        except json.JSONDecodeError:
            pass

        # Try to find JSON within the text
        json_match = re.search(r'\{[^{}]*"name"\s*:\s*"(\w+)"[^{}]*\}', text)
        if json_match:
            try:
                data = json.loads(json_match.group(0))
                tool_name = data.pop("name", "wait")
                return LLMResponse(
                    tool_name=tool_name,
                    tool_args=data,
                )
            except json.JSONDecodeError:
                pass

        # Check for common completion/failure phrases
        return self._parse_text_fallback(text)

    def _parse_text_fallback(self, text: str) -> LLMResponse:
        """Fallback text parser for Ollama responses."""
        text_lower = text.lower()

        # Guard against the model describing a plan instead of acting.
        # If the text contains planning language ("I will", "first", "then"),
        # it's describing steps, not reporting completion.
        is_planning = any(p in text_lower for p in [
            "i will", "i would", "let me", "first,", "then,", "step 1",
            "here's how", "here is how", "steps:", "my plan",
        ])

        if not is_planning:
            if any(p in text_lower for p in ["cannot", "unable", "impossible", "captcha"]):
                return LLMResponse(tool_name="fail", tool_args={"reason": text[:500]})

        # Never auto-complete from text — the model must explicitly call done via tool calling
        # or JSON. Plain text "completed" is too unreliable with small models.
        return LLMResponse(
            tool_name="wait",
            tool_args={"ms": 1000},
            reasoning=f"Unparseable response: {text[:200]}",
        )


# ── Factory ─────────────────────────────────────────────────────

def create_llm_client(provider: str = "") -> GeminiClient | OllamaClient:
    """Factory: create the right LLM client based on config."""
    provider = provider or settings.llm_provider

    if provider == "gemini":
        if not settings.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY not set. Get a free key at https://aistudio.google.com/apikey"
            )
        return GeminiClient()
    elif provider == "ollama":
        return OllamaClient()
    else:
        raise ValueError(f"Unknown LLM provider: {provider}. Use 'gemini' or 'ollama'.")
