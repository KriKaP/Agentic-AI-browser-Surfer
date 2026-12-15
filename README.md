<div align="center">

<img src="assets/logo.png" width="110" alt="Agentic AI Browser Surfer Logo" />

# Agentic AI Browser Surfer

**Autonomous web-browsing agent powered by Playwright, DOM perception, and Google Gemini / local Ollama LLMs**  
Built around a guarded **Perceive -> Reason -> Validate -> Act -> Evaluate** control loop.

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org)
[![Playwright](https://img.shields.io/badge/Playwright-Chromium-2EAD33?style=flat-square&logo=playwright&logoColor=white)](https://playwright.dev/python/)
[![Gemini](https://img.shields.io/badge/LLM-Google%20Gemini%20%7C%20Ollama-4285F4?style=flat-square&logo=google&logoColor=white)](https://ai.google.dev/)
[![Pydantic](https://img.shields.io/badge/Config-Pydantic%20v2-E92063?style=flat-square)](https://docs.pydantic.dev/)

[Features](#key-capabilities) |
[Architecture](#agent-control-loop) |
[Available Tools](#browser-tool-catalog) |
[Safety Guardrails](#safety--resilience) |
[Configuration](#configuration) |
[Quick Start](#quick-start)

</div>

---

## Overview

**Agentic AI Browser Surfer** takes a plain-English goal (e.g., searching the web, navigating multi-step flows, filling forms, or extracting structured page data) and executes it autonomously inside a stealth-configured Chromium browser via Playwright.

Instead of relying solely on brittle CSS selectors or expensive screenshot-only loops, it extracts a compact, indexed representation of interactive DOM elements (`@e1`, `@e2`, ...) on every step, pairs it with visible page text and sliding-window memory, and delegates one tool call per turn to either **Google Gemini** (`google-genai` SDK) or a local **Ollama** model.

---

## Key Capabilities

| Capability | Implementation | Details |
| :--- | :--- | :--- |
| **Dual LLM Backends** | `src/reasoning/llm_client.py` | Supports **Google Gemini** (`gemini-2.0-flash` via `google-genai`) and local **Ollama** (`mistral:7b` via `httpx`). |
| **Compact DOM Perception** | `src/perception/dom_parser.py` | Extracts visible interactive elements into `@eN [role] "label"` tokens with multi-strategy CSS selectors (`#id`, `aria-label`, `nth-of-type`). |
| **Visual Fallback** | `src/perception/screenshot.py` | Captures viewport, full-page, or element PNGs (`base64`) after 3 consecutive failures (`VISION_FALLBACK_AFTER = 3`). |
| **Stealth Browser Lifecycle** | `src/execution/browser.py` | Launches Playwright Chromium with realistic viewport/UA, `AutomationControlled` disabled, and `navigator.webdriver` masked. |
| **Safety & Guardrails** | `src/safety/` | Blocks sensitive fields (`password`, `credit_card`, `cvv`, `ssn`, etc.), enforces domain allowlists, and prevents infinite loops. |
| **Interactive & CLI Modes** | `main.py` | Run single tasks from CLI flags (`--url`, `--headed`, `--headless`) or launch a live REPL (`--interactive` / `-i`). |

---

## Agent Control Loop

```mermaid
flowchart TD
    A["User Task + Optional Start URL"] --> B["1. PERCEIVE\nDOMParser extracts @eN elements + visible text"]
    B --> C{"Search Engine\nBlocked / CAPTCHA?"}
    C -- Yes --> D["Auto-recover to Bing\nand re-perceive"]
    C -- No --> E{"Same Action\nRepeated 3+ Times?"}
    D --> E
    E -- Yes --> F["Auto-complete with\ncurrent page & extracted data"]
    E -- No --> G["2. REASON\nGemini / Ollama selects ONE tool call"]
    G --> H{"Terminal Tool\n(done / fail)?"}
    H -- "done" --> I{"Premature 'done'\nGuard Check"}
    I -- Blocked --> B
    I -- Valid --> J["Return Success + Extracted Data"]
    H -- "fail" --> K["Return Failure Reason"]
    H -- Action Tool --> L["3. VALIDATE\nActionValidator (domains & sensitive fields)"]
    L -- Blocked --> M["Log error & increment failure counter"]
    L -- Approved --> N["4. ACT\nActionExecutor runs Playwright action"]
    N --> O["5. EVALUATE\nUpdate AgentMemory, RetryHandler & CircuitBreaker"]
    O --> P{"Consecutive Failures\n>= max_consecutive_failures?"}
    P -- Yes --> Q["EscalationHandler\n(Human-in-the-loop abort)"]
    P -- No --> B
```

---

## Browser Tool Catalog

All tools are defined in [`src/reasoning/tools.py`](src/reasoning/tools.py) and executed by [`ActionExecutor`](src/execution/actions.py):

<details>
<summary><b>View all 12 browser and control tools</b> (click to expand)</summary>

| Tool | Arguments | Behavior |
| :--- | :--- | :--- |
| `navigate` | `url` | Navigates to URL (`wait_until="domcontentloaded"`, 30s timeout). |
| `click` | `ref_id` | Resolves `@eN` to its CSS selector and clicks the element. |
| `type_text` | `ref_id`, `text` | Focuses, clears (`Ctrl+A`, `Backspace`), and types with human-like 30ms keystroke delay; auto-submits `Enter` in search boxes. |
| `select_option` | `ref_id`, `value` | Selects a dropdown/combobox option. |
| `press_key` | `key` | Presses a keyboard key (e.g., `Enter`, `Tab`, `Escape`). |
| `hover` | `ref_id` | Hovers over an element to trigger menus or tooltips. |
| `scroll` | `direction`, `amount` | Scrolls `up` or `down` by pixel amount (default `500`). |
| `go_back` | — | Navigates back in browser history. |
| `extract_text` | `ref_id` | Extracts inner text from a target element and saves it to `AgentMemory.extracted_data`. |
| `wait` | `ms` | Pauses execution (default `2000ms`). |
| `done` | `result`, `extracted_data` | Completes the task (protected against premature plan-only completions). |
| `fail` | `reason` | Terminates cleanly when blocked by login walls, CAPTCHAs, or missing content. |

</details>

---

## Safety & Resilience

- **Pre-Action Validation (`src/safety/validator.py`):**
  - **Domain Controls:** Blocks known malicious domains (`BLOCKED_DOMAINS`), restricts URL schemes to `http`/`https`, and optionally enforces an explicit `allowed_domains` allowlist.
  - **Sensitive Field Protection:** Blocks automated typing into fields matching sensitive keywords (`password`, `ssn`, `credit_card`, `card_number`, `cvv`, `cvc`, `expiry`, `bank_account`, `routing_number`, `pin`) unless explicitly approved.
- **Retry & Circuit Breaker (`src/safety/retry.py`):**
  - `RetryHandler` applies exponential backoff with jitter (`0.5 * 2^attempt`) and caps retries per action.
  - `CircuitBreaker` trips after 5 consecutive failures on the same tool (auto-resets after 30s) to stop token burn.
- **Rate-Limit & Loop Protection (`src/agent/controller.py` & `src/reasoning/llm_client.py`):**
  - Automatically retries Gemini 429 rate limits and cleanly exits with `status: "rate_limited"` if quota is exhausted.
  - Detects identical action loops (3 consecutive repeats) and auto-recovers from search engine CAPTCHA/sorry pages by routing to Bing.
- **Escalation (`src/safety/escalation.py`):**
  - Triggers `EscalationHandler` with full task context, last actions, and URL when `max_consecutive_failures` is reached.

---

## Project Structure

<details>
<summary><b>Click to inspect the repository layout</b></summary>

```text
agentic_ai_browser_surfer/
├── assets/
│   └── logo.png                  # Project emblem
├── config/
│   ├── __init__.py
│   └── settings.py               # Pydantic BaseSettings (.env configuration)
├── src/
│   ├── agent/
│   │   ├── controller.py         # Main Perceive -> Reason -> Act loop
│   │   └── memory.py             # Sliding-window action history & extracted data
│   ├── execution/
│   │   ├── actions.py            # Atomic Playwright action implementations
│   │   └── browser.py            # Stealth Chromium context & page lifecycle
│   ├── perception/
│   │   ├── dom_parser.py         # JS DOM extraction into compact @eN ElementRefs
│   │   ├── screenshot.py         # Base64 PNG viewport/full-page/element capture
│   │   └── state.py              # ElementRef & PageState dataclasses
│   ├── reasoning/
│   │   ├── llm_client.py         # Gemini (google-genai) & Ollama (httpx) clients
│   │   ├── prompts.py            # System prompt & step state prompt builder
│   │   └── tools.py              # Tool schemas for Gemini & Ollama function calling
│   └── safety/
│       ├── escalation.py         # Human-in-the-loop escalation handler
│       ├── retry.py              # Exponential backoff & CircuitBreaker
│       └── validator.py          # URL & sensitive-field pre-execution validator
├── main.py                       # CLI & interactive REPL entry point
├── requirements.txt              # Python dependencies
├── .gitignore
└── README.md
```

</details>

---

## Configuration

Settings are managed by `Settings` in [`config/settings.py`](config/settings.py) and loaded automatically from `.env`:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `gemini` | LLM backend: `gemini` or `ollama` |
| `GEMINI_API_KEY` | `""` | Google AI Studio API key (required when `LLM_PROVIDER=gemini`) |
| `GEMINI_MODEL` | `gemini-2.0-flash` | Gemini model identifier |
| `OLLAMA_MODEL` | `mistral:7b` | Local Ollama model tag |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama REST server URL |
| `MAX_STEPS` | `50` | Maximum Perceive-Reason-Act steps per task |
| `HEADLESS` | `false` | Run Chromium headless (`true`) or visible (`false`) |
| `DEFAULT_START_URL` | `https://www.bing.com` | Default starting URL when `--url` is omitted |
| `VIEWPORT_WIDTH` / `VIEWPORT_HEIGHT` | `1280` / `900` | Browser viewport dimensions |

---

## Quick Start

- [ ] **1. Install dependencies & Chromium**
  ```bash
  python -m venv .venv
  # Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
  pip install -r requirements.txt
  playwright install chromium
  ```

- [ ] **2. Configure `.env`**
  ```env
  LLM_PROVIDER=gemini
  GEMINI_API_KEY=your_google_ai_studio_api_key
  GEMINI_MODEL=gemini-2.0-flash
  HEADLESS=false
  ```
  *(Or set `LLM_PROVIDER=ollama` with a running local Ollama server.)*

- [ ] **3. Run a task or launch interactive mode**
  ```bash
  # Single task with a starting URL
  python main.py "Find the current documentation overview for Playwright Python" --url https://playwright.dev/python/

  # Visible browser mode override
  python main.py "Search for latest Python 3.13 release notes" --headed

  # Interactive REPL mode
  python main.py --interactive
  ```

---

<div align="center">

**Agentic AI Browser Surfer**  
*Autonomous DOM-Grounded Web Navigation & Data Extraction*

</div>
