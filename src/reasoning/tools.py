"""
Tool/function definitions that the LLM can invoke.
These map 1:1 to ActionExecutor methods.
"""


def get_tools_for_gemini() -> list[dict]:
    """Return tool definitions in Google Gemini function-calling format."""
    return [
        {
            "name": "click",
            "description": "Click on an interactive element identified by its reference ID (e.g. @e5).",
            "parameters": {
                "type": "object",
                "properties": {
                    "ref_id": {
                        "type": "string",
                        "description": "The element reference ID, e.g. '@e5'"
                    }
                },
                "required": ["ref_id"]
            }
        },
        {
            "name": "type_text",
            "description": "Type text into a textbox, search box, or input field.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ref_id": {
                        "type": "string",
                        "description": "The element reference ID of the input field"
                    },
                    "text": {
                        "type": "string",
                        "description": "The text to type into the field"
                    }
                },
                "required": ["ref_id", "text"]
            }
        },
        {
            "name": "navigate",
            "description": "Navigate the browser to a specific URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The full URL to navigate to"
                    }
                },
                "required": ["url"]
            }
        },
        {
            "name": "scroll",
            "description": "Scroll the page up or down to see more content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {
                        "type": "string",
                        "enum": ["up", "down"],
                        "description": "Scroll direction"
                    },
                    "amount": {
                        "type": "integer",
                        "description": "Pixels to scroll (default 500)"
                    }
                },
                "required": ["direction"]
            }
        },
        {
            "name": "select_option",
            "description": "Select an option from a dropdown/combobox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ref_id": {
                        "type": "string",
                        "description": "The element reference ID of the dropdown"
                    },
                    "value": {
                        "type": "string",
                        "description": "The value or visible text to select"
                    }
                },
                "required": ["ref_id", "value"]
            }
        },
        {
            "name": "press_key",
            "description": "Press a keyboard key (e.g., 'Enter', 'Tab', 'Escape', 'Backspace').",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {
                        "type": "string",
                        "description": "The key to press"
                    }
                },
                "required": ["key"]
            }
        },
        {
            "name": "hover",
            "description": "Hover over an element to reveal tooltips or dropdown menus.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ref_id": {
                        "type": "string",
                        "description": "The element reference ID to hover over"
                    }
                },
                "required": ["ref_id"]
            }
        },
        {
            "name": "go_back",
            "description": "Navigate back to the previous page in browser history.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        },
        {
            "name": "extract_text",
            "description": "Extract the text content from a specific element.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ref_id": {
                        "type": "string",
                        "description": "The element reference ID to extract text from"
                    }
                },
                "required": ["ref_id"]
            }
        },
        {
            "name": "wait",
            "description": "Wait for a short time (useful after actions that trigger page loading).",
            "parameters": {
                "type": "object",
                "properties": {
                    "ms": {
                        "type": "integer",
                        "description": "Milliseconds to wait (default 2000)"
                    }
                },
                "required": []
            }
        },
        {
            "name": "done",
            "description": "Signal that the task is COMPLETE. Call this when the goal has been achieved.",
            "parameters": {
                "type": "object",
                "properties": {
                    "result": {
                        "type": "string",
                        "description": "Summary of what was accomplished"
                    },
                    "extracted_data": {
                        "type": "string",
                        "description": "Any data extracted from the page (as text/JSON)"
                    }
                },
                "required": ["result"]
            }
        },
        {
            "name": "fail",
            "description": "Signal that the task CANNOT be completed (e.g., CAPTCHA, login wall, missing content).",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Why the task cannot be completed"
                    }
                },
                "required": ["reason"]
            }
        },
    ]


def get_tools_for_ollama() -> list[dict]:
    """Return tools in Ollama-compatible format (same as OpenAI format)."""
    gemini_tools = get_tools_for_gemini()
    return [
        {
            "type": "function",
            "function": tool
        }
        for tool in gemini_tools
    ]
