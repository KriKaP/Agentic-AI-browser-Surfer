"""
DOM parser — extracts interactive elements from the page.

Uses two strategies:
  1. Accessibility-tree-like extraction via JavaScript (primary)
  2. Fallback to querySelectorAll for interactive HTML elements

Outputs compact ElementRef objects with short reference IDs (@e1, @e2, ...)
that the LLM can use to target actions.
"""

from playwright.async_api import Page
from src.perception.state import ElementRef


class DOMParser:
    """Extracts and formats interactive page elements for LLM consumption."""

    # Roles/tags we care about — everything a user would interact with
    INTERACTIVE_ROLES = {
        "button", "link", "textbox", "searchbox", "combobox",
        "checkbox", "radio", "slider", "switch", "tab",
        "menuitem", "option", "listbox",
    }

    INTERACTIVE_SELECTORS = (
        "a[href], button, input, textarea, select, "
        "[role='button'], [role='link'], [role='textbox'], "
        "[role='checkbox'], [role='radio'], [role='combobox'], "
        "[role='tab'], [role='menuitem'], [role='searchbox'], "
        "[onclick], [tabindex]:not([tabindex='-1'])"
    )

    def __init__(self, page: Page, max_elements: int = 120):
        self.page = page
        self.max_elements = max_elements

    async def extract_elements(self) -> list[ElementRef]:
        """
        Extract interactive elements from the page via JavaScript.
        Returns a list of ElementRef with short reference IDs.
        """
        # Run extraction in the browser context for speed
        js_code = r"""
        (config) => {
            const SELECTOR = config.selectors;
            const MAX = config.maxElements;
            const els = document.querySelectorAll(SELECTOR);
            const results = [];

            for (const el of els) {
                // Skip hidden / zero-size elements
                const rect = el.getBoundingClientRect();
                if (rect.width === 0 && rect.height === 0) continue;
                if (el.offsetParent === null && el.tagName !== 'BODY') continue;

                const style = window.getComputedStyle(el);
                if (style.display === 'none' || style.visibility === 'hidden') continue;
                if (parseFloat(style.opacity) === 0) continue;

                const tag = el.tagName.toLowerCase();
                const role = el.getAttribute('role') || tag;
                const name = el.getAttribute('aria-label')
                    || el.getAttribute('alt')
                    || el.getAttribute('title')
                    || el.getAttribute('name')
                    || el.getAttribute('placeholder')
                    || '';
                const text = (el.innerText || el.textContent || '').trim().substring(0, 100);
                const value = el.value || el.getAttribute('value') || '';
                const placeholder = el.getAttribute('placeholder') || '';

                // Build states
                const states = [];
                if (el.disabled) states.push('disabled');
                if (el.checked) states.push('checked');
                if (el.required) states.push('required');
                if (el === document.activeElement) states.push('focused');
                if (el.getAttribute('aria-expanded') === 'true') states.push('expanded');
                if (el.getAttribute('aria-selected') === 'true') states.push('selected');

                // Build a reliable CSS selector
                let selector = '';

                // Strategy 1: Use element ID (most reliable)
                if (el.id) {
                    selector = '#' + CSS.escape(el.id);
                }

                // Strategy 2: Try aria-label selector with safety checks
                if (!selector && role && name) {
                    // Only attempt aria-label selector if name is simple
                    // (no newlines, tabs, brackets, or other problematic chars)
                    const isSafeName = name.length > 0
                        && name.length < 150
                        && !/[\n\r\t\[\]\(\)\{\}]/.test(name);

                    if (isSafeName) {
                        // Escape for CSS attribute value
                        const safeName = name.replace(/\\/g, '\\\\').replace(/"/g, '\\"');
                        const candidateSelector = tag + '[aria-label="' + safeName + '"]';
                        try {
                            const match = document.querySelector(candidateSelector);
                            if (match && match === el) {
                                selector = candidateSelector;
                            }
                        } catch (e) {
                            // Invalid selector — fall through
                        }
                    }
                }

                // Strategy 3: nth-of-type with parent context
                if (!selector) {
                    const parent = el.parentElement;
                    if (parent) {
                        const siblings = parent.querySelectorAll(':scope > ' + tag);
                        const idx = Array.from(siblings).indexOf(el) + 1;
                        selector = tag + ':nth-of-type(' + idx + ')';
                        if (parent.id) {
                            selector = '#' + CSS.escape(parent.id) + ' > ' + selector;
                        } else if (parent.className && typeof parent.className === 'string') {
                            const cls = parent.className.trim().split(/\\s+/)[0];
                            if (cls && /^[a-zA-Z_-]/.test(cls)) {
                                selector = '.' + CSS.escape(cls) + ' > ' + selector;
                            }
                        }
                    }
                }

                // Strategy 4: nth-child path from body
                if (!selector) {
                    const path = [];
                    let current = el;
                    while (current && current !== document.body) {
                        const parent = current.parentElement;
                        if (!parent) break;
                        const children = Array.from(parent.children);
                        const index = children.indexOf(current) + 1;
                        path.unshift(current.tagName.toLowerCase() + ':nth-child(' + index + ')');
                        current = parent;
                        if (path.length > 4) break;
                    }
                    selector = path.join(' > ');
                }

                // Normalize the role for the LLM
                let normalizedRole = role;
                if (tag === 'input') {
                    const inputType = (el.type || 'text').toLowerCase();
                    const roleMap = {
                        'text': 'textbox', 'email': 'textbox', 'password': 'textbox',
                        'search': 'searchbox', 'tel': 'textbox', 'url': 'textbox',
                        'number': 'textbox', 'checkbox': 'checkbox', 'radio': 'radio',
                        'submit': 'button', 'button': 'button', 'file': 'file-input',
                    };
                    normalizedRole = roleMap[inputType] || inputType;
                } else if (tag === 'a') {
                    normalizedRole = 'link';
                } else if (tag === 'select') {
                    normalizedRole = 'combobox';
                } else if (tag === 'textarea') {
                    normalizedRole = 'textbox';
                }

                results.push({
                    tag, role: normalizedRole, name, text, value, placeholder, states, selector
                });

                if (results.length >= MAX) break;
            }
            return results;
        }
        """

        raw_elements = await self.page.evaluate(
            js_code,
            {"selectors": self.INTERACTIVE_SELECTORS, "maxElements": self.max_elements},
        )

        # Convert to ElementRef objects with reference IDs
        elements = []
        for i, raw in enumerate(raw_elements, start=1):
            elements.append(ElementRef(
                ref_id=f"@e{i}",
                role=raw.get("role", "unknown"),
                name=raw.get("name", ""),
                tag=raw.get("tag", ""),
                value=raw.get("value", "") or None,
                placeholder=raw.get("placeholder", "") or None,
                states=raw.get("states", []),
                selector=raw.get("selector", ""),
                text_content=raw.get("text", ""),
            ))

        return elements

    def format_for_llm(self, elements: list[ElementRef]) -> str:
        """Convert elements to a compact text block for the LLM prompt."""
        if not elements:
            return "(No interactive elements found on this page)"

        lines = [el.to_prompt_line() for el in elements]
        return "\n".join(lines)

    async def get_page_text(self, max_chars: int = 3000) -> str:
        """Extract the visible text content of the page."""
        text = await self.page.evaluate("() => document.body.innerText || ''")
        return text[:max_chars].strip()
