"""
AI Browser Agent — Main Entry Point

Usage:
    python main.py "Search Google for OpenAI" --url https://www.google.com
    python main.py "Fill the login form with user test@test.com" --url https://example.com/login
    python main.py "Find the price of iPhone 16 on Amazon" --url https://www.amazon.com
    python main.py --interactive   (interactive mode)

Environment Setup:
    1. Copy .env.example to .env
    2. Add your free Gemini API key (get one at https://aistudio.google.com/apikey)
       OR set LLM_PROVIDER=ollama to use a local model

    pip install -r requirements.txt
    playwright install chromium
"""

import asyncio
import sys
import os

# Fix Windows terminal encoding — cp1252 can't handle emoji characters
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if sys.stderr.encoding and sys.stderr.encoding.lower() != 'utf-8':
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()

from src.execution.browser import BrowserManager
from src.agent.controller import AgentController
from config.settings import settings


async def run_task(task: str, start_url: str | None = None, headless: bool = True):
    """Run a single task with the browser agent."""
    async with BrowserManager(headless=headless) as browser:
        page = await browser.new_page()

        agent = AgentController(page=page)
        result = await agent.run(task=task, start_url=start_url)

        return result


async def interactive_mode():
    """Run the agent in interactive mode — enter tasks one at a time."""
    print("\n" + "=" * 60)
    print("🤖 AI Browser Agent — Interactive Mode")
    print("=" * 60)
    print(f"LLM Provider: {settings.llm_provider}")
    print(f"Headless: {settings.headless}")
    print("Type 'quit' to exit, 'headed' to toggle visible browser")
    print("-" * 60)

    headless = settings.headless

    while True:
        print()
        task = input("📋 Enter task (or 'quit'): ").strip()
        if not task or task.lower() in ("quit", "exit", "q"):
            print("👋 Goodbye!")
            break

        if task.lower() == "headed":
            headless = not headless
            mode = "headless" if headless else "headed (visible)"
            print(f"🔄 Browser mode: {mode}")
            continue

        url = input("🌐 Start URL (or Enter to skip): ").strip() or None

        try:
            result = await run_task(task, start_url=url, headless=headless)
            print(f"\n📊 Final Status: {result['status']}")
            print(f"📝 Result: {result.get('result', 'N/A')}")
            print(f"📈 Steps: {result.get('steps', 0)}")
            if result.get("extracted_data"):
                print(f"📦 Data: {result['extracted_data']}")
            if result.get("errors"):
                print(f"⚠️  Errors: {len(result['errors'])}")
        except KeyboardInterrupt:
            print("\n⏹️  Task interrupted.")
        except Exception as e:
            print(f"\n💥 Error: {type(e).__name__}: {e}")


def main():
    """CLI entry point."""
    args = sys.argv[1:]

    if not args or "--help" in args or "-h" in args:
        print(__doc__)
        return

    if "--interactive" in args or "-i" in args:
        asyncio.run(interactive_mode())
        return

    # Parse command-line arguments
    task = args[0]
    start_url = settings.default_start_url  # Defaults to Google
    headless = settings.headless

    for i, arg in enumerate(args[1:], 1):
        if arg in ("--url", "-u") and i + 1 < len(args):
            start_url = args[i + 1]
        elif arg == "--headed":
            headless = False
        elif arg == "--headless":
            headless = True

    # Extract --url value
    if "--url" in args:
        idx = args.index("--url")
        if idx + 1 < len(args):
            start_url = args[idx + 1]
    if "-u" in args:
        idx = args.index("-u")
        if idx + 1 < len(args):
            start_url = args[idx + 1]

    # Run the task
    result = asyncio.run(run_task(task, start_url=start_url, headless=headless))

    # Print final result
    print("\n" + "=" * 60)
    print(f"📊 Status: {result['status']}")
    print(f"📝 Result: {result.get('result', 'N/A')}")
    print(f"📈 Steps:  {result.get('steps', 0)}")
    if result.get("errors"):
        print(f"⚠️  Errors: {len(result['errors'])}")
    print("=" * 60)

    # Exit code
    sys.exit(0 if result["status"] == "success" else 1)


if __name__ == "__main__":
    main()
