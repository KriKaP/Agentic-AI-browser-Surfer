"""
Centralized configuration — auto-loads from .env file.
"""

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    # LLM Provider
    llm_provider: str = Field(default="gemini", description="gemini | ollama")

    # Google Gemini (free tier)
    gemini_api_key: str = Field(default="", description="Google AI Studio API key")
    gemini_model: str = Field(default="gemini-2.0-flash", description="Gemini model name")

    # Ollama (local)
    ollama_model: str = Field(default="mistral:7b", description="Ollama model name")
    ollama_base_url: str = Field(default="http://localhost:11434", description="Ollama server URL")

    # Agent
    max_steps: int = Field(default=50, description="Max steps per task")
    headless: bool = Field(default=False, description="Run browser headless")
    default_start_url: str = Field(default="https://www.bing.com", description="Default URL when none provided")
    viewport_width: int = Field(default=1280)
    viewport_height: int = Field(default=900)

    # Safety
    max_retries_per_action: int = 3
    max_consecutive_failures: int = 8
    action_timeout_ms: int = 10000

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


# Singleton
settings = Settings()
