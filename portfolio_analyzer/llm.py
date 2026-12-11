"""Lehmus-compatible model configuration shared by agents and diagnostics."""

import os
from pathlib import Path

from dotenv import load_dotenv
from google.adk.models.lite_llm import LiteLlm

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def create_lehmus_model() -> LiteLlm:
    load_dotenv(PROJECT_ROOT / ".env")

    api_key = _required_setting("LEHMUS_API_KEY")
    base_url = _required_setting("LEHMUS_BASE_URL")
    configured_model = _required_setting("LEHMUS_MODEL")
    model_name = (
        configured_model
        if configured_model.startswith("openai/")
        else f"openai/{configured_model}"
    )
    raw_timeout = os.getenv("LEHMUS_TIMEOUT", "").strip()
    timeout = int(raw_timeout) if raw_timeout.isdigit() and int(raw_timeout) > 0 else 150
    return LiteLlm(
        model=model_name,
        api_base=base_url,
        api_key=api_key,
        timeout=timeout,
        num_retries=0,
    )


def _required_setting(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(
            f"Missing {name}. Set it in the project .env file before running "
            "an ADK/Lehmus agent."
        )
    return value
