"""Configurable LLM client factory driven by environment/.env settings."""

from __future__ import annotations

import os
from typing import Optional

from dotenv import load_dotenv

from llm.base import LLMClient, LLMError
from llm.ollama_client import OllamaClient
from llm.openai_client import OpenAICompatibleClient
from llm.stub_client import StubLLMClient


def create_llm_client(provider_override: Optional[str] = None) -> LLMClient:
    """Instantiate an LLM client based solely on configuration (no code changes)."""
    load_dotenv(override=False)

    provider = (provider_override or os.getenv("LLM_PROVIDER", "openai")).strip().lower()
    timeout = float(os.getenv("LLM_TIMEOUT", "60"))

    if provider == "openai":
        base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip()
        model = os.getenv("LLM_MODEL", "").strip()
        api_key = os.getenv("LLM_API_KEY", "").strip()
        return OpenAICompatibleClient(
            base_url=base_url,
            model=model,
            api_key=api_key,
            timeout=timeout,
        )

    if provider == "ollama":
        base_url = os.getenv("LLM_BASE_URL", "http://localhost:11434").strip()
        model = os.getenv("LLM_MODEL", "").strip()
        return OllamaClient(
            base_url=base_url,
            model=model,
            timeout=timeout,
        )

    if provider in ("stub", "mock"):
        return StubLLMClient()

    raise LLMError(
        f"Unsupported LLM_PROVIDER '{provider}'. Expected 'openai', 'ollama', or 'stub'."
    )
