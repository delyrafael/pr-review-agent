"""Chat model setup. Any OpenAI-compatible endpoint works; OpenRouter is the default."""

from __future__ import annotations

import os

OPENROUTER_URL = "https://openrouter.ai/api/v1"


class ConfigError(RuntimeError):
    pass


def build_llm():
    from langchain_openai import ChatOpenAI

    model = os.getenv("LLM_MODEL")
    if not model:
        raise ConfigError("set LLM_MODEL, for example LLM_MODEL=openai/gpt-4o-mini")
    base_url = os.getenv("LLM_BASE_URL")
    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENROUTER_API_KEY")
    if base_url:
        api_key = api_key or os.getenv("OPENAI_API_KEY")
    elif api_key:
        base_url = OPENROUTER_URL
    else:
        api_key = os.getenv("OPENAI_API_KEY")  # plain OpenAI, default endpoint
    if not api_key:
        raise ConfigError("set LLM_API_KEY (or OPENROUTER_API_KEY / OPENAI_API_KEY)")
    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0,
        timeout=120,
        max_retries=2,
    )
