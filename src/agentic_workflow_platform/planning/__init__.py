"""Planner selection. Mock is the default. OpenAI and Anthropic require explicit configuration and a key."""

from __future__ import annotations

import os
from collections.abc import Mapping

from agentic_workflow_platform.config import Settings
from agentic_workflow_platform.errors import ConfigError
from agentic_workflow_platform.planning.base import Planner
from agentic_workflow_platform.planning.mock import MockPlanner
from agentic_workflow_platform.registry import ToolRegistry


def build_planner(
    settings: Settings, registry: ToolRegistry, env: Mapping[str, str] | None = None
) -> Planner:
    if settings.provider == "mock":
        return MockPlanner()
    source = os.environ if env is None else env
    if settings.provider == "anthropic":
        return _build_anthropic_planner(settings, registry, source)
    api_key = (source.get("OPENAI_API_KEY") or "").strip()
    if not api_key:
        raise ConfigError("OPENAI_API_KEY is not set; the OpenAI planner is unavailable")
    from agentic_workflow_platform.planning.openai_planner import OpenAIPlanner, build_openai_client

    assert settings.openai_model is not None  # enforced by load_settings
    return OpenAIPlanner(
        build_openai_client(api_key, settings.openai_timeout_seconds),
        model=settings.openai_model,
        registry=registry,
        timeout_seconds=settings.openai_timeout_seconds,
        max_retries=settings.openai_max_retries,
        max_steps=settings.budgets.max_steps,
        max_request_chars=settings.budgets.max_request_chars,
    )


def _build_anthropic_planner(
    settings: Settings, registry: ToolRegistry, source: Mapping[str, str]
) -> Planner:
    api_key = (source.get("ANTHROPIC_API_KEY") or "").strip()
    if not api_key:
        raise ConfigError("ANTHROPIC_API_KEY is not set; the Anthropic planner is unavailable")
    from agentic_workflow_platform.planning.anthropic_planner import (
        AnthropicPlanner,
        build_anthropic_client,
    )

    assert settings.anthropic_model is not None  # enforced by load_settings
    return AnthropicPlanner(
        build_anthropic_client(api_key, settings.anthropic_timeout_seconds),
        model=settings.anthropic_model,
        registry=registry,
        timeout_seconds=settings.anthropic_timeout_seconds,
        max_retries=settings.anthropic_max_retries,
        max_tokens=settings.anthropic_max_tokens,
        max_steps=settings.budgets.max_steps,
        max_request_chars=settings.budgets.max_request_chars,
    )


__all__ = ["Planner", "build_planner"]
