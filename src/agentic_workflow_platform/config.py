"""Environment-driven configuration. No default OpenAI model identifier is provided."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agentic_workflow_platform.errors import ConfigError

Provider = Literal["mock", "openai"]
Mode = Literal["demo", "local"]


@dataclass(frozen=True)
class Budgets:
    max_steps: int = 12
    max_retries: int = 2
    max_tool_calls: int = 30
    max_repeat_calls: int = 2
    max_request_chars: int = 2000
    max_output_chars: int = 2000


@dataclass(frozen=True)
class Settings:
    provider: Provider
    mode: Mode
    data_dir: Path
    openai_model: str | None
    openai_timeout_seconds: float
    openai_max_retries: int
    budgets: Budgets = Budgets()


def _int(env: Mapping[str, str], key: str, default: int, low: int, high: int) -> int:
    raw = env.get(key, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{key} must be an integer") from exc
    if not low <= value <= high:
        raise ConfigError(f"{key} must be between {low} and {high}")
    return value


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Read settings from the environment. Only environment variables are read, never .env files."""
    source = os.environ if env is None else env
    provider = (source.get("AWP_PROVIDER") or "mock").strip().lower()
    if provider not in ("mock", "openai"):
        raise ConfigError("AWP_PROVIDER must be 'mock' or 'openai'")
    mode = (source.get("AWP_MODE") or "demo").strip().lower()
    if mode not in ("demo", "local"):
        raise ConfigError("AWP_MODE must be 'demo' or 'local'")
    model = (source.get("AWP_OPENAI_MODEL") or "").strip() or None
    if provider == "openai" and model is None:
        raise ConfigError("AWP_OPENAI_MODEL must be set when AWP_PROVIDER=openai")
    timeout_raw = (source.get("AWP_OPENAI_TIMEOUT_SECONDS") or "").strip()
    timeout = float(timeout_raw) if timeout_raw else 20.0
    if not 1.0 <= timeout <= 120.0:
        raise ConfigError("AWP_OPENAI_TIMEOUT_SECONDS must be between 1 and 120")
    return Settings(
        provider=provider,  # type: ignore[arg-type]
        mode=mode,  # type: ignore[arg-type]
        data_dir=Path(source.get("AWP_DATA_DIR") or "data"),
        openai_model=model,
        openai_timeout_seconds=timeout,
        openai_max_retries=_int(source, "AWP_OPENAI_MAX_RETRIES", 2, 0, 5),
        budgets=Budgets(
            max_retries=_int(source, "AWP_MAX_RETRIES", 2, 0, 5),
            max_steps=_int(source, "AWP_MAX_STEPS", 12, 1, 25),
        ),
    )
