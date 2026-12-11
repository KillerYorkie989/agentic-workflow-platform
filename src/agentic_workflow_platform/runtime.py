"""Runtime assembly. Demo sessions each get a separate SQLite file; local mode keeps one durable file."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from agentic_workflow_platform.config import Settings
from agentic_workflow_platform.engine import WorkflowEngine
from agentic_workflow_platform.errors import ConfigError, NotFoundError
from agentic_workflow_platform.planning import build_planner
from agentic_workflow_platform.planning.base import Planner
from agentic_workflow_platform.planning.mock import MockPlanner
from agentic_workflow_platform.registry import ToolRegistry
from agentic_workflow_platform.store import Store
from agentic_workflow_platform.tools import build_default_registry

LOCAL_SESSION = "local"
_SESSION_RE = re.compile(r"^[a-f0-9]{32}$")


@dataclass
class Runtime:
    session_id: str
    store: Store
    registry: ToolRegistry
    planner: Planner
    engine: WorkflowEngine
    provider_note: str | None
    recovered: list[str]

    @property
    def provider_label(self) -> str:
        return (
            self.planner.name if self.planner.model is None else f"{self.planner.name}:{self.planner.model}"
        )

    def close(self) -> None:
        self.store.close()


def session_database_path(settings: Settings, session_id: str) -> Path:
    if settings.mode == "local":
        return settings.data_dir / "local.sqlite"
    if not _SESSION_RE.match(session_id):
        raise NotFoundError("invalid session identifier")
    return settings.data_dir / "sessions" / f"{session_id}.sqlite"


def open_runtime(settings: Settings, session_id: str, env: Mapping[str, str] | None = None) -> Runtime:
    """Open the session's database, recover interrupted work, and select the planner.

    If the OpenAI or Anthropic planner is requested but unavailable, the runtime falls back to the
    mock planner and reports the reason. The public default therefore never makes paid requests.
    """
    effective_session = LOCAL_SESSION if settings.mode == "local" else session_id
    store = Store(session_database_path(settings, session_id))
    registry = build_default_registry()
    note: str | None = None
    try:
        planner: Planner = build_planner(settings, registry, env)
    except ConfigError as exc:
        planner = MockPlanner()
        note = str(exc)
    engine = WorkflowEngine(store, registry, planner, settings.budgets)
    recovered = engine.recover(effective_session)
    return Runtime(effective_session, store, registry, planner, engine, note, recovered)
