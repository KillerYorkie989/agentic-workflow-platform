from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from agentic_workflow_platform.config import Budgets  # noqa: E402
from agentic_workflow_platform.engine import WorkflowEngine  # noqa: E402
from agentic_workflow_platform.models import PlanRequest, PlanResult, ProposedStep  # noqa: E402
from agentic_workflow_platform.registry import ToolRegistry, ToolSpec  # noqa: E402
from agentic_workflow_platform.store import Store  # noqa: E402
from agentic_workflow_platform.tools import build_default_registry  # noqa: E402


class FixedPlanner:
    """Planner double that returns exactly the steps a test provides."""

    name = "fixed"
    model = None

    def __init__(self, steps: list[tuple[str, dict[str, Any]]]) -> None:
        self.steps = [ProposedStep(tool=t, arguments=a) for t, a in steps]

    def plan(self, request: PlanRequest) -> PlanResult:
        return PlanResult(steps=self.steps, planner=self.name, tokens=7)


class NoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


def make_engine(
    steps: list[tuple[str, dict[str, Any]]] | None = None,
    *,
    registry: ToolRegistry | None = None,
    budgets: Budgets | None = None,
    store: Store | None = None,
) -> tuple[WorkflowEngine, Store]:
    store = store or Store(":memory:")
    registry = registry or build_default_registry()
    planner = FixedPlanner(steps) if steps is not None else None
    engine = WorkflowEngine(store, registry, planner or _default_planner(), budgets)
    return engine, store


def _default_planner() -> Any:
    from agentic_workflow_platform.planning.mock import MockPlanner

    return MockPlanner()


def custom_registry(
    handler: Callable[[], dict[str, Any]], *, side_effect: bool = False, approval: bool = False
) -> ToolRegistry:
    """Single-tool registry whose handler is a test double."""

    class Args(NoArgs):
        pass

    def run(_args: BaseModel, _ctx: Any) -> dict[str, Any]:
        return handler()

    spec = ToolSpec(
        "probe",
        "test probe",
        Args,
        run,
        side_effect=lambda _a: side_effect,
        requires_approval=lambda _a: approval,
    )
    return ToolRegistry([spec])


@pytest.fixture
def budgets() -> Budgets:
    return Budgets()
