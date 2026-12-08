"""Planner protocol. Planners only propose tool calls; they never execute anything."""

from __future__ import annotations

from typing import Protocol

from agentic_workflow_platform.models import PlanRequest, PlanResult


class Planner(Protocol):
    name: str
    model: str | None

    def plan(self, request: PlanRequest) -> PlanResult: ...
