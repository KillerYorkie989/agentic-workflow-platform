"""Deterministic offline planner. This is the default and the only planner used in public demos."""

from __future__ import annotations

from agentic_workflow_platform.errors import PlannerError
from agentic_workflow_platform.models import PlanRequest, PlanResult, ProposedStep
from agentic_workflow_platform.templates import get_template


class MockPlanner:
    name = "mock"
    model = None

    def plan(self, request: PlanRequest) -> PlanResult:
        try:
            template = get_template(request.template_id)
        except KeyError as exc:
            raise PlannerError("unknown workflow template") from exc
        proposal = template.build(request.request_text)
        steps = [ProposedStep(tool=tool, arguments=dict(args)) for tool, args in proposal]
        # Estimated token usage keeps the UI consistent offline. It is not provider billing.
        estimated = max(1, len(request.request_text) // 4) + 40 * len(steps)
        return PlanResult(steps=steps, planner=self.name, model=None, tokens=estimated)
