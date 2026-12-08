"""Five deterministic offline demonstrations. They need no credentials and no network.

Run them with: uv run python -m agentic_workflow_platform.demos
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agentic_workflow_platform.config import Budgets
from agentic_workflow_platform.engine import WorkflowEngine
from agentic_workflow_platform.models import WorkflowRecord
from agentic_workflow_platform.planning.mock import MockPlanner
from agentic_workflow_platform.states import State
from agentic_workflow_platform.store import Store
from agentic_workflow_platform.tools import build_default_registry

DEMO_SESSION = "demo"
MAX_ROUNDS = 10


@dataclass(frozen=True)
class DemoScenario:
    id: str
    title: str
    template_id: str
    request: str
    decisions: tuple[bool, ...]  # reviewer decisions in order: True approves, False rejects
    expected_state: State
    expected_outcome: str | None
    expected_retries: int = 0


SCENARIOS: tuple[DemoScenario, ...] = (
    DemoScenario(
        "support_success",
        "Successful customer support workflow",
        "customer_support",
        "Resolve TKT-2001 for CUST-1001",
        (True,),
        State.COMPLETED,
        "success",
    ),
    DemoScenario(
        "onboarding_approval",
        "Employee onboarding requiring approval",
        "employee_onboarding",
        "Onboard EMP-3001",
        (True,),
        State.COMPLETED,
        "success",
    ),
    DemoScenario(
        "media_missing_metadata",
        "Media order with missing metadata",
        "media_order_exception",
        "Process ORD-4001",
        (True,),
        State.COMPLETED,
        "success",
    ),
    DemoScenario(
        "recoverable_retry",
        "Recoverable tool failure and retry",
        "resilient_lookup",
        "Resolve TKT-2002 for CUST-1004",
        (),
        State.COMPLETED,
        "success",
        expected_retries=1,
    ),
    DemoScenario(
        "rejected_escalation",
        "Rejected sensitive action",
        "sensitive_escalation",
        "Escalate TKT-2001",
        (False,),
        State.COMPLETED,
        "rejected",
    ),
)


@dataclass
class DemoResult:
    scenario: DemoScenario
    workflow: WorkflowRecord
    step_states: list[str] = field(default_factory=list)
    retries: int = 0
    tool_calls: int = 0
    approvals: int = 0
    problems: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.problems


def run_scenario(scenario: DemoScenario, budgets: Budgets | None = None) -> DemoResult:
    store = Store(":memory:")
    try:
        registry = build_default_registry()
        engine = WorkflowEngine(store, registry, MockPlanner(), budgets)
        decisions = list(scenario.decisions)
        wf = engine.create(DEMO_SESSION, scenario.template_id, scenario.request)
        wf = engine.run(DEMO_SESSION, wf.id)
        approvals = 0
        for _ in range(MAX_ROUNDS):
            if wf.state != State.AWAITING_APPROVAL:
                break
            pending = [a for a in engine.pending_approvals(DEMO_SESSION) if a.workflow_id == wf.id]
            if not pending or not decisions:
                break
            approval = pending[0]
            approvals += 1
            step = next(s for s in store.list_steps(wf.id) if s.id == approval.step_id)
            wf = engine.decide(
                DEMO_SESSION,
                approval.id,
                approve=decisions.pop(0),
                actor="demo-reviewer",
                reviewed_hash=step.args_hash,
            )
            wf = engine.run(DEMO_SESSION, wf.id)
        steps = store.list_steps(wf.id)
        result = DemoResult(
            scenario=scenario,
            workflow=wf,
            step_states=[s.state.value for s in steps],
            retries=sum(1 for e in store.list_events(wf.id) if e.kind == "tool_retry"),
            tool_calls=store.count_tool_calls(wf.id),
            approvals=approvals,
        )
        if wf.state != scenario.expected_state:
            result.problems.append(f"state {wf.state.value} != {scenario.expected_state.value}")
        if wf.outcome != scenario.expected_outcome:
            result.problems.append(f"outcome {wf.outcome} != {scenario.expected_outcome}")
        if result.retries < scenario.expected_retries:
            result.problems.append(f"retries {result.retries} < {scenario.expected_retries}")
        if scenario.expected_outcome == "rejected":
            executed = [c for c in store.list_tool_calls(wf.id) if c.tool == "escalate_ticket"]
            if executed:
                result.problems.append("rejected action was executed")
        return result
    finally:
        store.close()


def run_all(budgets: Budgets | None = None) -> list[DemoResult]:
    return [run_scenario(s, budgets) for s in SCENARIOS]


def main() -> int:
    results = run_all()
    failures = 0
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        failures += 0 if r.passed else 1
        print(
            f"[{status}] {r.scenario.title}: state={r.workflow.state.value} "
            f"outcome={r.workflow.outcome} steps={r.step_states} retries={r.retries} "
            f"tool_calls={r.tool_calls} approvals={r.approvals}"
        )
        for problem in r.problems:
            print(f"       - {problem}")
    print(f"{len(results) - failures}/{len(results)} demonstrations passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
