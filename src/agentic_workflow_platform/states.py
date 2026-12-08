"""Workflow and step state machines. Every state change is validated against these tables."""

from __future__ import annotations

from enum import StrEnum

from agentic_workflow_platform.errors import InvalidTransition


class State(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    APPROVED = "approved"
    REJECTED = "rejected"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    PAUSED = "paused"


WORKFLOW_TRANSITIONS: dict[State, frozenset[State]] = {
    State.PENDING: frozenset({State.RUNNING, State.CANCELLED, State.FAILED}),
    State.RUNNING: frozenset(
        {State.AWAITING_APPROVAL, State.PAUSED, State.COMPLETED, State.FAILED, State.CANCELLED}
    ),
    State.AWAITING_APPROVAL: frozenset(
        {State.RUNNING, State.PAUSED, State.COMPLETED, State.FAILED, State.CANCELLED}
    ),
    State.PAUSED: frozenset({State.RUNNING, State.AWAITING_APPROVAL, State.CANCELLED, State.FAILED}),
    State.COMPLETED: frozenset(),
    State.FAILED: frozenset(),
    State.CANCELLED: frozenset(),
}

STEP_TRANSITIONS: dict[State, frozenset[State]] = {
    State.PENDING: frozenset({State.RUNNING, State.AWAITING_APPROVAL, State.CANCELLED}),
    State.AWAITING_APPROVAL: frozenset({State.APPROVED, State.REJECTED, State.PENDING, State.CANCELLED}),
    State.APPROVED: frozenset({State.RUNNING, State.CANCELLED}),
    State.RUNNING: frozenset({State.COMPLETED, State.FAILED, State.PENDING, State.CANCELLED}),
    State.COMPLETED: frozenset(),
    State.REJECTED: frozenset(),
    State.FAILED: frozenset(),
    State.CANCELLED: frozenset(),
}

WORKFLOW_TERMINAL = frozenset({State.COMPLETED, State.FAILED, State.CANCELLED})
STEP_TERMINAL = frozenset({State.COMPLETED, State.REJECTED, State.FAILED, State.CANCELLED})


def check_transition(table: dict[State, frozenset[State]], source: State, target: State, kind: str) -> None:
    if target not in table.get(source, frozenset()):
        raise InvalidTransition(f"{kind} cannot move from {source.value} to {target.value}")


def check_workflow_transition(source: State, target: State) -> None:
    check_transition(WORKFLOW_TRANSITIONS, source, target, "workflow")


def check_step_transition(source: State, target: State) -> None:
    check_transition(STEP_TRANSITIONS, source, target, "step")
