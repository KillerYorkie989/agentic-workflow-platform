import pytest

from agentic_workflow_platform.errors import InvalidTransition
from agentic_workflow_platform.states import (
    STEP_TERMINAL,
    WORKFLOW_TERMINAL,
    State,
    check_step_transition,
    check_workflow_transition,
)


@pytest.mark.parametrize(
    ("source", "target"),
    [
        (State.COMPLETED, State.RUNNING),
        (State.FAILED, State.RUNNING),
        (State.CANCELLED, State.PAUSED),
        (State.PENDING, State.COMPLETED),
        (State.PAUSED, State.COMPLETED),
    ],
)
def test_invalid_workflow_transitions_are_rejected(source, target):
    with pytest.raises(InvalidTransition):
        check_workflow_transition(source, target)


@pytest.mark.parametrize(
    ("source", "target"),
    [
        (State.REJECTED, State.APPROVED),
        (State.COMPLETED, State.PENDING),
        (State.PENDING, State.COMPLETED),
        (State.APPROVED, State.COMPLETED),
    ],
)
def test_invalid_step_transitions_are_rejected(source, target):
    with pytest.raises(InvalidTransition):
        check_step_transition(source, target)


def test_approval_path_is_allowed():
    check_step_transition(State.PENDING, State.AWAITING_APPROVAL)
    check_step_transition(State.AWAITING_APPROVAL, State.APPROVED)
    check_step_transition(State.APPROVED, State.RUNNING)
    check_step_transition(State.RUNNING, State.COMPLETED)


def test_terminal_sets():
    assert WORKFLOW_TERMINAL == {State.COMPLETED, State.FAILED, State.CANCELLED}
    assert State.REJECTED in STEP_TERMINAL
