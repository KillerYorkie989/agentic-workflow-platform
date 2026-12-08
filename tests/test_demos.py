import pytest

from agentic_workflow_platform.demos import SCENARIOS, run_scenario


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s.id for s in SCENARIOS])
def test_offline_demonstration_passes(scenario):
    result = run_scenario(scenario)
    assert result.passed, result.problems
    assert result.workflow.state == scenario.expected_state


def test_all_five_demonstrations_are_defined():
    assert len(SCENARIOS) == 5
