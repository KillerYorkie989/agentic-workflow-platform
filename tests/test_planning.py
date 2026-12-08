from __future__ import annotations

import json
from types import SimpleNamespace

import httpx2
import openai
import pytest

from agentic_workflow_platform.config import Budgets, load_settings
from agentic_workflow_platform.errors import ConfigError, PlannerError, PolicyViolation, ValidationFailure
from agentic_workflow_platform.models import PlanRequest, ProposedStep
from agentic_workflow_platform.planning import build_planner
from agentic_workflow_platform.planning.mock import MockPlanner
from agentic_workflow_platform.planning.openai_planner import OpenAIPlanner
from agentic_workflow_platform.policy import PolicyEngine
from agentic_workflow_platform.templates import TEMPLATES
from agentic_workflow_platform.tools import build_default_registry


def _request():
    return httpx2.Request("POST", "https://api.example.test/v1/responses")


def _policy() -> PolicyEngine:
    return PolicyEngine(build_default_registry(), Budgets())


@pytest.mark.parametrize("template_id", sorted(TEMPLATES))
def test_mock_planner_proposals_validate_for_every_template(template_id):
    result = MockPlanner().plan(PlanRequest(template_id=template_id, request_text="Synthetic request"))
    assert result.planner == "mock" and result.model is None
    assert result.tokens > 0
    assert _policy().check_plan(result.steps)


def test_mock_planner_is_deterministic():
    request = PlanRequest(template_id="customer_support", request_text="Resolve TKT-2001 for CUST-1001")
    first = MockPlanner().plan(request)
    second = MockPlanner().plan(request)
    assert first == second


def test_mock_planner_rejects_unknown_template():
    with pytest.raises(PlannerError):
        MockPlanner().plan(PlanRequest(template_id="nope", request_text="x"))


def test_unknown_tool_and_bad_arguments_are_rejected_by_policy():
    with pytest.raises(ValidationFailure):
        _policy().check_plan([ProposedStep(tool="shell_exec", arguments={"cmd": "ls"})])
    with pytest.raises(ValidationFailure):
        _policy().check_plan([ProposedStep(tool="customer_lookup", arguments={"customer_id": "../etc"})])
    with pytest.raises(ValidationFailure):
        _policy().check_plan(
            [ProposedStep(tool="customer_lookup", arguments={"customer_id": "CUST-1001", "extra": 1})]
        )


def test_repeated_identical_calls_are_treated_as_a_loop():
    step = ProposedStep(tool="classify_ticket", arguments={"ticket_id": "TKT-2001"})
    with pytest.raises(PolicyViolation):
        _policy().check_plan([step] * 3)


def test_plan_length_budget_is_enforced():
    steps = [
        ProposedStep(tool="lookup_media_order", arguments={"order_id": f"ORD-400{i}"}) for i in range(1, 9)
    ]
    tight = PolicyEngine(build_default_registry(), Budgets(max_steps=3))
    with pytest.raises(PolicyViolation):
        tight.check_plan(steps)


def test_build_planner_defaults_to_mock_without_credentials():
    settings = load_settings({})
    assert settings.provider == "mock"
    assert isinstance(build_planner(settings, build_default_registry(), {}), MockPlanner)


def test_no_default_openai_model_identifier():
    with pytest.raises(ConfigError):
        load_settings({"AWP_PROVIDER": "openai"})


def test_openai_provider_without_key_is_a_config_error():
    settings = load_settings({"AWP_PROVIDER": "openai", "AWP_OPENAI_MODEL": "example-model"})
    with pytest.raises(ConfigError):
        build_planner(settings, build_default_registry(), {})


class FakeResponses:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class FakeClient:
    def __init__(self, outcomes):
        self.responses = FakeResponses(outcomes)


def _call(name, arguments):
    return SimpleNamespace(type="function_call", name=name, arguments=arguments)


def _response(*items, total=42):
    return SimpleNamespace(output=list(items), usage=SimpleNamespace(total_tokens=total))


def _planner(client, max_retries=2):
    return OpenAIPlanner(
        client,
        model="example-model",
        registry=build_default_registry(),
        timeout_seconds=5,
        max_retries=max_retries,
        max_steps=12,
        max_request_chars=2000,
        sleep=lambda _s: None,
    )


REQUEST = PlanRequest(template_id="customer_support", request_text="Resolve TKT-2001")


def test_openai_planner_uses_strict_tools_store_false_and_timeout():
    client = FakeClient([_response(_call("classify_ticket", json.dumps({"ticket_id": "TKT-2001"})))])
    result = _planner(client).plan(REQUEST)
    sent = client.responses.calls[0]
    assert sent["store"] is False and sent["timeout"] == 5 and sent["model"] == "example-model"
    assert all(tool["strict"] for tool in sent["tools"])
    assert result.steps == [ProposedStep(tool="classify_ticket", arguments={"ticket_id": "TKT-2001"})]
    assert result.tokens == 42 and result.model == "example-model"


def test_openai_planner_retries_transient_errors_then_succeeds():
    timeout = openai.APITimeoutError(request=_request())
    client = FakeClient([timeout, _response(_call("classify_ticket", json.dumps({"ticket_id": "TKT-2001"})))])
    assert _planner(client, max_retries=2).plan(REQUEST).steps


def test_openai_planner_stops_after_bounded_retries():
    timeout = openai.APITimeoutError(request=_request())
    client = FakeClient([timeout, timeout, timeout])
    with pytest.raises(PlannerError):
        _planner(client, max_retries=2).plan(REQUEST)
    assert len(client.responses.calls) == 3


@pytest.mark.parametrize(
    "response",
    [
        _response(_call("classify_ticket", "{not json")),
        _response(_call("classify_ticket", json.dumps(["list"]))),
        _response(SimpleNamespace(type="message", content="no tools")),
        SimpleNamespace(output=None),
    ],
)
def test_malformed_provider_responses_are_safe_errors(response):
    with pytest.raises(PlannerError):
        _planner(FakeClient([response])).plan(REQUEST)


def test_provider_error_message_does_not_leak_secrets():
    response = httpx2.Response(401, request=_request())
    error = openai.AuthenticationError(
        message="Incorrect key sk-test-SECRETVALUE123", response=response, body=None
    )
    with pytest.raises(PlannerError) as info:
        _planner(FakeClient([error])).plan(REQUEST)
    assert "SECRETVALUE" not in str(info.value)
