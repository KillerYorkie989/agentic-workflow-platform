from __future__ import annotations

from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from agentic_workflow_platform.config import Budgets, load_settings
from agentic_workflow_platform.errors import ConfigError, PlannerError
from agentic_workflow_platform.models import PlanRequest, ProposedStep
from agentic_workflow_platform.planning import build_planner
from agentic_workflow_platform.planning.anthropic_planner import AnthropicPlanner
from agentic_workflow_platform.policy import PolicyEngine
from agentic_workflow_platform.tools import build_default_registry

REQUEST = PlanRequest(template_id="customer_support", request_text="Resolve TKT-2001")


def _request():
    return httpx2.Request("POST", "https://api.example.test/v1/messages")


class FakeMessages:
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
        self.messages = FakeMessages(outcomes)


def _tool_use(name, arguments, block_id="toolu_1"):
    return SimpleNamespace(type="tool_use", id=block_id, name=name, input=arguments)


def _response(*blocks, input_tokens=30, output_tokens=12, stop_reason="tool_use"):
    return SimpleNamespace(
        content=list(blocks),
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
    )


def _planner(client, max_retries=2):
    return AnthropicPlanner(
        client,
        model="example-claude-model",
        registry=build_default_registry(),
        timeout_seconds=5,
        max_retries=max_retries,
        max_tokens=1024,
        max_steps=12,
        max_request_chars=2000,
        sleep=lambda _s: None,
    )


# --- configuration ----------------------------------------------------------


def test_no_default_anthropic_model_identifier():
    with pytest.raises(ConfigError):
        load_settings({"AWP_PROVIDER": "anthropic"})


def test_anthropic_provider_without_key_is_a_config_error():
    settings = load_settings({"AWP_PROVIDER": "anthropic", "AWP_ANTHROPIC_MODEL": "example"})
    with pytest.raises(ConfigError):
        build_planner(settings, build_default_registry(), {})


def test_anthropic_provider_with_key_builds_the_anthropic_planner():
    settings = load_settings({"AWP_PROVIDER": "anthropic", "AWP_ANTHROPIC_MODEL": "example"})
    planner = build_planner(settings, build_default_registry(), {"ANTHROPIC_API_KEY": "sk-ant-test"})
    assert isinstance(planner, AnthropicPlanner)
    assert planner.name == "anthropic" and planner.model == "example"


@pytest.mark.parametrize(
    "env",
    [
        {"AWP_ANTHROPIC_TIMEOUT_SECONDS": "0"},
        {"AWP_ANTHROPIC_TIMEOUT_SECONDS": "abc"},
        {"AWP_ANTHROPIC_MAX_RETRIES": "9"},
        {"AWP_ANTHROPIC_MAX_TOKENS": "10"},
    ],
)
def test_invalid_anthropic_settings_are_rejected(env):
    with pytest.raises(ConfigError):
        load_settings(env)


def test_anthropic_tool_definitions_cover_the_registry():
    registry = build_default_registry()
    tools = registry.anthropic_tools()
    assert [tool["name"] for tool in tools] == registry.names()
    assert all(tool["input_schema"]["type"] == "object" and tool["description"] for tool in tools)


# --- planning ---------------------------------------------------------------


def test_anthropic_planner_forces_tool_use_with_timeout_and_token_cap():
    client = FakeClient([_response(_tool_use("classify_ticket", {"ticket_id": "TKT-2001"}))])
    result = _planner(client).plan(REQUEST)
    sent = client.messages.calls[0]
    assert sent["model"] == "example-claude-model" and sent["timeout"] == 5
    assert sent["max_tokens"] == 1024
    assert sent["tool_choice"]["type"] == "any"
    assert sent["messages"][0]["role"] == "user" and "TKT-2001" in sent["messages"][0]["content"]
    assert result.steps == [ProposedStep(tool="classify_ticket", arguments={"ticket_id": "TKT-2001"})]
    assert result.tokens == 42 and result.model == "example-claude-model"


def test_anthropic_planner_collects_parallel_tool_calls_and_ignores_text():
    client = FakeClient(
        [
            _response(
                SimpleNamespace(type="text", text="Here is the plan."),
                _tool_use("customer_lookup", {"customer_id": "CUST-1001"}, "toolu_1"),
                _tool_use("classify_ticket", {"ticket_id": "TKT-2001"}, "toolu_2"),
            )
        ]
    )
    steps = _planner(client).plan(REQUEST).steps
    assert [step.tool for step in steps] == ["customer_lookup", "classify_ticket"]
    assert PolicyEngine(build_default_registry(), Budgets()).check_plan(steps)


def test_anthropic_planner_retries_transient_errors_then_succeeds():
    timeout = anthropic.APITimeoutError(request=_request())
    client = FakeClient([timeout, _response(_tool_use("classify_ticket", {"ticket_id": "TKT-2001"}))])
    assert _planner(client, max_retries=2).plan(REQUEST).steps
    assert len(client.messages.calls) == 2


def test_anthropic_planner_stops_after_bounded_retries():
    timeout = anthropic.APITimeoutError(request=_request())
    client = FakeClient([timeout, timeout, timeout])
    with pytest.raises(PlannerError):
        _planner(client, max_retries=2).plan(REQUEST)
    assert len(client.messages.calls) == 3


@pytest.mark.parametrize(
    "response",
    [
        _response(_tool_use("classify_ticket", ["list"])),
        _response(_tool_use(None, {"ticket_id": "TKT-2001"})),
        _response(SimpleNamespace(type="text", text="no tools")),
        _response(_tool_use("classify_ticket", {"ticket_id": "TKT-2001"}), stop_reason="max_tokens"),
        SimpleNamespace(content=None),
    ],
)
def test_malformed_anthropic_responses_are_safe_errors(response):
    with pytest.raises(PlannerError):
        _planner(FakeClient([response])).plan(REQUEST)


def test_anthropic_error_message_does_not_leak_secrets():
    response = httpx2.Response(401, request=_request())
    error = anthropic.AuthenticationError(
        message="invalid x-api-key sk-ant-SECRETVALUE123", response=response, body=None
    )
    with pytest.raises(PlannerError) as info:
        _planner(FakeClient([error])).plan(REQUEST)
    assert "SECRETVALUE" not in str(info.value)
