import pytest

from agentic_workflow_platform.errors import RetryableToolError, ValidationFailure
from agentic_workflow_platform.registry import ToolContext, strict_schema
from agentic_workflow_platform.tools import build_default_registry

SAMPLES = {
    "customer_lookup": {"customer_id": "CUST-1001"},
    "classify_ticket": {"ticket_id": "TKT-2001"},
    "draft_response": {"ticket_id": "TKT-2001", "tone": "concise"},
    "escalate_ticket": {"ticket_id": "TKT-2001", "team": "billing_tier2", "reason": "Duplicate charge"},
    "validate_employee_record": {"employee_id": "EMP-3001"},
    "generate_onboarding_checklist": {"employee_id": "EMP-3001"},
    "prepare_access_request": {"employee_id": "EMP-3001", "systems": ["crm"], "grant": False},
    "lookup_media_order": {"order_id": "ORD-4001"},
    "validate_asset_metadata": {"asset_id": "AST-5001"},
    "prioritize_orders": {"order_ids": ["ORD-4002", "ORD-4001"]},
    "route_exception": {"order_id": "ORD-4001", "exceptions": [], "queue": "media_ops"},
    "send_notification": {
        "recipient_id": "CUST-1001",
        "channel": "email",
        "message_key": "ticket_update",
        "reference_id": "TKT-2001",
    },
}


def test_registry_exposes_exactly_the_twelve_tools():
    assert sorted(SAMPLES) == build_default_registry().names()


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_every_tool_validates_and_executes_on_synthetic_data(name):
    registry = build_default_registry()
    call = registry.validate(name, SAMPLES[name])
    output, duration = registry.execute(call, ToolContext("wf", "step", 1))
    assert isinstance(output, dict) and output
    assert duration >= 0


def test_unknown_tool_is_rejected():
    with pytest.raises(ValidationFailure):
        build_default_registry().validate("run_shell", {})


def test_sensitive_tools_declare_approval_rules():
    registry = build_default_registry()
    for name, args in [
        ("escalate_ticket", SAMPLES["escalate_ticket"]),
        ("send_notification", SAMPLES["send_notification"]),
    ]:
        call = registry.validate(name, args)
        assert registry.requires_approval(name, call.model)
    grant = registry.validate("prepare_access_request", {**SAMPLES["prepare_access_request"], "grant": True})
    assert registry.requires_approval("prepare_access_request", grant.model)
    no_grant = registry.validate("prepare_access_request", SAMPLES["prepare_access_request"])
    assert not registry.requires_approval("prepare_access_request", no_grant.model)
    exception = registry.validate(
        "route_exception", {**SAMPLES["route_exception"], "exceptions": ["missing"]}
    )
    assert registry.requires_approval("route_exception", exception.model)
    clean = registry.validate("route_exception", SAMPLES["route_exception"])
    assert not registry.requires_approval("route_exception", clean.model)


def test_customer_lookup_fails_transiently_on_first_attempt_only():
    registry = build_default_registry()
    call = registry.validate("customer_lookup", {"customer_id": "CUST-1004"})
    with pytest.raises(RetryableToolError):
        registry.execute(call, ToolContext("wf", "s", 1))
    output, _ = registry.execute(call, ToolContext("wf", "s", 2))
    assert output["customer_id"] == "CUST-1004"


def test_asset_metadata_validation_reports_missing_fields():
    registry = build_default_registry()
    call = registry.validate("validate_asset_metadata", {"asset_id": "AST-5001"})
    output, _ = registry.execute(call, ToolContext("wf", "s", 1))
    assert output["valid"] is False and output["missing_fields"] == ["duration_seconds"]


def test_openai_schemas_are_strict_and_bounded():
    schemas = build_default_registry().openai_tools()
    assert len(schemas) == 12
    for schema in schemas:
        params = schema["parameters"]
        assert params["additionalProperties"] is False
        assert set(params["required"]) == set(params["properties"])
        assert "pattern" not in str(params)


def test_strict_schema_strips_unsupported_keywords():
    cleaned = strict_schema({"type": "object", "properties": {"x": {"type": "string", "pattern": "a"}}})
    assert "pattern" not in cleaned["properties"]["x"]
    assert cleaned["additionalProperties"] is False
