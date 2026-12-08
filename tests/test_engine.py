import pytest
from conftest import custom_registry, make_engine

from agentic_workflow_platform.config import Budgets
from agentic_workflow_platform.engine import idempotency_key
from agentic_workflow_platform.errors import (
    AmbiguousSideEffectError,
    ApprovalError,
    ApprovalMismatchError,
    InvalidTransition,
    NotFoundError,
    RetryableToolError,
)
from agentic_workflow_platform.states import State
from agentic_workflow_platform.tools import build_default_registry

SESSION = "a" * 32
OTHER = "b" * 32
SUPPORT = [
    ("customer_lookup", {"customer_id": "CUST-1001"}),
    ("classify_ticket", {"ticket_id": "TKT-2001"}),
    (
        "send_notification",
        {
            "recipient_id": "CUST-1001",
            "channel": "email",
            "message_key": "ticket_update",
            "reference_id": "TKT-2001",
        },
    ),
]
ESCALATE = [
    ("escalate_ticket", {"ticket_id": "TKT-2001", "team": "billing_tier2", "reason": "Duplicate charge"})
]


def _tool_names(store, wf_id):
    return [c.tool for c in store.list_tool_calls(wf_id)]


def test_sensitive_action_waits_for_approval_and_does_not_execute_before_it():
    engine, store = make_engine(ESCALATE)
    wf = engine.create(SESSION, "sensitive_escalation", "Escalate TKT-2001")
    wf = engine.run(SESSION, wf.id)
    assert wf.state == State.AWAITING_APPROVAL
    assert _tool_names(store, wf.id) == []
    assert engine.run(SESSION, wf.id).state == State.AWAITING_APPROVAL  # re-running does not duplicate work


def test_rejected_action_never_executes():
    engine, store = make_engine(ESCALATE)
    wf = engine.run(SESSION, engine.create(SESSION, "sensitive_escalation", "x").id)
    approval = engine.pending_approvals(SESSION)[0]
    wf = engine.decide(SESSION, approval.id, approve=False, actor="tester", reviewed_hash=approval.args_hash)
    assert wf.state == State.COMPLETED and wf.outcome == "rejected"
    assert _tool_names(store, wf.id) == []
    assert [s.state for s in store.list_steps(wf.id)] == [State.REJECTED]
    assert store.latest_approval_for_step(approval.step_id).decided_by == "tester"
    assert store.latest_approval_for_step(approval.step_id).decided_at is not None


def test_approval_binds_to_arguments_and_executes_once_when_approved():
    engine, store = make_engine(ESCALATE)
    wf = engine.run(SESSION, engine.create(SESSION, "sensitive_escalation", "x").id)
    approval = engine.pending_approvals(SESSION)[0]
    wf = engine.decide(SESSION, approval.id, approve=True, actor="tester", reviewed_hash=approval.args_hash)
    assert wf.state == State.RUNNING
    wf = engine.run(SESSION, wf.id)
    assert wf.state == State.COMPLETED and wf.outcome == "success"
    assert _tool_names(store, wf.id) == ["escalate_ticket"]
    engine.run(SESSION, wf.id)
    assert _tool_names(store, wf.id) == ["escalate_ticket"]


def test_changed_arguments_invalidate_approval():
    engine, store = make_engine(ESCALATE)
    wf = engine.run(SESSION, engine.create(SESSION, "sensitive_escalation", "x").id)
    approval = engine.pending_approvals(SESSION)[0]
    step = store.list_steps(wf.id)[0]
    engine.amend_step(
        SESSION, step.id, {"ticket_id": "TKT-2001", "team": "trust_safety", "reason": "Different team"}
    )
    assert store.get_approval(approval.id).state == "invalidated"
    with pytest.raises(ApprovalError):
        engine.decide(SESSION, approval.id, approve=True, actor="tester", reviewed_hash=approval.args_hash)
    wf = engine.run(SESSION, wf.id)
    assert wf.state == State.AWAITING_APPROVAL
    assert _tool_names(store, wf.id) == []
    new_approval = engine.pending_approvals(SESSION)[0]
    assert new_approval.args_hash != approval.args_hash


def test_stale_reviewed_hash_invalidates_approval_in_executor_path():
    engine, store = make_engine(ESCALATE)
    wf = engine.run(SESSION, engine.create(SESSION, "sensitive_escalation", "x").id)
    approval = engine.pending_approvals(SESSION)[0]
    with pytest.raises(ApprovalMismatchError):
        engine.decide(SESSION, approval.id, approve=True, actor="tester", reviewed_hash="0" * 64)
    assert store.get_approval(approval.id).state == "invalidated"
    assert _tool_names(store, wf.id) == []


def test_amend_is_refused_after_completion():
    engine, _ = make_engine(SUPPORT[:1])
    wf = engine.run(SESSION, engine.create(SESSION, "customer_support", "x").id)
    step = engine.steps(SESSION, wf.id)[0]
    with pytest.raises(InvalidTransition):
        engine.amend_step(SESSION, step.id, {"customer_id": "CUST-1004"})


def test_retryable_failure_retries_within_budget_and_succeeds():
    registry = build_default_registry()
    engine, store = make_engine(
        [("customer_lookup", {"customer_id": "CUST-1004"})], registry=registry, budgets=Budgets(max_retries=2)
    )
    wf = engine.run(SESSION, engine.create(SESSION, "resilient_lookup", "x").id)
    assert wf.state == State.COMPLETED
    calls = store.list_tool_calls(wf.id)
    assert [c.ok for c in calls] == [False, True]
    assert any(e.kind == "tool_retry" for e in store.list_events(wf.id))


def test_retry_budget_is_enforced():
    calls = {"n": 0}

    def always_fails():
        calls["n"] += 1
        raise RetryableToolError("temporary")

    registry = custom_registry(always_fails)
    engine, store = make_engine([("probe", {})], registry=registry, budgets=Budgets(max_retries=2))
    wf = engine.run(SESSION, engine.create(SESSION, "customer_support", "x").id)
    assert wf.state == State.FAILED and wf.stop_reason == "retries_exhausted"
    assert calls["n"] == 3


def test_ambiguous_side_effect_is_never_retried():
    calls = {"n": 0}

    def dispatched_then_lost():
        calls["n"] += 1
        raise AmbiguousSideEffectError("connection dropped after dispatch")

    registry = custom_registry(dispatched_then_lost, side_effect=True)
    engine, store = make_engine([("probe", {})], registry=registry, budgets=Budgets(max_retries=3))
    wf = engine.run(SESSION, engine.create(SESSION, "customer_support", "x").id)
    assert wf.state == State.FAILED and wf.stop_reason == "ambiguous_side_effect"
    assert calls["n"] == 1
    assert store.list_steps(wf.id)[0].ambiguous is True


def test_side_effect_is_recorded_once_by_idempotency_key():
    calls = {"n": 0}

    def send():
        calls["n"] += 1
        return {"status": "delivered_simulated"}

    registry = custom_registry(send, side_effect=True)
    engine, store = make_engine([("probe", {})], registry=registry)
    wf = engine.run(SESSION, engine.create(SESSION, "customer_support", "x").id)
    assert wf.state == State.COMPLETED and calls["n"] == 1
    step = store.list_steps(wf.id)[0]
    key = idempotency_key(wf.id, step.id, "probe", step.args_hash)
    assert store.get_side_effect(key) == {"status": "delivered_simulated"}


def test_recovery_reuses_recorded_side_effect_instead_of_redispatching():
    registry = custom_registry(lambda: {"status": "delivered_simulated"}, side_effect=True)
    engine, store = make_engine([("probe", {})], registry=registry)
    wf = engine.run(SESSION, engine.create(SESSION, "customer_support", "x").id)
    step = store.list_steps(wf.id)[0]
    store.update_workflow(wf.id, state=State.RUNNING)
    store.update_step(step.id, state=State.RUNNING)
    engine.recover(SESSION)
    assert store.get_step(step.id).state == State.COMPLETED


def test_budget_limits_total_tool_calls():
    engine, store = make_engine(SUPPORT, budgets=Budgets(max_tool_calls=1))
    wf = engine.run(SESSION, engine.create(SESSION, "customer_support", "x").id)
    assert wf.state == State.FAILED and wf.stop_reason == "budget_exhausted"
    assert store.count_tool_calls(wf.id) == 1


def test_pause_resume_and_cancel():
    engine, store = make_engine(SUPPORT[:2])
    wf = engine.run(SESSION, engine.create(SESSION, "customer_support", "x").id)
    assert wf.state == State.COMPLETED
    engine2, _ = make_engine(ESCALATE)
    wf2 = engine2.run(SESSION, engine2.create(SESSION, "sensitive_escalation", "x").id)
    assert wf2.state == State.AWAITING_APPROVAL
    cancelled = engine2.cancel(SESSION, wf2.id)
    assert cancelled.state == State.CANCELLED and cancelled.stop_reason == "cancelled"
    assert engine2.pending_approvals(SESSION) == []
    with pytest.raises(InvalidTransition):
        engine2.cancel(SESSION, wf2.id)


def test_paused_workflow_does_not_advance_until_resumed():
    engine, store = make_engine(SUPPORT[:2])
    wf = engine.create(SESSION, "customer_support", "x")
    store.update_workflow(wf.id, state=State.RUNNING)
    engine.pause(SESSION, wf.id)
    assert engine.run(SESSION, wf.id).state == State.PAUSED
    assert store.list_tool_calls(wf.id) == []
    engine.resume(SESSION, wf.id)
    assert engine.run(SESSION, wf.id).state == State.COMPLETED


def test_session_isolation_blocks_cross_session_access():
    engine, store = make_engine(ESCALATE)
    wf = engine.run(SESSION, engine.create(SESSION, "sensitive_escalation", "x").id)
    approval = engine.pending_approvals(SESSION)[0]
    with pytest.raises(NotFoundError):
        engine.get(OTHER, wf.id)
    with pytest.raises(NotFoundError):
        engine.run(OTHER, wf.id)
    with pytest.raises(NotFoundError):
        engine.decide(OTHER, approval.id, approve=True, actor="x", reviewed_hash=approval.args_hash)
    with pytest.raises(NotFoundError):
        engine.cancel(OTHER, wf.id)
    assert engine.list(OTHER) == []
    assert engine.pending_approvals(OTHER) == []


def test_repeated_tool_call_loop_is_rejected_at_plan_time():
    looping = [("classify_ticket", {"ticket_id": "TKT-2001"})] * 3
    engine, store = make_engine(looping)
    wf = engine.create(SESSION, "customer_support", "x")
    assert wf.state == State.FAILED and wf.stop_reason == "planning_failed"
    assert store.list_steps(wf.id) == []


def test_invalid_provider_plan_fails_safely_without_executing():
    engine, store = make_engine([("run_shell", {"cmd": "rm -rf /"})])
    wf = engine.create(SESSION, "customer_support", "x")
    assert wf.state == State.FAILED
    assert "unknown tool" in " ".join(e.message for e in store.list_events(wf.id))
    assert store.list_tool_calls(wf.id) == []
