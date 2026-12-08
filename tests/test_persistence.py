import pytest

from agentic_workflow_platform.config import Settings
from agentic_workflow_platform.engine import WorkflowEngine
from agentic_workflow_platform.errors import InvalidTransition, NotFoundError
from agentic_workflow_platform.models import ApprovalRecord
from agentic_workflow_platform.planning.mock import MockPlanner
from agentic_workflow_platform.policy import redact
from agentic_workflow_platform.runtime import open_runtime, session_database_path
from agentic_workflow_platform.states import State
from agentic_workflow_platform.store import Store
from agentic_workflow_platform.tools import build_default_registry
from agentic_workflow_platform.traces import export_trace, trace_json

S1 = "1" * 32
S2 = "2" * 32


def _settings(tmp_path, mode="demo"):
    return Settings(
        provider="mock",
        mode=mode,
        data_dir=tmp_path,
        openai_model=None,
        openai_timeout_seconds=5,
        openai_max_retries=1,
    )


def test_state_survives_restart_and_is_recovered(tmp_path):
    path = tmp_path / "local.sqlite"
    store = Store(path)
    engine = WorkflowEngine(store, build_default_registry(), MockPlanner())
    wf = engine.create("local", "customer_support", "Resolve TKT-2001 for CUST-1001")
    store.close()

    # Simulate a crash mid-run: the workflow and its first read step are left RUNNING on disk.
    store = Store(path)
    store.update_workflow(wf.id, state=State.RUNNING)
    first_step = store.list_steps(wf.id)[0]
    store.update_step(first_step.id, state=State.RUNNING)
    store.close()

    store = Store(path)
    engine = WorkflowEngine(store, build_default_registry(), MockPlanner())
    assert engine.recover("local") == [wf.id]
    recovered = engine.get("local", wf.id)
    assert recovered.state == State.PAUSED and recovered.stop_reason == "interrupted"
    assert store.get_step(first_step.id).state == State.PENDING  # reads are reset for safe re-run
    engine.resume("local", wf.id)
    # After resume, the run continues and stops at the approval gate for send_notification.
    assert engine.run("local", wf.id).state == State.AWAITING_APPROVAL
    store.close()


def test_interrupted_side_effect_without_record_is_ambiguous_and_blocks_resume(tmp_path):
    store = Store(tmp_path / "x.sqlite")
    engine = WorkflowEngine(store, build_default_registry(), MockPlanner())
    wf = engine.create(S1, "customer_support", "Resolve TKT-2001 for CUST-1001")
    store.update_workflow(wf.id, state=State.RUNNING)
    notify = [s for s in store.list_steps(wf.id) if s.tool == "send_notification"][0]
    store.update_step(notify.id, state=State.RUNNING)
    engine.recover(S1)
    step = store.get_step(notify.id)
    assert step.state == State.FAILED and step.ambiguous is True
    store.update_workflow(wf.id, state=State.PAUSED)
    with pytest.raises(InvalidTransition):
        engine.resume(S1, wf.id)


def test_demo_sessions_use_separate_database_files(tmp_path):
    settings = _settings(tmp_path)
    a = session_database_path(settings, S1)
    b = session_database_path(settings, S2)
    assert a != b and a.parent == b.parent == tmp_path / "sessions"


def test_invalid_session_identifier_is_rejected(tmp_path):
    with pytest.raises(NotFoundError):
        session_database_path(_settings(tmp_path), "../../etc/passwd")


def test_public_sessions_cannot_see_each_others_workflows(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    runtime_a = open_runtime(settings, S1, env={})
    runtime_b = open_runtime(settings, S2, env={})
    wf = runtime_a.engine.create(S1, "customer_support", "Resolve TKT-2001 for CUST-1001")
    assert runtime_b.engine.list(S2) == []
    with pytest.raises(NotFoundError):
        runtime_b.engine.get(S2, wf.id)
    runtime_a.close()
    runtime_b.close()


def test_local_mode_shares_one_durable_database(tmp_path):
    settings = _settings(tmp_path, mode="local")
    rt = open_runtime(settings, S1, env={})
    wf = rt.engine.create(rt.session_id, "employee_onboarding", "Onboard EMP-3001")
    rt.close()
    again = open_runtime(settings, S2, env={})
    assert again.session_id == "local"
    assert again.engine.get("local", wf.id).id == wf.id
    again.close()
    assert (tmp_path / "local.sqlite").exists()


def test_approval_records_store_decision_timestamp(tmp_path):
    store = Store(":memory:")
    engine = WorkflowEngine(store, build_default_registry(), MockPlanner())
    engine.run(S1, engine.create(S1, "employee_onboarding", "Onboard EMP-3001").id)
    approval = engine.pending_approvals(S1)[0]
    assert isinstance(approval, ApprovalRecord) and approval.decided_at is None
    engine.decide(S1, approval.id, approve=True, actor="reviewer", reviewed_hash=approval.args_hash)
    decided = store.get_approval(approval.id)
    assert decided.state == "approved" and decided.decided_by == "reviewer" and decided.decided_at


def test_secrets_are_redacted_from_persisted_errors():
    text = redact("failed with key sk-proj-ABCDEF123456 and Bearer abc.def")
    assert "sk-proj" not in text and "abc.def" not in text


def test_trace_export_is_sanitized_and_excludes_session_identifiers():
    store = Store(":memory:")
    engine = WorkflowEngine(store, build_default_registry(), MockPlanner())
    wf = engine.run(S1, engine.create(S1, "resilient_lookup", "Resolve TKT-2002 for CUST-1004").id)
    trace = export_trace(store, wf.id)
    text = trace_json(store, wf.id)
    assert S1 not in text
    assert "session_id" not in text
    assert trace["workflow"]["state"] == "completed"
    assert trace["metrics"]["retries"] == 1
    assert trace["metrics"]["token_basis"].startswith("estimated")
