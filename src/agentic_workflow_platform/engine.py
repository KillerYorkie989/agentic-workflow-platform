"""Workflow engine: plans, executes, gates sensitive steps and persists every transition.

Invariants enforced here, not in the UI:
- Every state change is validated by the state machines and written in one transaction with its event.
- Approvals bind to the step's argument hash. Any change invalidates the approval.
- The executor refuses to run an approval-gated tool unless the approval is current.
- Side effects use idempotency keys. Ambiguous side effects are never retried automatically.
- Every session reads and writes only its own workflows.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from typing import Any

from agentic_workflow_platform.config import Budgets
from agentic_workflow_platform.errors import (
    AmbiguousSideEffectError,
    ApprovalError,
    ApprovalMismatchError,
    InvalidTransition,
    NotFoundError,
    PlatformError,
    PolicyViolation,
    RetryableToolError,
)
from agentic_workflow_platform.models import (
    ApprovalRecord,
    PlanRequest,
    StepRecord,
    ValidatedStep,
    WorkflowRecord,
)
from agentic_workflow_platform.planning.base import Planner
from agentic_workflow_platform.planning.openai_planner import safe_message
from agentic_workflow_platform.policy import PolicyEngine, redact
from agentic_workflow_platform.registry import ToolContext, ToolRegistry, ValidatedCall
from agentic_workflow_platform.states import (
    STEP_TERMINAL,
    WORKFLOW_TERMINAL,
    State,
    check_step_transition,
    check_workflow_transition,
)
from agentic_workflow_platform.store import Store
from agentic_workflow_platform.templates import TEMPLATES


def idempotency_key(workflow_id: str, step_id: str, tool: str, digest: str) -> str:
    return hashlib.sha256(f"{workflow_id}|{step_id}|{tool}|{digest}".encode()).hexdigest()


class WorkflowEngine:
    def __init__(
        self,
        store: Store,
        registry: ToolRegistry,
        planner: Planner,
        budgets: Budgets | None = None,
    ) -> None:
        self.store = store
        self.registry = registry
        self.planner = planner
        self.budgets = budgets or Budgets()
        self.policy = PolicyEngine(registry, self.budgets)

    # --- helpers ------------------------------------------------------------
    @staticmethod
    def _now() -> float:
        return time.time()

    def _owned(self, session_id: str, workflow_id: str) -> WorkflowRecord:
        wf = self.store.get_workflow(workflow_id)
        if wf is None or wf.session_id != session_id:
            raise NotFoundError("workflow not found in this session")
        return wf

    def _owned_step(self, session_id: str, step_id: str) -> tuple[StepRecord, WorkflowRecord]:
        step = self.store.get_step(step_id)
        if step is None:
            raise NotFoundError("step not found in this session")
        return step, self._owned(session_id, step.workflow_id)

    def _owned_approval(self, session_id: str, approval_id: str) -> ApprovalRecord:
        approval = self.store.get_approval(approval_id)
        if approval is None:
            raise NotFoundError("approval not found in this session")
        self._owned(session_id, approval.workflow_id)
        return approval

    def _set_workflow(self, workflow_id: str, target: State, message: str, **fields: Any) -> None:
        wf = self.store.get_workflow(workflow_id)
        assert wf is not None
        check_workflow_transition(wf.state, target)
        self.store.update_workflow(workflow_id, state=target, updated_at=self._now(), **fields)
        self.store.add_event(
            workflow_id, "workflow_state", message, payload={"from": wf.state.value, "to": target.value}
        )

    def _set_step(
        self, step_id: str, target: State, message: str, kind: str = "step_state", **fields: Any
    ) -> None:
        step = self.store.get_step(step_id)
        assert step is not None
        check_step_transition(step.state, target)
        self.store.update_step(step_id, state=target, updated_at=self._now(), **fields)
        self.store.add_event(
            step.workflow_id,
            kind,
            message,
            step_id=step_id,
            payload={"tool": step.tool, "from": step.state.value, "to": target.value},
        )

    def _fail_workflow(self, workflow_id: str, reason: str, message: str) -> None:
        self._set_workflow(workflow_id, State.FAILED, message, stop_reason=reason)

    # --- creation -----------------------------------------------------------
    def create(self, session_id: str, template_id: str, request_text: str) -> WorkflowRecord:
        template = TEMPLATES.get(template_id)
        if template is None:
            raise PlatformError("unknown workflow template")
        request_text = request_text.strip()[: self.budgets.max_request_chars] or template.example_request
        workflow_id = uuid.uuid4().hex
        now = self._now()
        result = None
        validated: list[ValidatedStep] = []
        failure: str | None = None
        try:
            result = self.planner.plan(PlanRequest(template_id=template_id, request_text=request_text))
            validated = self.policy.check_plan(result.steps)
        except Exception as exc:  # planner and policy errors are reported without raw details
            failure = safe_message(exc)
        with self.store.transaction():
            self.store.insert_workflow(
                WorkflowRecord(
                    id=workflow_id,
                    session_id=session_id,
                    template_id=template_id,
                    title=template.title,
                    request_text=request_text,
                    state=State.FAILED if failure else State.PENDING,
                    stop_reason="planning_failed" if failure else None,
                    planner=self.planner.name,
                    planner_model=self.planner.model,
                    tokens=result.tokens if result else 0,
                    created_at=now,
                    updated_at=now,
                )
            )
            for index, step in enumerate(validated):
                self.store.insert_step(
                    StepRecord(
                        id=uuid.uuid4().hex,
                        workflow_id=workflow_id,
                        index=index,
                        tool=step.tool,
                        arguments=step.arguments,
                        args_hash=step.args_hash,
                        state=State.PENDING,
                        updated_at=now,
                    )
                )
            self.store.add_event(
                workflow_id,
                "workflow_created",
                f"Plan with {len(validated)} steps",
                payload={"template": template_id, "planner": self.planner.name},
            )
            if failure:
                self.store.add_event(workflow_id, "planning_failed", failure)
        return self._owned(session_id, workflow_id)

    # --- queries ------------------------------------------------------------
    def get(self, session_id: str, workflow_id: str) -> WorkflowRecord:
        return self._owned(session_id, workflow_id)

    def list(self, session_id: str) -> list[WorkflowRecord]:
        return self.store.list_workflows(session_id)

    def steps(self, session_id: str, workflow_id: str) -> list[StepRecord]:
        self._owned(session_id, workflow_id)
        return self.store.list_steps(workflow_id)

    def pending_approvals(self, session_id: str) -> list[ApprovalRecord]:
        pending: list[ApprovalRecord] = []
        for wf in self.store.list_workflows(session_id):
            if wf.state == State.AWAITING_APPROVAL:
                pending.extend(a for a in self.store.list_approvals(wf.id) if a.state == "pending")
        return pending

    # --- execution ----------------------------------------------------------
    def run(self, session_id: str, workflow_id: str) -> WorkflowRecord:
        """Advance a running workflow until it completes, fails, or waits for approval."""
        wf = self._owned(session_id, workflow_id)
        if wf.state == State.PENDING:
            with self.store.transaction():
                self._set_workflow(workflow_id, State.RUNNING, "Workflow started")
        while True:
            wf = self._owned(session_id, workflow_id)
            if wf.state != State.RUNNING:
                return wf
            step = next((s for s in self.store.list_steps(workflow_id) if s.state not in STEP_TERMINAL), None)
            if step is None:
                self._finish(workflow_id)
                return self._owned(session_id, workflow_id)
            if step.state == State.AWAITING_APPROVAL:
                # A step awaiting a decision while the workflow runs happens only after amendment or recovery.
                with self.store.transaction():
                    self._set_workflow(workflow_id, State.AWAITING_APPROVAL, "Waiting for human approval")
                return self._owned(session_id, workflow_id)
            if step.state == State.PENDING:
                call = self._validated_call(step)
                if call is None:
                    return self._owned(session_id, workflow_id)
                if self.registry.requires_approval(call.tool, call.model):
                    with self.store.transaction():
                        self._request_approval(workflow_id, step)
                    return self._owned(session_id, workflow_id)
                with self.store.transaction():
                    self._set_step(step.id, State.RUNNING, "Step started", kind="step_started")
                approved = False
            else:  # APPROVED
                call = self._validated_call(step)
                if call is None:
                    return self._owned(session_id, workflow_id)
                if not self._approval_current(step, call):
                    # Stale approval: send the step back for review instead of executing it.
                    with self.store.transaction():
                        self._set_step(
                            step.id,
                            State.PENDING,
                            "Approval no longer current; re-review required",
                            kind="approval_invalidated",
                        )
                    continue
                with self.store.transaction():
                    self._set_step(step.id, State.RUNNING, "Approved step started", kind="step_started")
                approved = True
            if not self._execute(workflow_id, step, call, approved):
                return self._owned(session_id, workflow_id)

    def _validated_call(self, step: StepRecord) -> ValidatedCall | None:
        try:
            return self.registry.validate(step.tool, step.arguments)
        except PlatformError as exc:
            with self.store.transaction():
                if step.state != State.RUNNING:
                    self._set_step(step.id, State.RUNNING, "Validating step", kind="step_started")
                self._set_step(
                    step.id,
                    State.FAILED,
                    "Invalid step arguments",
                    kind="validation_failed",
                    error=safe_message(exc),
                )
                self._fail_workflow(step.workflow_id, "validation_failed", "Step failed validation")
            return None

    def _request_approval(self, workflow_id: str, step: StepRecord) -> None:
        approval_id = uuid.uuid4().hex
        self.store.insert_approval(
            ApprovalRecord(
                id=approval_id,
                workflow_id=workflow_id,
                step_id=step.id,
                args_hash=step.args_hash,
                state="pending",
                created_at=self._now(),
            )
        )
        self._set_step(
            step.id, State.AWAITING_APPROVAL, f"Approval requested for {step.tool}", kind="approval_requested"
        )
        self._set_workflow(workflow_id, State.AWAITING_APPROVAL, "Waiting for human approval")

    def _approval_current(self, step: StepRecord, call: ValidatedCall) -> bool:
        approval = self.store.latest_approval_for_step(step.id)
        return (
            approval is not None
            and approval.state == "approved"
            and approval.args_hash == step.args_hash == call.args_hash
        )

    def _execute(self, workflow_id: str, step: StepRecord, call: ValidatedCall, approved: bool) -> bool:
        """Run one step with bounded retries. Returns True when the step completed."""
        if self.registry.requires_approval(call.tool, call.model) and not approved:
            with self.store.transaction():
                self._set_step(
                    step.id,
                    State.FAILED,
                    "Approval missing at executor",
                    kind="approval_blocked",
                    error="approval missing",
                )
                self._fail_workflow(workflow_id, "approval_missing", "Executor refused unapproved action")
            return False
        side_effect = self.registry.is_side_effect(call.tool, call.model)
        key = idempotency_key(workflow_id, step.id, call.tool, call.args_hash) if side_effect else None
        max_attempts = 1 + self.budgets.max_retries
        attempt = 0
        while True:
            attempt += 1
            if key is not None:
                existing = self.store.get_side_effect(key)
                if existing is not None:
                    with self.store.transaction():
                        self.store.update_step(step.id, attempts=attempt, updated_at=self._now())
                        self._set_step(
                            step.id,
                            State.COMPLETED,
                            "Reused recorded side effect",
                            kind="side_effect_reused",
                            output_json=existing,
                        )
                    return True
            try:
                self.policy.check_tool_budget(self.store.count_tool_calls(workflow_id))
            except PolicyViolation as exc:
                with self.store.transaction():
                    self._set_step(
                        step.id,
                        State.FAILED,
                        safe_message(exc),
                        kind="budget_exhausted",
                        error=safe_message(exc),
                    )
                    self._fail_workflow(workflow_id, "budget_exhausted", "Tool call budget exhausted")
                return False
            try:
                output, duration = self.registry.execute(call, ToolContext(workflow_id, step.id, attempt))
                output = self.policy.bound_output(output)
            except RetryableToolError as exc:
                error = redact(str(exc))
                retry = attempt < max_attempts
                with self.store.transaction():
                    self.store.update_step(step.id, attempts=attempt, error=error, updated_at=self._now())
                    self.store.insert_tool_call(
                        workflow_id=workflow_id,
                        step_id=step.id,
                        attempt=attempt,
                        tool=call.tool,
                        args_hash=call.args_hash,
                        ok=False,
                        output=None,
                        error=error,
                        duration_ms=0.0,
                    )
                    self.store.add_event(
                        workflow_id,
                        "tool_retry" if retry else "tool_failed",
                        error,
                        step_id=step.id,
                        payload={"tool": call.tool, "attempt": attempt},
                    )
                    if not retry:
                        self._set_step(step.id, State.FAILED, "Retries exhausted", error=error)
                        self._fail_workflow(workflow_id, "retries_exhausted", "Retry budget exhausted")
                if retry:
                    continue
                return False
            except AmbiguousSideEffectError as exc:
                error = redact(str(exc))
                with self.store.transaction():
                    self.store.insert_tool_call(
                        workflow_id=workflow_id,
                        step_id=step.id,
                        attempt=attempt,
                        tool=call.tool,
                        args_hash=call.args_hash,
                        ok=False,
                        output=None,
                        error=error,
                        duration_ms=0.0,
                    )
                    self._set_step(
                        step.id,
                        State.FAILED,
                        "Ambiguous side effect; operator review required",
                        error=error,
                        ambiguous=True,
                        attempts=attempt,
                    )
                    self._fail_workflow(workflow_id, "ambiguous_side_effect", "Ambiguous side effect")
                return False
            except Exception as exc:  # non-retryable tool failure
                error = safe_message(exc)
                with self.store.transaction():
                    self.store.update_step(step.id, attempts=attempt, error=error, updated_at=self._now())
                    self.store.insert_tool_call(
                        workflow_id=workflow_id,
                        step_id=step.id,
                        attempt=attempt,
                        tool=call.tool,
                        args_hash=call.args_hash,
                        ok=False,
                        output=None,
                        error=error,
                        duration_ms=0.0,
                    )
                    self._set_step(step.id, State.FAILED, "Tool failed", error=error, attempts=attempt)
                    self._fail_workflow(workflow_id, "tool_error", "Tool failed without retry")
                return False
            with self.store.transaction():
                if key is not None:
                    self.store.put_side_effect(
                        idempotency_key=key,
                        workflow_id=workflow_id,
                        step_id=step.id,
                        tool=call.tool,
                        output=output,
                    )
                self.store.insert_tool_call(
                    workflow_id=workflow_id,
                    step_id=step.id,
                    attempt=attempt,
                    tool=call.tool,
                    args_hash=call.args_hash,
                    ok=True,
                    output=output,
                    error=None,
                    duration_ms=duration,
                )
                self._set_step(
                    step.id,
                    State.COMPLETED,
                    "Step completed",
                    kind="step_completed",
                    output_json=output,
                    attempts=attempt,
                    error=None,
                )
            return True

    def _finish(self, workflow_id: str) -> None:
        steps = self.store.list_steps(workflow_id)
        rejected = any(s.state == State.REJECTED for s in steps)
        with self.store.transaction():
            self._set_workflow(
                workflow_id,
                State.COMPLETED,
                "Workflow completed",
                outcome="rejected" if rejected else "success",
                stop_reason="approval_rejected" if rejected else "completed",
            )

    # --- approvals ----------------------------------------------------------
    def decide(
        self,
        session_id: str,
        approval_id: str,
        *,
        approve: bool,
        actor: str,
        reviewed_hash: str,
    ) -> WorkflowRecord:
        """Apply a reviewer decision. reviewed_hash is the argument digest the reviewer saw."""
        approval = self._owned_approval(session_id, approval_id)
        wf = self._owned(session_id, approval.workflow_id)
        if approval.state != "pending":
            raise ApprovalError(f"approval already {approval.state}")
        if wf.state != State.AWAITING_APPROVAL:
            raise ApprovalError("workflow is not awaiting approval")
        step = self.store.get_step(approval.step_id)
        assert step is not None
        if reviewed_hash != approval.args_hash or step.args_hash != approval.args_hash:
            with self.store.transaction():
                self.store.update_approval(approval_id, state="invalidated")
                self.store.add_event(
                    wf.id,
                    "approval_invalidated",
                    "Arguments changed after review; approval invalidated",
                    step_id=step.id,
                )
                self._set_step(step.id, State.PENDING, "Approval invalidated", kind="approval_invalidated")
                self._set_workflow(wf.id, State.RUNNING, "Approval invalidated; re-review required")
            raise ApprovalMismatchError("arguments changed since review; approval invalidated")
        now = self._now()
        with self.store.transaction():
            if approve:
                self.store.update_approval(approval_id, state="approved", decided_by=actor, decided_at=now)
                self._set_step(step.id, State.APPROVED, f"Approved by {actor}", kind="approval_granted")
                self._set_workflow(wf.id, State.RUNNING, "Approval granted")
            else:
                self.store.update_approval(approval_id, state="rejected", decided_by=actor, decided_at=now)
                self._set_step(step.id, State.REJECTED, f"Rejected by {actor}", kind="approval_rejected")
                for other in self.store.list_steps(wf.id):
                    if other.state not in STEP_TERMINAL:
                        self._set_step(other.id, State.CANCELLED, "Cancelled after rejection")
                self._set_workflow(
                    wf.id,
                    State.COMPLETED,
                    "Rejected; workflow closed without executing the action",
                    outcome="rejected",
                    stop_reason="approval_rejected",
                )
        return self._owned(session_id, wf.id)

    def amend_step(self, session_id: str, step_id: str, arguments: dict[str, Any]) -> WorkflowRecord:
        """Change a pending step's arguments. Any open approval for it is invalidated."""
        step, wf = self._owned_step(session_id, step_id)
        if step.state not in (State.PENDING, State.AWAITING_APPROVAL):
            raise InvalidTransition("step can no longer be amended")
        validated = self.policy.validate_arguments(step.tool, arguments)
        with self.store.transaction():
            open_approval = self.store.latest_approval_for_step(step.id)
            if open_approval is not None and open_approval.state == "pending":
                self.store.update_approval(open_approval.id, state="invalidated")
            self.store.replace_step_arguments(step.id, validated.arguments, validated.args_hash)
            self.store.add_event(
                wf.id,
                "step_amended",
                "Arguments amended; prior approval invalidated",
                step_id=step.id,
                payload={"args_hash": validated.args_hash},
            )
            if step.state == State.AWAITING_APPROVAL:
                self._set_step(step.id, State.PENDING, "Arguments amended")
            if wf.state == State.AWAITING_APPROVAL:
                self._set_workflow(wf.id, State.RUNNING, "Re-review required after amendment")
        return self._owned(session_id, wf.id)

    # --- control ------------------------------------------------------------
    def pause(self, session_id: str, workflow_id: str) -> WorkflowRecord:
        wf = self._owned(session_id, workflow_id)
        with self.store.transaction():
            self._set_workflow(workflow_id, State.PAUSED, "Paused by operator")
        return self._owned(session_id, wf.id)

    def resume(self, session_id: str, workflow_id: str) -> WorkflowRecord:
        wf = self._owned(session_id, workflow_id)
        ambiguous = [s for s in self.store.list_steps(workflow_id) if s.ambiguous]
        if ambiguous:
            raise InvalidTransition(
                "an ambiguous side effect needs operator review; cancel instead of resuming"
            )
        with self.store.transaction():
            self._set_workflow(workflow_id, State.RUNNING, "Resumed by operator")
        return self._owned(session_id, wf.id)

    def cancel(self, session_id: str, workflow_id: str) -> WorkflowRecord:
        wf = self._owned(session_id, workflow_id)
        if wf.state in WORKFLOW_TERMINAL:
            raise InvalidTransition("workflow is already finished")
        with self.store.transaction():
            for approval in self.store.list_approvals(workflow_id):
                if approval.state == "pending":
                    self.store.update_approval(approval.id, state="invalidated")
            for step in self.store.list_steps(workflow_id):
                if step.state not in STEP_TERMINAL:
                    self._set_step(step.id, State.CANCELLED, "Cancelled by operator")
            self._set_workflow(workflow_id, State.CANCELLED, "Cancelled by operator", stop_reason="cancelled")
        return self._owned(session_id, wf.id)

    def recover(self, session_id: str) -> list[str]:
        """Repair workflows interrupted mid-run, such as after a crash or restart.

        Reads re-run safely. A side effect with a recorded result is marked completed. A side effect
        without a record is marked ambiguous and is never retried automatically.
        """
        recovered: list[str] = []
        for wf in self.store.list_workflows(session_id):
            if wf.state != State.RUNNING:
                continue
            with self.store.transaction():
                for step in self.store.list_steps(wf.id):
                    if step.state != State.RUNNING:
                        continue
                    call = self.registry.validate(step.tool, step.arguments)
                    if self.registry.is_side_effect(call.tool, call.model):
                        key = idempotency_key(wf.id, step.id, call.tool, call.args_hash)
                        recorded = self.store.get_side_effect(key)
                        if recorded is not None:
                            self._set_step(
                                step.id,
                                State.COMPLETED,
                                "Recovered recorded side effect",
                                kind="recovery",
                                output_json=recorded,
                            )
                        else:
                            self._set_step(
                                step.id,
                                State.FAILED,
                                "Interrupted during a side effect; operator review required",
                                kind="recovery",
                                error="interrupted",
                                ambiguous=True,
                            )
                    else:
                        self._set_step(
                            step.id, State.PENDING, "Interrupted read reset for safe re-run", kind="recovery"
                        )
                self._set_workflow(
                    wf.id, State.PAUSED, "Recovered after interruption", stop_reason="interrupted"
                )
            recovered.append(wf.id)
        return recovered
