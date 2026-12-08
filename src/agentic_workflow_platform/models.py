"""Typed domain models. Records mirror SQLite rows; proposals are untrusted planner output."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agentic_workflow_platform.states import State


def args_hash(arguments: dict[str, Any]) -> str:
    """Stable digest of canonical JSON arguments. Approvals bind to this value."""
    canonical = json.dumps(arguments, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ProposedStep(BaseModel):
    """A tool call as proposed by a planner. Untrusted until validated by policy."""

    model_config = ConfigDict(extra="forbid")

    tool: str = Field(min_length=1, max_length=64)
    arguments: dict[str, Any] = Field(default_factory=dict)


class PlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    template_id: str
    request_text: str


class PlanResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    steps: list[ProposedStep]
    planner: str
    model: str | None = None
    tokens: int = 0


class ValidatedStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool: str
    arguments: dict[str, Any]
    args_hash: str


class WorkflowRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    session_id: str
    template_id: str
    title: str
    request_text: str
    state: State
    outcome: str | None = None
    stop_reason: str | None = None
    planner: str
    planner_model: str | None = None
    tokens: int = 0
    created_at: float
    updated_at: float


class StepRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    workflow_id: str
    index: int
    tool: str
    arguments: dict[str, Any]
    args_hash: str
    state: State
    attempts: int = 0
    output: dict[str, Any] | None = None
    error: str | None = None
    ambiguous: bool = False
    updated_at: float


class ApprovalRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    workflow_id: str
    step_id: str
    args_hash: str
    state: str  # pending | approved | rejected | invalidated
    decided_by: str | None = None
    decided_at: float | None = None
    created_at: float


class ToolCallRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int
    workflow_id: str
    step_id: str
    attempt: int
    tool: str
    args_hash: str
    ok: bool
    output: dict[str, Any] | None = None
    error: str | None = None
    duration_ms: float
    created_at: float


class EventRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seq: int
    workflow_id: str
    kind: str
    step_id: str | None = None
    message: str
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: float
