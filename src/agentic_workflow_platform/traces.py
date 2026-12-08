"""Sanitized execution traces and metrics. Output contains no session identifiers or secrets."""

from __future__ import annotations

import json
from typing import Any

from agentic_workflow_platform.policy import redact
from agentic_workflow_platform.store import Store

SCHEMA_VERSION = 1


def _clean(value: Any) -> Any:
    if isinstance(value, str):
        return redact(value, limit=500)
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def metrics(store: Store, workflow_id: str) -> dict[str, Any]:
    wf = store.get_workflow(workflow_id)
    if wf is None:
        return {}
    steps = store.list_steps(workflow_id)
    calls = store.list_tool_calls(workflow_id)
    events = store.list_events(workflow_id)
    return {
        "duration_seconds": round(max(0.0, wf.updated_at - wf.created_at), 3),
        "step_count": len(steps),
        "completed_steps": sum(1 for s in steps if s.state.value == "completed"),
        "tool_calls": len(calls),
        "retries": sum(1 for e in events if e.kind == "tool_retry"),
        "approvals": len(store.list_approvals(workflow_id)),
        "tokens": wf.tokens,
        "token_basis": "estimated (mock planner)" if wf.planner == "mock" else "provider usage",
    }


def export_trace(store: Store, workflow_id: str) -> dict[str, Any]:
    """Build the JSON export. Raw provider payloads and session identifiers are never included."""
    wf = store.get_workflow(workflow_id)
    if wf is None:
        raise KeyError("workflow not found")
    return _clean(
        {
            "schema_version": SCHEMA_VERSION,
            "workflow": {
                "id": wf.id,
                "template_id": wf.template_id,
                "title": wf.title,
                "request": wf.request_text,
                "state": wf.state.value,
                "outcome": wf.outcome,
                "stop_reason": wf.stop_reason,
                "planner": wf.planner,
                "planner_model": wf.planner_model,
            },
            "metrics": metrics(store, workflow_id),
            "steps": [
                {
                    "index": s.index,
                    "tool": s.tool,
                    "state": s.state.value,
                    "arguments": s.arguments,
                    "attempts": s.attempts,
                    "output": s.output,
                    "error": s.error,
                    "ambiguous": s.ambiguous,
                }
                for s in store.list_steps(workflow_id)
            ],
            "approvals": [
                {
                    "id": a.id,
                    "step_id": a.step_id,
                    "state": a.state,
                    "args_hash": a.args_hash,
                    "decided_by": a.decided_by,
                    "decided_at": a.decided_at,
                }
                for a in store.list_approvals(workflow_id)
            ],
            "tool_calls": [
                {
                    "attempt": c.attempt,
                    "tool": c.tool,
                    "ok": c.ok,
                    "duration_ms": round(c.duration_ms, 2),
                    "error": c.error,
                    "output": c.output,
                }
                for c in store.list_tool_calls(workflow_id)
            ],
            "events": [
                {
                    "seq": e.seq,
                    "kind": e.kind,
                    "step_id": e.step_id,
                    "message": e.message,
                    "payload": e.payload,
                }
                for e in store.list_events(workflow_id)
            ],
        }
    )


def trace_json(store: Store, workflow_id: str) -> str:
    return json.dumps(export_trace(store, workflow_id), indent=2, sort_keys=True, default=str)
