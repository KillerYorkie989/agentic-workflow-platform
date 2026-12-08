"""SQLite persistence. All queries are parameterized; multi-row updates run in one transaction."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from agentic_workflow_platform.models import (
    ApprovalRecord,
    EventRecord,
    StepRecord,
    ToolCallRecord,
    WorkflowRecord,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS workflows (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    template_id TEXT NOT NULL,
    title TEXT NOT NULL,
    request_text TEXT NOT NULL,
    state TEXT NOT NULL,
    outcome TEXT,
    stop_reason TEXT,
    planner TEXT NOT NULL,
    planner_model TEXT,
    tokens INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_workflows_session ON workflows(session_id, created_at);
CREATE TABLE IF NOT EXISTS steps (
    id TEXT PRIMARY KEY,
    workflow_id TEXT NOT NULL REFERENCES workflows(id),
    idx INTEGER NOT NULL,
    tool TEXT NOT NULL,
    arguments_json TEXT NOT NULL,
    args_hash TEXT NOT NULL,
    state TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    output_json TEXT,
    error TEXT,
    ambiguous INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL,
    UNIQUE (workflow_id, idx)
);
CREATE TABLE IF NOT EXISTS approvals (
    id TEXT PRIMARY KEY,
    workflow_id TEXT NOT NULL REFERENCES workflows(id),
    step_id TEXT NOT NULL REFERENCES steps(id),
    args_hash TEXT NOT NULL,
    state TEXT NOT NULL,
    decided_by TEXT,
    decided_at REAL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS tool_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workflow_id TEXT NOT NULL REFERENCES workflows(id),
    step_id TEXT NOT NULL REFERENCES steps(id),
    attempt INTEGER NOT NULL,
    tool TEXT NOT NULL,
    args_hash TEXT NOT NULL,
    ok INTEGER NOT NULL,
    output_json TEXT,
    error TEXT,
    duration_ms REAL NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS side_effects (
    idempotency_key TEXT PRIMARY KEY,
    workflow_id TEXT NOT NULL,
    step_id TEXT NOT NULL,
    tool TEXT NOT NULL,
    output_json TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    workflow_id TEXT NOT NULL REFERENCES workflows(id),
    kind TEXT NOT NULL,
    step_id TEXT,
    message TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_workflow ON events(workflow_id, seq);
"""

_WORKFLOW_FIELDS = {"state", "outcome", "stop_reason", "tokens", "updated_at"}
_STEP_FIELDS = {"state", "attempts", "output_json", "error", "ambiguous", "updated_at"}
_APPROVAL_FIELDS = {"state", "decided_by", "decided_at"}


def _load(row: sqlite3.Row | None, *json_fields: str) -> dict[str, Any] | None:
    if row is None:
        return None
    data = dict(row)
    for field in json_fields:
        raw = data.pop(f"{field}_json", None)
        data[field] = json.loads(raw) if raw is not None else None
    return data


class Store:
    """One Store wraps one SQLite file. Demo sessions get their own file, so data never mixes."""

    def __init__(self, path: str | Path) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(SCHEMA)
        self._depth = 0

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        if self._depth:
            self._depth += 1
            try:
                yield
            finally:
                self._depth -= 1
            return
        self._conn.execute("BEGIN IMMEDIATE")
        self._depth = 1
        try:
            yield
            self._conn.execute("COMMIT")
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        finally:
            self._depth = 0

    def _one(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Row | None:
        return self._conn.execute(sql, params).fetchone()

    def _all(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        return self._conn.execute(sql, params).fetchall()

    # Workflows -------------------------------------------------------------
    def insert_workflow(self, record: WorkflowRecord) -> None:
        self._conn.execute(
            "INSERT INTO workflows (id, session_id, template_id, title, request_text, state, outcome,"
            " stop_reason, planner, planner_model, tokens, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                record.id,
                record.session_id,
                record.template_id,
                record.title,
                record.request_text,
                record.state.value,
                record.outcome,
                record.stop_reason,
                record.planner,
                record.planner_model,
                record.tokens,
                record.created_at,
                record.updated_at,
            ),
        )

    def update_workflow(self, workflow_id: str, **fields: Any) -> None:
        if not set(fields) <= _WORKFLOW_FIELDS:
            raise ValueError("unsupported workflow field")
        assignments = ", ".join(f"{name} = ?" for name in fields)
        values = [v.value if hasattr(v, "value") else v for v in fields.values()]
        self._conn.execute(f"UPDATE workflows SET {assignments} WHERE id = ?", (*values, workflow_id))

    def get_workflow(self, workflow_id: str) -> WorkflowRecord | None:
        row = _load(self._one("SELECT * FROM workflows WHERE id = ?", (workflow_id,)))
        return WorkflowRecord.model_validate(row) if row else None

    def list_workflows(self, session_id: str) -> list[WorkflowRecord]:
        rows = self._all(
            "SELECT * FROM workflows WHERE session_id = ? ORDER BY created_at DESC, id", (session_id,)
        )
        return [WorkflowRecord.model_validate(dict(r)) for r in rows]

    # Steps -----------------------------------------------------------------
    def insert_step(self, record: StepRecord) -> None:
        self._conn.execute(
            "INSERT INTO steps (id, workflow_id, idx, tool, arguments_json, args_hash, state,"
            " attempts, output_json, error, ambiguous, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                record.id,
                record.workflow_id,
                record.index,
                record.tool,
                json.dumps(record.arguments),
                record.args_hash,
                record.state.value,
                record.attempts,
                None,
                record.error,
                int(record.ambiguous),
                record.updated_at,
            ),
        )

    def update_step(self, step_id: str, **fields: Any) -> None:
        if not set(fields) <= _STEP_FIELDS:
            raise ValueError("unsupported step field")
        if "output_json" in fields and isinstance(fields["output_json"], dict):
            fields["output_json"] = json.dumps(fields["output_json"], default=str)
        if "ambiguous" in fields:
            fields["ambiguous"] = int(bool(fields["ambiguous"]))
        assignments = ", ".join(f"{name} = ?" for name in fields)
        values = [v.value if hasattr(v, "value") else v for v in fields.values()]
        self._conn.execute(f"UPDATE steps SET {assignments} WHERE id = ?", (*values, step_id))

    def replace_step_arguments(self, step_id: str, arguments: dict[str, Any], args_hash: str) -> None:
        self._conn.execute(
            "UPDATE steps SET arguments_json = ?, args_hash = ? WHERE id = ?",
            (json.dumps(arguments), args_hash, step_id),
        )

    def _step(self, row: sqlite3.Row | None) -> StepRecord | None:
        data = _load(row, "arguments", "output")
        if data is None:
            return None
        data["index"] = data.pop("idx")
        data["ambiguous"] = bool(data["ambiguous"])
        return StepRecord.model_validate(data)

    def get_step(self, step_id: str) -> StepRecord | None:
        return self._step(self._one("SELECT * FROM steps WHERE id = ?", (step_id,)))

    def list_steps(self, workflow_id: str) -> list[StepRecord]:
        rows = self._all("SELECT * FROM steps WHERE workflow_id = ? ORDER BY idx", (workflow_id,))
        return [s for s in (self._step(r) for r in rows) if s is not None]

    # Approvals -------------------------------------------------------------
    def insert_approval(self, record: ApprovalRecord) -> None:
        self._conn.execute(
            "INSERT INTO approvals (id, workflow_id, step_id, args_hash, state, decided_by,"
            " decided_at, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                record.id,
                record.workflow_id,
                record.step_id,
                record.args_hash,
                record.state,
                record.decided_by,
                record.decided_at,
                record.created_at,
            ),
        )

    def update_approval(self, approval_id: str, **fields: Any) -> None:
        if not set(fields) <= _APPROVAL_FIELDS:
            raise ValueError("unsupported approval field")
        assignments = ", ".join(f"{name} = ?" for name in fields)
        self._conn.execute(
            f"UPDATE approvals SET {assignments} WHERE id = ?", (*fields.values(), approval_id)
        )

    def get_approval(self, approval_id: str) -> ApprovalRecord | None:
        row = self._one("SELECT * FROM approvals WHERE id = ?", (approval_id,))
        return ApprovalRecord.model_validate(dict(row)) if row else None

    def latest_approval_for_step(self, step_id: str) -> ApprovalRecord | None:
        row = self._one(
            "SELECT * FROM approvals WHERE step_id = ? ORDER BY created_at DESC, id DESC LIMIT 1",
            (step_id,),
        )
        return ApprovalRecord.model_validate(dict(row)) if row else None

    def list_approvals(self, workflow_id: str) -> list[ApprovalRecord]:
        rows = self._all(
            "SELECT * FROM approvals WHERE workflow_id = ? ORDER BY created_at, id", (workflow_id,)
        )
        return [ApprovalRecord.model_validate(dict(r)) for r in rows]

    # Tool calls and side effects ------------------------------------------
    def insert_tool_call(
        self,
        *,
        workflow_id: str,
        step_id: str,
        attempt: int,
        tool: str,
        args_hash: str,
        ok: bool,
        output: dict[str, Any] | None,
        error: str | None,
        duration_ms: float,
    ) -> None:
        self._conn.execute(
            "INSERT INTO tool_calls (workflow_id, step_id, attempt, tool, args_hash, ok, output_json,"
            " error, duration_ms, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                workflow_id,
                step_id,
                attempt,
                tool,
                args_hash,
                int(ok),
                json.dumps(output, default=str) if output is not None else None,
                error,
                duration_ms,
                time.time(),
            ),
        )

    def list_tool_calls(self, workflow_id: str) -> list[ToolCallRecord]:
        rows = self._all("SELECT * FROM tool_calls WHERE workflow_id = ? ORDER BY id", (workflow_id,))
        out = []
        for row in rows:
            data = _load(row, "output")
            data["ok"] = bool(data["ok"])
            out.append(ToolCallRecord.model_validate(data))
        return out

    def count_tool_calls(self, workflow_id: str) -> int:
        row = self._one("SELECT COUNT(*) AS n FROM tool_calls WHERE workflow_id = ?", (workflow_id,))
        return int(row["n"]) if row else 0

    def get_side_effect(self, idempotency_key: str) -> dict[str, Any] | None:
        row = _load(
            self._one("SELECT output_json FROM side_effects WHERE idempotency_key = ?", (idempotency_key,)),
            "output",
        )
        return row["output"] if row else None

    def put_side_effect(
        self, *, idempotency_key: str, workflow_id: str, step_id: str, tool: str, output: dict[str, Any]
    ) -> None:
        self._conn.execute(
            "INSERT INTO side_effects (idempotency_key, workflow_id, step_id, tool, output_json,"
            " created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (idempotency_key, workflow_id, step_id, tool, json.dumps(output, default=str), time.time()),
        )

    # Events ----------------------------------------------------------------
    def add_event(
        self,
        workflow_id: str,
        kind: str,
        message: str,
        step_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        self._conn.execute(
            "INSERT INTO events (workflow_id, kind, step_id, message, payload_json, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (workflow_id, kind, step_id, message, json.dumps(payload or {}, default=str), time.time()),
        )

    def list_events(self, workflow_id: str) -> list[EventRecord]:
        rows = self._all("SELECT * FROM events WHERE workflow_id = ? ORDER BY seq", (workflow_id,))
        return [EventRecord.model_validate(_load(r, "payload")) for r in rows]
