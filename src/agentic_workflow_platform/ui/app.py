"""Streamlit enterprise workflow console.

Every mutation runs inside an on_click callback. Reruns only render, so a rerun never re-executes a tool.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

import streamlit as st

from agentic_workflow_platform.config import load_settings
from agentic_workflow_platform.errors import ConfigError, PlatformError
from agentic_workflow_platform.models import StepRecord, WorkflowRecord
from agentic_workflow_platform.runtime import Runtime, open_runtime
from agentic_workflow_platform.states import State
from agentic_workflow_platform.templates import TEMPLATES
from agentic_workflow_platform.traces import metrics, trace_json

VIEWS = ["Console", "Dashboard", "Execution", "Approvals", "Audit & export"]

BADGE = {
    "completed": ("#0f7b3e", "#e6f6ec", "Completed"),
    "success": ("#0f7b3e", "#e6f6ec", "Success"),
    "failed": ("#b42318", "#fdecea", "Failed"),
    "rejected": ("#b54708", "#fef3e2", "Rejected"),
    "awaiting_approval": ("#7a4a00", "#fff4cc", "Awaiting approval"),
    "running": ("#1d4ed8", "#e8efff", "Running"),
    "approved": ("#0f6b6b", "#e2f5f5", "Approved"),
    "pending": ("#475467", "#eef1f5", "Pending"),
    "paused": ("#6927da", "#f1ebfd", "Paused"),
    "cancelled": ("#475467", "#eef1f5", "Cancelled"),
}

CSS = """
<style>
.block-container {padding-top: 4.5rem; max-width: 1280px;}
.awp-header {display:flex; align-items:center; justify-content:space-between; margin-bottom: .4rem;}
.awp-title {font-size: 1.6rem; font-weight: 650; color:#101828; letter-spacing:-0.01em;}
.awp-sub {color:#667085; font-size:.9rem;}
.awp-badge {display:inline-block; padding:2px 10px; border-radius:999px; font-size:.75rem; font-weight:600;}
.awp-card {border:1px solid #e4e7ec; border-radius:12px; padding:14px 16px; margin-bottom:10px;
  background:#fff;}
.awp-retry {color:#b54708; font-size:.8rem; font-weight:600;}
.awp-note {color:#475467; font-size:.8rem;}
.awp-mono {font-family: ui-monospace, Menlo, monospace; font-size:.8rem; color:#344054;}
</style>
"""


def badge(key: str) -> str:
    fg, bg, label = BADGE.get(key, BADGE["pending"])
    return f'<span class="awp-badge" style="color:{fg};background:{bg}">{label}</span>'


def _runtime() -> Runtime | None:
    if "runtime" not in st.session_state:
        try:
            settings = load_settings()
        except ConfigError as exc:
            st.error(f"Configuration error: {exc}")
            return None
        if "session_id" not in st.session_state:
            st.session_state.session_id = uuid.uuid4().hex
        st.session_state.runtime = open_runtime(settings, st.session_state.session_id)
        st.session_state.settings_mode = settings.mode
    return st.session_state.runtime


def _flash(kind: str, text: str) -> None:
    st.session_state.flash = (kind, text)


def _guard(action: Any, *args: Any, ok: str, **kwargs: Any) -> Any:
    try:
        result = action(*args, **kwargs)
    except PlatformError as exc:
        _flash("error", str(exc))
        return None
    _flash("success", ok)
    return result


# --- callbacks -------------------------------------------------------------
def cb_create(template_id: str, request_text: str) -> None:
    rt: Runtime = st.session_state.runtime
    wf = _guard(
        rt.engine.create,
        rt.session_id,
        template_id,
        request_text,
        ok="Workflow created. Open Execution to run it.",
    )
    if wf:
        st.session_state.selected_wf = wf.id
        st.session_state.workflow_picker = wf.id


def cb_run(workflow_id: str) -> None:
    rt: Runtime = st.session_state.runtime
    _guard(rt.engine.run, rt.session_id, workflow_id, ok="Run finished or waiting for review.")


def cb_decide(approval_id: str, reviewed_hash: str, approve: bool, workflow_id: str) -> None:
    rt: Runtime = st.session_state.runtime

    def decide_and_continue() -> None:
        rt.engine.decide(
            rt.session_id, approval_id, approve=approve, actor="console-reviewer", reviewed_hash=reviewed_hash
        )
        if approve:
            rt.engine.run(rt.session_id, workflow_id)

    _guard(decide_and_continue, ok="Decision recorded." if not approve else "Approved and continued.")


def cb_control(action: str, workflow_id: str) -> None:
    rt: Runtime = st.session_state.runtime
    handler = {"pause": rt.engine.pause, "resume": rt.engine.resume, "cancel": rt.engine.cancel}[action]
    _guard(handler, rt.session_id, workflow_id, ok=f"Workflow {action} requested.")


# --- views -----------------------------------------------------------------
def render_header(rt: Runtime) -> None:
    settings_mode = st.session_state.get("settings_mode", "demo")
    st.markdown(
        '<div class="awp-header"><div><div class="awp-title">Agentic Workflow Console</div>'
        '<div class="awp-sub">Governed synthetic business workflows with human approval gates</div></div>'
        f"<div>{badge('completed') if rt.provider_note is None else badge('paused')} "
        f'<span class="awp-mono">provider: {rt.provider_label}</span></div></div>',
        unsafe_allow_html=True,
    )
    if rt.provider_note:
        st.warning(f"Configured planner unavailable, using the offline mock planner. {rt.provider_note}")
    st.caption(
        f"Mode: {settings_mode}. All business data is synthetic. Every external action is simulated. "
        "This is a demonstration, not a production security boundary."
    )
    flash = st.session_state.pop("flash", None)
    if flash:
        kind, text = flash
        (st.success if kind == "success" else st.error)(text)


def render_console(rt: Runtime) -> None:
    st.subheader("Request a workflow")
    left, right = st.columns([1, 1])
    with left:
        template_id = st.selectbox(
            "Workflow template",
            list(TEMPLATES),
            format_func=lambda t: TEMPLATES[t].title,
            key="template_choice",
        )
        template = TEMPLATES[template_id]
        st.caption(template.description)
        request_text = st.text_area(
            "Request", value=template.example_request, key=f"request_{template_id}", height=90, max_chars=2000
        )
        st.button(
            "Create workflow",
            type="primary",
            key="create_workflow",
            on_click=cb_create,
            args=(template_id, request_text),
        )
    with right:
        st.markdown("**Scenario guide (offline, deterministic)**")
        for item in TEMPLATES.values():
            st.markdown(f"- **{item.title}**: {item.description}")
        st.markdown(
            '<div class="awp-note">Approvals are bound to the exact arguments reviewed. '
            "Changing arguments invalidates approval.</div>",
            unsafe_allow_html=True,
        )


def _sync_picker() -> None:
    st.session_state.selected_wf = st.session_state.workflow_picker


def picker(rt: Runtime) -> WorkflowRecord | None:
    """Single workflow picker shared by every tab. Rendered once, so its widget key stays unique."""
    workflows = rt.engine.list(rt.session_id)
    if not workflows:
        return None
    ids = [w.id for w in workflows]
    if st.session_state.get("selected_wf") not in ids:
        st.session_state.selected_wf = ids[0]
    if st.session_state.get("workflow_picker") not in ids:
        st.session_state.workflow_picker = st.session_state.selected_wf
    st.selectbox(
        "Selected workflow",
        ids,
        format_func=lambda i: next(w.title for w in workflows if w.id == i) + f" · {i[:8]}",
        key="workflow_picker",
        on_change=_sync_picker,
    )
    return next(w for w in workflows if w.id == st.session_state.selected_wf)


def render_dashboard(rt: Runtime) -> None:
    workflows = rt.engine.list(rt.session_id)
    st.subheader("Execution dashboard")
    if not workflows:
        st.info("No workflows yet. Create one in the Console tab.")
        return
    counts = {s: sum(1 for w in workflows if w.state == s) for s in State}
    cols = st.columns(5)
    cols[0].metric("Workflows", len(workflows))
    cols[1].metric("Completed", counts[State.COMPLETED])
    cols[2].metric("Awaiting approval", counts[State.AWAITING_APPROVAL])
    cols[3].metric("Failed", counts[State.FAILED])
    tool_calls = sum(metrics(rt.store, w.id).get("tool_calls", 0) for w in workflows)
    cols[4].metric("Tool calls", tool_calls)
    st.dataframe(
        [
            {
                "Workflow": w.title,
                "State": w.state.value,
                "Outcome": w.outcome or "",
                "Steps": metrics(rt.store, w.id).get("step_count", 0),
                "Tool calls": metrics(rt.store, w.id).get("tool_calls", 0),
                "Retries": metrics(rt.store, w.id).get("retries", 0),
                "Tokens": metrics(rt.store, w.id).get("tokens", 0),
                "Duration (s)": metrics(rt.store, w.id).get("duration_seconds", 0),
            }
            for w in workflows
        ],
        hide_index=True,
        use_container_width=True,
    )


def render_execution(rt: Runtime, wf: WorkflowRecord | None) -> None:
    if wf is None:
        st.info("Create a workflow first.")
        return
    st.markdown(f"#### {wf.title} {badge(wf.state.value)}", unsafe_allow_html=True)
    if wf.stop_reason:
        st.caption(f"Stop reason: {wf.stop_reason}")
    controls = st.columns(4)
    terminal = wf.state in (State.COMPLETED, State.FAILED, State.CANCELLED)
    controls[0].button(
        "Run",
        key="run_wf",
        disabled=terminal or wf.state == State.AWAITING_APPROVAL,
        on_click=cb_run,
        args=(wf.id,),
    )
    controls[1].button(
        "Pause",
        key="pause_wf",
        disabled=terminal or wf.state == State.PAUSED,
        on_click=cb_control,
        args=("pause", wf.id),
    )
    controls[2].button(
        "Resume",
        key="resume_wf",
        disabled=wf.state != State.PAUSED,
        on_click=cb_control,
        args=("resume", wf.id),
    )
    controls[3].button(
        "Cancel", key="cancel_wf", disabled=terminal, on_click=cb_control, args=("cancel", wf.id)
    )

    m = metrics(rt.store, wf.id)
    cols = st.columns(6)
    cols[0].metric("Duration (s)", m.get("duration_seconds", 0))
    cols[1].metric("Steps", f"{m.get('completed_steps', 0)}/{m.get('step_count', 0)}")
    cols[2].metric("Tool calls", m.get("tool_calls", 0))
    cols[3].metric("Retries", m.get("retries", 0))
    cols[4].metric("Approvals", m.get("approvals", 0))
    cols[5].metric("Tokens", m.get("tokens", 0), help=m.get("token_basis"))

    st.markdown("**Step timeline**")
    for step in rt.store.list_steps(wf.id):
        render_step(step)


def render_step(step: StepRecord) -> None:
    with st.container(border=True):
        head = st.columns([3, 2, 2])
        head[0].markdown(f"**{step.index + 1}. `{step.tool}`**")
        head[1].markdown(badge(step.state.value), unsafe_allow_html=True)
        retry_note = (
            f'<span class="awp-retry">Retried · {step.attempts} attempts</span>' if step.attempts > 1 else ""
        )
        if step.ambiguous:
            retry_note += ' <span class="awp-retry">Ambiguous side effect: operator review required</span>'
        head[2].markdown(retry_note or '<span class="awp-note">Single attempt</span>', unsafe_allow_html=True)
        left, right = st.columns(2)
        with left:
            st.caption("Validated input")
            st.json(step.arguments, expanded=False)
        with right:
            st.caption("Output")
            if step.output is not None:
                st.json(step.output, expanded=False)
            elif step.error:
                st.error(step.error)
            else:
                st.markdown('<span class="awp-note">No output yet</span>', unsafe_allow_html=True)


def render_approvals(rt: Runtime) -> None:
    st.subheader("Human approval queue")
    pending = rt.engine.pending_approvals(rt.session_id)
    if not pending:
        st.info("No approvals waiting. Sensitive actions appear here before they run.")
        return
    for approval in pending:
        step = rt.store.get_step(approval.step_id)
        assert step is not None
        with st.container(border=True):
            st.markdown(f"**{step.tool}** {badge('awaiting_approval')}", unsafe_allow_html=True)
            st.caption(
                f"Bound to argument digest `{approval.args_hash[:16]}`. "
                "Changing arguments invalidates this approval."
            )
            st.json(step.arguments, expanded=True)
            cols = st.columns([1, 1, 4])
            cols[0].button(
                "Approve",
                key=f"approve_{approval.id}",
                type="primary",
                on_click=cb_decide,
                args=(approval.id, approval.args_hash, True, approval.workflow_id),
            )
            cols[1].button(
                "Reject",
                key=f"reject_{approval.id}",
                on_click=cb_decide,
                args=(approval.id, approval.args_hash, False, approval.workflow_id),
            )


def render_audit(rt: Runtime, wf: WorkflowRecord | None) -> None:
    st.subheader("Audit trail and export")
    if wf is None:
        st.info("No workflow selected.")
        return
    outcome = wf.outcome or "in progress"
    st.markdown(
        f"**{wf.title}** {badge(wf.state.value)} "
        f'<span class="awp-note">Outcome: {outcome} · Stop reason: {wf.stop_reason or "none"}</span>',
        unsafe_allow_html=True,
    )
    events = rt.store.list_events(wf.id)
    st.dataframe(
        [
            {
                "#": e.seq,
                "Event": e.kind,
                "Step": (e.step_id or "")[:8],
                "Message": e.message,
                "Time": time.strftime("%H:%M:%S", time.localtime(e.created_at)),
            }
            for e in events
        ],
        hide_index=True,
        use_container_width=True,
    )
    calls = rt.store.list_tool_calls(wf.id)
    st.markdown("**Tool calls**")
    st.dataframe(
        [
            {
                "Attempt": c.attempt,
                "Tool": c.tool,
                "OK": c.ok,
                "ms": round(c.duration_ms, 2),
                "Error": c.error or "",
            }
            for c in calls
        ],
        hide_index=True,
        use_container_width=True,
    )
    st.download_button(
        "Export sanitized trace (JSON)",
        data=trace_json(rt.store, wf.id),
        file_name=f"trace-{wf.id[:8]}.json",
        mime="application/json",
        key="export_trace",
    )


def main() -> None:
    st.set_page_config(page_title="Agentic Workflow Console", page_icon=None, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    rt = _runtime()
    if rt is None:
        st.stop()
    render_header(rt)
    selected = picker(rt)
    view = st.radio(
        "View",
        VIEWS,
        horizontal=True,
        key="active_view",
        label_visibility="collapsed",
    )
    if view == "Console":
        render_console(rt)
    elif view == "Dashboard":
        render_dashboard(rt)
    elif view == "Execution":
        render_execution(rt, selected)
    elif view == "Approvals":
        render_approvals(rt)
    else:
        render_audit(rt, selected)


__all__ = ["main"]
