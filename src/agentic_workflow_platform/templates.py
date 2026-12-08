"""Workflow templates. Each maps request text to a proposed plan using synthetic identifiers."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

Proposal = list[tuple[str, dict[str, object]]]


def _find(pattern: str, text: str, default: str) -> str:
    match = re.search(pattern, text)
    return match.group(0) if match else default


def _support(text: str) -> Proposal:
    customer = _find(r"CUST-\d{4}", text, "CUST-1001")
    ticket = _find(r"TKT-\d{4}", text, "TKT-2001")
    return [
        ("customer_lookup", {"customer_id": customer}),
        ("classify_ticket", {"ticket_id": ticket}),
        ("draft_response", {"ticket_id": ticket, "tone": "empathetic"}),
        (
            "send_notification",
            {
                "recipient_id": customer,
                "channel": "email",
                "message_key": "ticket_update",
                "reference_id": ticket,
            },
        ),
    ]


def _onboarding(text: str) -> Proposal:
    employee = _find(r"EMP-\d{4}", text, "EMP-3001")
    return [
        ("validate_employee_record", {"employee_id": employee}),
        ("generate_onboarding_checklist", {"employee_id": employee}),
        ("prepare_access_request", {"employee_id": employee, "systems": ["crm", "wiki"], "grant": True}),
    ]


def _media(text: str) -> Proposal:
    order = _find(r"ORD-\d{4}", text, "ORD-4001")
    asset = "AST-5001" if order == "ORD-4001" else "AST-5002"
    return [
        ("lookup_media_order", {"order_id": order}),
        ("validate_asset_metadata", {"asset_id": asset}),
        ("prioritize_orders", {"order_ids": ["ORD-4001", "ORD-4002"]}),
        ("route_exception", {"order_id": order, "exceptions": ["missing_metadata"], "queue": "media_ops"}),
    ]


def _resilient(text: str) -> Proposal:
    ticket = _find(r"TKT-\d{4}", text, "TKT-2002")
    return [
        ("customer_lookup", {"customer_id": "CUST-1004"}),
        ("classify_ticket", {"ticket_id": ticket}),
        ("draft_response", {"ticket_id": ticket, "tone": "concise"}),
    ]


def _escalation(text: str) -> Proposal:
    ticket = _find(r"TKT-\d{4}", text, "TKT-2001")
    return [
        ("classify_ticket", {"ticket_id": ticket}),
        (
            "escalate_ticket",
            {
                "ticket_id": ticket,
                "team": "billing_tier2",
                "reason": "Possible duplicate charge needs specialist review",
            },
        ),
    ]


@dataclass(frozen=True)
class WorkflowTemplate:
    id: str
    title: str
    description: str
    example_request: str
    build: Callable[[str], Proposal]


TEMPLATES: dict[str, WorkflowTemplate] = {
    t.id: t
    for t in [
        WorkflowTemplate(
            "customer_support",
            "Customer support resolution",
            "Look up a customer, classify and draft a reply, then send an approved notice.",
            "Resolve ticket TKT-2001 for CUST-1001",
            _support,
        ),
        WorkflowTemplate(
            "employee_onboarding",
            "Employee onboarding",
            "Validate a record, build a checklist and prepare an access grant for approval.",
            "Onboard EMP-3001",
            _onboarding,
        ),
        WorkflowTemplate(
            "media_order_exception",
            "Media order exception",
            "Check order and asset metadata, rank the queue and route exceptions for review.",
            "Process ORD-4001",
            _media,
        ),
        WorkflowTemplate(
            "resilient_lookup",
            "Recoverable failure and retry",
            "A customer lookup times out once, is retried within budget, and then succeeds.",
            "Resolve TKT-2002 for CUST-1004",
            _resilient,
        ),
        WorkflowTemplate(
            "sensitive_escalation",
            "Sensitive escalation",
            "Classify a billing ticket and propose an escalation that a reviewer may reject.",
            "Escalate TKT-2001",
            _escalation,
        ),
    ]
}


def get_template(template_id: str) -> WorkflowTemplate:
    if template_id not in TEMPLATES:
        raise KeyError(f"unknown template {template_id}")
    return TEMPLATES[template_id]
