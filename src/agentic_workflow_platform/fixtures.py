"""Synthetic business fixtures. Every name, identifier and domain here is fictional."""

from __future__ import annotations

from types import MappingProxyType
from typing import Any

CUSTOMERS: dict[str, dict[str, Any]] = {
    "CUST-1001": {
        "name": "Synthetic Customer Alpha",
        "plan": "Basic",
        "status": "active",
        "contact": "alpha@synthetic.example",
    },
    "CUST-1004": {
        "name": "Synthetic Customer Delta",
        "plan": "Pro",
        "status": "active",
        "contact": "delta@synthetic.example",
        # Simulated transient upstream timeouts on these attempt numbers (1-based).
        "fail_attempts": [1],
    },
}

TICKETS: dict[str, dict[str, Any]] = {
    "TKT-2001": {
        "customer_id": "CUST-1001",
        "text": "I was charged twice this month and need a refund for the duplicate.",
    },
    "TKT-2002": {
        "customer_id": "CUST-1004",
        "text": "The password reset login link never arrives when I try to sign in.",
    },
}

EMPLOYEES: dict[str, dict[str, Any]] = {
    "EMP-3001": {
        "name": "Synthetic Employee One",
        "role": "Support Specialist",
        "start_date": "2026-12-14",
        "manager_id": "EMP-3900",
        "cost_center": "CC-410",
        "email": "employee-one@synthetic.example",
    },
}

ORDERS: dict[str, dict[str, Any]] = {
    "ORD-4001": {"asset_id": "AST-5001", "due_date": "2026-12-10", "priority": "rush", "queue": "media_ops"},
    "ORD-4002": {
        "asset_id": "AST-5002",
        "due_date": "2026-12-20",
        "priority": "standard",
        "queue": "media_ops",
    },
}

ASSETS: dict[str, dict[str, Any]] = {
    "AST-5001": {
        "title": "Synthetic Launch Spot",
        "fields": {"codec": "h264", "duration_seconds": None, "language": "en"},
    },
    "AST-5002": {
        "title": "Synthetic Brand Film",
        "fields": {"codec": "prores", "duration_seconds": 30, "language": "en"},
    },
}

NOTIFICATION_BODIES: dict[str, str] = {
    "ticket_update": "Synthetic update: your support ticket has a new status.",
    "onboarding_welcome": "Synthetic welcome: your onboarding checklist is ready.",
    "order_exception": "Synthetic notice: a media order needs an exception review.",
}


class Fixtures:
    """Read-only view over the synthetic dataset. Tools never mutate fixtures."""

    def __init__(self) -> None:
        self.customers = MappingProxyType(CUSTOMERS)
        self.tickets = MappingProxyType(TICKETS)
        self.employees = MappingProxyType(EMPLOYEES)
        self.orders = MappingProxyType(ORDERS)
        self.assets = MappingProxyType(ASSETS)


SYNTHETIC = Fixtures()
