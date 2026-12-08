"""The twelve synthetic business tools. Pure functions over read-only synthetic fixtures.

Side effects are simulated: nothing leaves the process. Recoverable failures are raised as
RetryableToolError, and only before a simulated dispatch.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from agentic_workflow_platform.errors import RetryableToolError, ToolError
from agentic_workflow_platform.fixtures import NOTIFICATION_BODIES, SYNTHETIC, Fixtures
from agentic_workflow_platform.registry import ToolContext, ToolRegistry, ToolSpec

CustomerId = Annotated[str, StringConstraints(pattern=r"^CUST-\d{4}$")]
TicketId = Annotated[str, StringConstraints(pattern=r"^TKT-\d{4}$")]
EmployeeId = Annotated[str, StringConstraints(pattern=r"^EMP-\d{4}$")]
OrderId = Annotated[str, StringConstraints(pattern=r"^ORD-\d{4}$")]
AssetId = Annotated[str, StringConstraints(pattern=r"^AST-\d{4}$")]
Reason = Annotated[str, StringConstraints(min_length=3, max_length=200)]
Label = Annotated[str, StringConstraints(min_length=1, max_length=40)]


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CustomerLookupArgs(_Args):
    customer_id: CustomerId


class ClassifyTicketArgs(_Args):
    ticket_id: TicketId


class DraftResponseArgs(_Args):
    ticket_id: TicketId
    tone: Literal["empathetic", "concise"]


class EscalateTicketArgs(_Args):
    ticket_id: TicketId
    team: Literal["billing_tier2", "technical_tier2", "trust_safety"]
    reason: Reason


class ValidateEmployeeArgs(_Args):
    employee_id: EmployeeId


class OnboardingChecklistArgs(_Args):
    employee_id: EmployeeId


class AccessRequestArgs(_Args):
    employee_id: EmployeeId
    systems: list[Literal["crm", "analytics", "wiki"]] = Field(min_length=1, max_length=3)
    grant: bool


class LookupMediaOrderArgs(_Args):
    order_id: OrderId


class ValidateAssetArgs(_Args):
    asset_id: AssetId


class PrioritizeOrdersArgs(_Args):
    order_ids: list[OrderId] = Field(min_length=1, max_length=20)


class RouteExceptionArgs(_Args):
    order_id: OrderId
    exceptions: list[Label] = Field(max_length=5)
    queue: Literal["media_ops", "rights_review"]


class SendNotificationArgs(_Args):
    recipient_id: Annotated[str, StringConstraints(pattern=r"^(CUST|EMP)-\d{4}$")]
    channel: Literal["email", "sms"]
    message_key: Literal["ticket_update", "onboarding_welcome", "order_exception"]
    reference_id: Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}-\d{4}$")]


def _category(text: str) -> tuple[str, str, list[str]]:
    lowered = text.lower()
    if any(word in lowered for word in ("charged", "refund", "invoice", "billing")):
        return "billing", "high", [w for w in ("charged", "refund") if w in lowered]
    if any(word in lowered for word in ("password", "login", "sign in")):
        return "access", "medium", [w for w in ("password", "login") if w in lowered]
    return "general", "low", []


def _customer_lookup(args: CustomerLookupArgs, ctx: ToolContext, fx: Fixtures) -> dict:
    record = fx.customers.get(args.customer_id)
    if record is None:
        raise ToolError("customer not found in synthetic dataset")
    if ctx.attempt in record.get("fail_attempts", []):
        raise RetryableToolError("simulated transient upstream timeout; no data returned")
    return {"customer_id": args.customer_id, **{k: v for k, v in record.items() if k != "fail_attempts"}}


def _classify(args: ClassifyTicketArgs, fx: Fixtures) -> dict:
    ticket = fx.tickets.get(args.ticket_id)
    if ticket is None:
        raise ToolError("ticket not found in synthetic dataset")
    category, priority, keywords = _category(ticket["text"])
    return {"ticket_id": args.ticket_id, "category": category, "priority": priority, "keywords": keywords}


def _draft(args: DraftResponseArgs, fx: Fixtures) -> dict:
    ticket = fx.tickets.get(args.ticket_id)
    if ticket is None:
        raise ToolError("ticket not found in synthetic dataset")
    category, _, _ = _category(ticket["text"])
    opener = "We are sorry for the trouble. " if args.tone == "empathetic" else ""
    body = f"{opener}Synthetic reply for a {category} request: we are reviewing ticket {args.ticket_id}."
    return {"ticket_id": args.ticket_id, "tone": args.tone, "draft": body}


def _escalate(args: EscalateTicketArgs, fx: Fixtures) -> dict:
    if args.ticket_id not in fx.tickets:
        raise ToolError("ticket not found in synthetic dataset")
    return {"ticket_id": args.ticket_id, "team": args.team, "status": "escalated", "reason": args.reason}


def _validate_employee(args: ValidateEmployeeArgs, fx: Fixtures) -> dict:
    record = fx.employees.get(args.employee_id)
    if record is None:
        raise ToolError("employee not found in synthetic dataset")
    required = ("name", "role", "start_date", "manager_id", "cost_center", "email")
    missing = [field for field in required if not record.get(field)]
    return {"employee_id": args.employee_id, "valid": not missing, "missing_fields": missing}


def _checklist(args: OnboardingChecklistArgs, fx: Fixtures) -> dict:
    record = fx.employees.get(args.employee_id)
    if record is None:
        raise ToolError("employee not found in synthetic dataset")
    items = [
        "Confirm start date",
        "Issue synthetic laptop",
        "Complete security training",
        f"Meet manager {record['manager_id']}",
    ]
    return {"employee_id": args.employee_id, "checklist": items}


def _access_request(args: AccessRequestArgs, fx: Fixtures) -> dict:
    if args.employee_id not in fx.employees:
        raise ToolError("employee not found in synthetic dataset")
    systems = sorted(set(args.systems))
    status = "granted_simulated" if args.grant else "prepared"
    return {"employee_id": args.employee_id, "systems": systems, "status": status}


def _lookup_order(args: LookupMediaOrderArgs, fx: Fixtures) -> dict:
    order = fx.orders.get(args.order_id)
    if order is None:
        raise ToolError("media order not found in synthetic dataset")
    return {"order_id": args.order_id, **order}


def _validate_asset(args: ValidateAssetArgs, fx: Fixtures) -> dict:
    asset = fx.assets.get(args.asset_id)
    if asset is None:
        raise ToolError("asset not found in synthetic dataset")
    missing = sorted(k for k, v in asset["fields"].items() if v in (None, ""))
    return {"asset_id": args.asset_id, "valid": not missing, "missing_fields": missing}


def _prioritize(args: PrioritizeOrdersArgs, fx: Fixtures) -> dict:
    unknown = [oid for oid in args.order_ids if oid not in fx.orders]
    if unknown:
        raise ToolError("one or more media orders not found in synthetic dataset")
    rank = {"rush": 0, "standard": 1}
    ordered = sorted(
        args.order_ids, key=lambda oid: (rank.get(fx.orders[oid]["priority"], 9), fx.orders[oid]["due_date"])
    )
    return {"ranking": [{"order_id": oid, "position": i + 1} for i, oid in enumerate(ordered)]}


def _route_exception(args: RouteExceptionArgs, fx: Fixtures) -> dict:
    if args.order_id not in fx.orders:
        raise ToolError("media order not found in synthetic dataset")
    return {
        "order_id": args.order_id,
        "queue": args.queue,
        "exceptions": args.exceptions,
        "status": "routed_simulated",
    }


def _notify(args: SendNotificationArgs) -> dict:
    return {
        "recipient_id": args.recipient_id,
        "channel": args.channel,
        "status": "delivered_simulated",
        "body": NOTIFICATION_BODIES[args.message_key],
        "reference_id": args.reference_id,
    }


def build_default_registry(fixtures: Fixtures = SYNTHETIC) -> ToolRegistry:
    """Create the allowlisted registry. Adding a tool here is the only way to expose it."""
    fx = fixtures
    specs = [
        ToolSpec(
            "customer_lookup",
            "Look up a synthetic customer record by customer id.",
            CustomerLookupArgs,
            lambda a, c: _customer_lookup(a, c, fx),
        ),
        ToolSpec(
            "classify_ticket",
            "Classify a synthetic support ticket by category and priority.",
            ClassifyTicketArgs,
            lambda a, _c: _classify(a, fx),
        ),
        ToolSpec(
            "draft_response",
            "Draft a synthetic customer reply for a support ticket.",
            DraftResponseArgs,
            lambda a, _c: _draft(a, fx),
        ),
        ToolSpec(
            "escalate_ticket",
            "Escalate a synthetic support ticket to a specialist team. Simulated, approval required.",
            EscalateTicketArgs,
            lambda a, _c: _escalate(a, fx),
            side_effect=lambda _a: True,
            requires_approval=lambda _a: True,
        ),
        ToolSpec(
            "validate_employee_record",
            "Check a synthetic employee record for required fields.",
            ValidateEmployeeArgs,
            lambda a, _c: _validate_employee(a, fx),
        ),
        ToolSpec(
            "generate_onboarding_checklist",
            "Generate a synthetic onboarding checklist for an employee.",
            OnboardingChecklistArgs,
            lambda a, _c: _checklist(a, fx),
        ),
        ToolSpec(
            "prepare_access_request",
            "Prepare a synthetic access request. grant=true simulates granting access and needs approval.",
            AccessRequestArgs,
            lambda a, _c: _access_request(a, fx),
            side_effect=lambda a: bool(a.grant),
            requires_approval=lambda a: bool(a.grant),
        ),
        ToolSpec(
            "lookup_media_order",
            "Look up a synthetic media order.",
            LookupMediaOrderArgs,
            lambda a, _c: _lookup_order(a, fx),
        ),
        ToolSpec(
            "validate_asset_metadata",
            "Check synthetic asset metadata for missing fields.",
            ValidateAssetArgs,
            lambda a, _c: _validate_asset(a, fx),
        ),
        ToolSpec(
            "prioritize_orders",
            "Rank synthetic media orders by priority and due date.",
            PrioritizeOrdersArgs,
            lambda a, _c: _prioritize(a, fx),
        ),
        ToolSpec(
            "route_exception",
            "Route a synthetic media order exception to a review queue. Needs approval if exceptions exist.",
            RouteExceptionArgs,
            lambda a, _c: _route_exception(a, fx),
            side_effect=lambda a: bool(a.exceptions),
            requires_approval=lambda a: bool(a.exceptions),
        ),
        ToolSpec(
            "send_notification",
            "Simulate delivering a synthetic notification. Always requires approval.",
            SendNotificationArgs,
            lambda a, _c: _notify(a),
            side_effect=lambda _a: True,
            requires_approval=lambda _a: True,
        ),
    ]
    return ToolRegistry(specs)
