"""Execution policy: plan validation, loop protection, budgets and output bounds."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from agentic_workflow_platform.config import Budgets
from agentic_workflow_platform.errors import PolicyViolation
from agentic_workflow_platform.models import ProposedStep, ValidatedStep
from agentic_workflow_platform.registry import ToolRegistry

_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]+"),
    re.compile(r"(?i)api[_-]?key\s*[=:]\s*\S+"),
]


def redact(text: str, limit: int = 300) -> str:
    """Strip anything that looks like a credential and bound the length for storage and display."""
    cleaned = text
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub("[REDACTED]", cleaned)
    return cleaned[:limit]


class PolicyEngine:
    def __init__(self, registry: ToolRegistry, budgets: Budgets) -> None:
        self.registry = registry
        self.budgets = budgets

    def check_plan(self, proposed: list[ProposedStep]) -> list[ValidatedStep]:
        """Validate every proposed tool and argument before any step is persisted."""
        if not proposed:
            raise PolicyViolation("planner proposed no steps")
        if len(proposed) > self.budgets.max_steps:
            raise PolicyViolation(f"plan exceeds the {self.budgets.max_steps}-step budget")
        validated: list[ValidatedStep] = []
        for step in proposed:
            call = self.registry.validate(step.tool, step.arguments)
            validated.append(
                ValidatedStep(tool=call.tool, arguments=call.arguments, args_hash=call.args_hash)
            )
        repeats = Counter((v.tool, v.args_hash) for v in validated)
        if any(count > self.budgets.max_repeat_calls for count in repeats.values()):
            raise PolicyViolation("repeated identical tool calls detected; plan rejected as a loop")
        return validated

    def validate_arguments(self, tool: str, arguments: dict[str, Any]) -> ValidatedStep:
        call = self.registry.validate(tool, arguments)
        return ValidatedStep(tool=call.tool, arguments=call.arguments, args_hash=call.args_hash)

    def check_tool_budget(self, tool_calls_used: int) -> None:
        if tool_calls_used >= self.budgets.max_tool_calls:
            raise PolicyViolation("tool call budget exhausted for this workflow")

    def bound_output(self, output: dict[str, Any]) -> dict[str, Any]:
        """Keep persisted and displayed tool output within the configured size."""
        encoded = json.dumps(output, default=str)
        if len(encoded) <= self.budgets.max_output_chars:
            return output
        return {"truncated": True, "preview": encoded[: self.budgets.max_output_chars]}
