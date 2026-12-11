"""Typed, allowlisted tool registry. Unknown tools and invalid arguments are rejected."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from agentic_workflow_platform.errors import ValidationFailure
from agentic_workflow_platform.models import args_hash

ArgsPredicate = Callable[[BaseModel], bool]


@dataclass(frozen=True)
class ToolContext:
    workflow_id: str
    step_id: str
    attempt: int


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[BaseModel, ToolContext], dict[str, Any]]
    side_effect: ArgsPredicate = lambda _args: False
    requires_approval: ArgsPredicate = lambda _args: False


@dataclass(frozen=True)
class ValidatedCall:
    tool: str
    arguments: dict[str, Any]
    args_hash: str
    model: BaseModel


class ToolRegistry:
    def __init__(self, specs: Iterable[ToolSpec]) -> None:
        self._specs: dict[str, ToolSpec] = {}
        for spec in specs:
            if spec.name in self._specs:
                raise ValueError(f"duplicate tool {spec.name}")
            self._specs[spec.name] = spec

    def names(self) -> list[str]:
        return sorted(self._specs)

    def spec(self, name: str) -> ToolSpec:
        if name not in self._specs:
            raise ValidationFailure(f"unknown tool '{name}'")
        return self._specs[name]

    def validate(self, name: str, arguments: dict[str, Any]) -> ValidatedCall:
        spec = self.spec(name)
        try:
            model = spec.args_model.model_validate(arguments)
        except ValidationError as exc:
            fields = sorted({".".join(str(p) for p in err["loc"]) for err in exc.errors()})
            raise ValidationFailure(f"invalid arguments for {name}: {', '.join(fields)}") from exc
        normalized = model.model_dump(mode="json")
        return ValidatedCall(name, normalized, args_hash(normalized), model)

    def requires_approval(self, name: str, model: BaseModel) -> bool:
        return bool(self.spec(name).requires_approval(model))

    def is_side_effect(self, name: str, model: BaseModel) -> bool:
        return bool(self.spec(name).side_effect(model))

    def execute(self, call: ValidatedCall, context: ToolContext) -> tuple[dict[str, Any], float]:
        """Run a validated call. Returns (output, duration_ms)."""
        started = time.perf_counter()
        output = self.spec(call.tool).handler(call.model, context)
        return output, (time.perf_counter() - started) * 1000.0

    def openai_tools(self) -> list[dict[str, Any]]:
        """Strict function definitions for OpenAI structured tool calling."""
        tools: list[dict[str, Any]] = []
        for name in self.names():
            spec = self._specs[name]
            tools.append(
                {
                    "type": "function",
                    "name": name,
                    "description": spec.description,
                    "strict": True,
                    "parameters": strict_schema(spec.args_model.model_json_schema()),
                }
            )
        return tools

    def anthropic_tools(self) -> list[dict[str, Any]]:
        """Tool definitions for Anthropic Messages API tool use.

        The full Pydantic JSON schema is sent. Arguments are still validated locally before use.
        """
        return [
            {
                "name": name,
                "description": self._specs[name].description,
                "input_schema": self._specs[name].args_model.model_json_schema(),
            }
            for name in self.names()
        ]


_UNSUPPORTED_KEYS = {
    "pattern",
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
    "minimum",
    "maximum",
    "default",
    "title",
}


def strict_schema(node: Any) -> Any:
    """Reduce a Pydantic JSON schema to the strict subset OpenAI accepts.

    Local Pydantic validation still enforces the removed constraints.
    """
    if isinstance(node, dict):
        cleaned = {k: strict_schema(v) for k, v in node.items() if k not in _UNSUPPORTED_KEYS}
        if cleaned.get("type") == "object" or "properties" in cleaned:
            cleaned["additionalProperties"] = False
            cleaned["required"] = list(cleaned.get("properties", {}).keys())
        return cleaned
    if isinstance(node, list):
        return [strict_schema(item) for item in node]
    return node
