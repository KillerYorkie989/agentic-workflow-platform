"""Optional OpenAI planner. Uses strict function tools, store=False, a timeout and bounded retries.

Only tool names and arguments are taken from the response. The raw response is never persisted.
"""

from __future__ import annotations

import json
import time
from typing import Any

import openai

from agentic_workflow_platform.errors import PlannerError
from agentic_workflow_platform.models import PlanRequest, PlanResult, ProposedStep
from agentic_workflow_platform.policy import redact
from agentic_workflow_platform.registry import ToolRegistry
from agentic_workflow_platform.templates import get_template

_TRANSIENT = (
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.RateLimitError,
    openai.InternalServerError,
)

SYSTEM_PROMPT = (
    "You plan synthetic business workflows. Call only the provided tools, using only the "
    "identifiers in the request. Propose at most the requested number of calls. Never invent tools."
)


class OpenAIPlanner:
    name = "openai"

    def __init__(
        self,
        client: Any,
        *,
        model: str,
        registry: ToolRegistry,
        timeout_seconds: float,
        max_retries: int,
        max_steps: int,
        max_request_chars: int,
        sleep: Any = time.sleep,
    ) -> None:
        self._client = client
        self.model = model
        self._registry = registry
        self._timeout = timeout_seconds
        self._max_retries = max_retries
        self._max_steps = max_steps
        self._max_request_chars = max_request_chars
        self._sleep = sleep

    def plan(self, request: PlanRequest) -> PlanResult:
        template = get_template(request.template_id)
        user_text = request.request_text[: self._max_request_chars]
        prompt = (
            f"Workflow template: {template.title}. {template.description}\n"
            f"Request: {user_text}\nMaximum tool calls: {self._max_steps}."
        )
        response = self._call_with_retries(prompt)
        steps = self._parse(response)
        tokens = self._tokens(response)
        return PlanResult(steps=steps, planner=self.name, model=self.model, tokens=tokens)

    def _call_with_retries(self, prompt: str) -> Any:
        attempt = 0
        while True:
            attempt += 1
            try:
                return self._client.responses.create(
                    model=self.model,
                    instructions=SYSTEM_PROMPT,
                    input=prompt,
                    tools=self._registry.openai_tools(),
                    tool_choice="auto",
                    parallel_tool_calls=True,
                    store=False,
                    timeout=self._timeout,
                )
            except _TRANSIENT as exc:
                if attempt > self._max_retries:
                    raise PlannerError(
                        f"planner unavailable after {attempt} attempts ({type(exc).__name__})"
                    ) from None
                self._sleep(min(2.0, 0.5 * attempt))
            except openai.APIError as exc:
                raise PlannerError(f"planner request failed ({type(exc).__name__})") from None

    def _parse(self, response: Any) -> list[ProposedStep]:
        output = getattr(response, "output", None)
        if not isinstance(output, list):
            raise PlannerError("malformed planner response: missing output")
        steps: list[ProposedStep] = []
        for item in output:
            if getattr(item, "type", None) != "function_call":
                continue
            name = getattr(item, "name", None)
            raw_arguments = getattr(item, "arguments", None)
            if not isinstance(name, str) or not isinstance(raw_arguments, str):
                raise PlannerError("malformed planner response: invalid function call")
            try:
                arguments = json.loads(raw_arguments)
            except json.JSONDecodeError as exc:
                raise PlannerError("malformed planner response: arguments are not JSON") from exc
            if not isinstance(arguments, dict):
                raise PlannerError("malformed planner response: arguments must be an object")
            steps.append(ProposedStep(tool=name, arguments=arguments))
        if not steps:
            raise PlannerError("planner proposed no tool calls")
        return steps

    @staticmethod
    def _tokens(response: Any) -> int:
        usage = getattr(response, "usage", None)
        total = getattr(usage, "total_tokens", 0)
        return int(total) if isinstance(total, int) else 0


def build_openai_client(api_key: str, timeout_seconds: float) -> Any:
    """Create the SDK client. SDK-level retries are disabled because the planner retries itself."""
    return openai.OpenAI(api_key=api_key, timeout=timeout_seconds, max_retries=0)


def safe_message(exc: BaseException) -> str:
    return redact(str(exc) or type(exc).__name__)
