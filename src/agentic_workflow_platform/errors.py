"""Exception hierarchy shared across the platform."""


class PlatformError(Exception):
    """Base class for all expected platform errors. Messages are safe to show in the UI."""


class ConfigError(PlatformError):
    """Invalid or incomplete configuration."""


class InvalidTransition(PlatformError):
    """A workflow or step state change that the state machine does not allow."""


class NotFoundError(PlatformError):
    """Record does not exist in the requesting session (also used for cross-session access)."""


class ApprovalError(PlatformError):
    """An approval decision cannot be applied."""


class ApprovalMismatchError(ApprovalError):
    """The reviewed arguments no longer match the arguments bound to the approval."""


class PolicyViolation(PlatformError):
    """A proposed plan or action breaks an execution policy or budget."""


class ValidationFailure(PlatformError):
    """Unknown tool or arguments that do not match the tool schema."""


class ToolError(PlatformError):
    """A tool failed and must not be retried."""


class RetryableToolError(ToolError):
    """A tool failed before any side effect was dispatched; safe to retry within budget."""


class AmbiguousSideEffectError(ToolError):
    """A side effect may or may not have happened. It must never be retried automatically."""


class PlannerError(PlatformError):
    """The planner returned no usable plan or failed to respond."""
