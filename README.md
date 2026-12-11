# Agentic Workflow Platform

**[Try the Live Demo](https://keith-agentic-workflow-platform.streamlit.app/)**

The public demo is a mock-mode AI workflow orchestration platform. It runs simulated business actions
(notifications, escalations, access grants and exception routing are recorded, never sent) and requires
no API credentials.

A governed workflow console for synthetic business processes. An agent proposes a plan of typed tool
calls. A deterministic engine validates each call, pauses sensitive actions for human approval,
executes with bounded retries and idempotent side effects, and records every transition in an
audit trail that can be exported as JSON.

> **Demonstration only.** All business data is synthetic and every external action is simulated.
> The controls are real and tested, but this is not a production security boundary. See
> [Limitations](#limitations).

![Execution dashboard](docs/images/dashboard.png)

## Highlights

- **Governed planning.** A deterministic offline planner is the default. Optional planners for
  Claude (Anthropic Messages API tool use, forced tool choice) and OpenAI (strict function tools)
  are available. The OpenAI planner uses strict function tools, `store=False`, a timeout, and bounded retries. Every proposed tool and
  argument is validated before anything is persisted.
- **Explicit state machines.** Workflow and step transitions are validated against tables. Invalid
  transitions raise errors and are never written.
- **Human approval bound to arguments.** Sensitive steps wait for a reviewer. Approval is tied to the
  SHA-256 digest of the exact arguments. A change invalidates the approval, and the executor refuses
  to run an action without a current approval.
- **Safe reliability.** Retries are bounded. Retryable failures happen before dispatch. Side effects
  carry idempotency keys. Ambiguous side effects are never retried automatically and require operator
  review.
- **Persistence and recovery.** SQLite with parameterized queries and transactional updates. Work
  interrupted by a restart is recovered into a paused state.
- **Session isolation.** Each public demo session uses its own SQLite file. A session can never read or
  change another session's workflows, approvals or events.
- **Audit and metrics.** Events, tool calls, approvals, retries and token usage are stored. Traces
  export as sanitized JSON with no session identifiers and no credentials.

## Architecture

```mermaid
flowchart LR
    UI["Streamlit console<br/>(callbacks only mutate)"] --> RT["Runtime<br/>session → SQLite file"]
    RT --> ENG["Workflow engine<br/>state machines · retries · recovery"]
    ENG --> PLAN["Planner interface"]
    PLAN --> MOCK["Mock planner<br/>(default, offline)"]
    PLAN --> OAI["OpenAI planner<br/>(optional, strict tools, store=False)"]
    PLAN --> ANT["Claude planner<br/>(optional, Messages API tool use)"]
    ENG --> POL["Policy<br/>plan validation · loop guard · budgets"]
    ENG --> REG["Tool registry<br/>12 allowlisted typed tools"]
    REG --> FIX["Synthetic fixtures<br/>(read-only)"]
    ENG --> APR["Approvals<br/>bound to argument hash"]
    ENG --> STORE[("SQLite store<br/>workflows · steps · approvals<br/>tool calls · side effects · events")]
    STORE --> TRACE["Metrics and sanitized JSON export"]
```

| Module | Responsibility |
| --- | --- |
| `states.py` | Workflow and step state machines with validated transitions |
| `registry.py`, `tools.py`, `fixtures.py` | Typed allowlisted tools and synthetic data |
| `policy.py` | Plan validation, loop detection, budgets, output bounds, redaction |
| `planning/` | Planner protocol, mock planner, OpenAI and Claude planners (tool calling, timeout, retries) |
| `engine.py` | Orchestration, approvals, retries, idempotency, pause, resume, cancel, recovery |
| `store.py` | Parameterized SQLite persistence and transactions |
| `runtime.py` | Session-to-database isolation and runtime assembly |
| `traces.py` | Sanitized trace export and execution metrics |
| `demos.py` | Five deterministic offline scenarios |
| `ui/app.py` | Streamlit enterprise console |

## Demonstration workflows

Five scenarios run offline with no credentials. `uv run python -m agentic_workflow_platform.demos`
executes them and asserts the expected outcome of each.

| Scenario | What it shows |
| --- | --- |
| Successful customer support workflow | Lookup, classification, drafting, and an approved notification |
| Employee onboarding requiring approval | Validation, checklist generation, and an approval-gated access grant |
| Media order with missing metadata | Metadata validation finds a gap, and the exception route waits for approval |
| Recoverable tool failure and retry | A transient timeout is retried once within budget, then succeeds |
| Rejected sensitive action | A reviewer rejects an escalation. The tool never executes and the workflow closes as `rejected` |

![Workflow execution](docs/images/workflow-execution.png)

![Approval queue](docs/images/approval-queue.png)

![Failure and retry indicators](docs/images/failure-recovery.png)

![Audit trail and export](docs/images/audit-trace.png)

## Quick start

Requirements: Python 3.13 and [uv](https://docs.astral.sh/uv/). No API keys are needed.

```bash
uv sync --group dev
uv run streamlit run streamlit_app.py      # http://localhost:8501
```

Other checks:

```bash
uv run ruff format --check .
uv run ruff check .
uv run pytest
uv run python -m agentic_workflow_platform.demos
```

### Configuration

Settings come from environment variables. Copy `.env.example` to `.env` for local use. The
application reads environment variables only and does not read `.env` files on its own. Load them
with your shell or tooling.

| Variable | Default | Purpose |
| --- | --- | --- |
| `AWP_PROVIDER` | `mock` | `mock` (offline), `openai` or `anthropic` (paid calls, explicit opt-in) |
| `AWP_MODE` | `demo` | `demo`: one SQLite file per browser session. `local`: one durable file |
| `AWP_DATA_DIR` | `data` | Directory for SQLite files |
| `AWP_OPENAI_MODEL` | none | Required with `openai`. There is intentionally no default model |
| `OPENAI_API_KEY` | none | Read by the SDK only when `AWP_PROVIDER=openai` |
| `AWP_OPENAI_TIMEOUT_SECONDS` | `20` | Planner request timeout (1 to 120) |
| `AWP_OPENAI_MAX_RETRIES` | `2` | Retries for transient provider errors (0 to 5) |
| `AWP_ANTHROPIC_MODEL` | none | Required with `anthropic`. There is intentionally no default model |
| `ANTHROPIC_API_KEY` | none | Read only when `AWP_PROVIDER=anthropic` |
| `AWP_ANTHROPIC_TIMEOUT_SECONDS` | `20` | Claude planner request timeout (1 to 120) |
| `AWP_ANTHROPIC_MAX_RETRIES` | `2` | Retries for transient Claude errors (0 to 5) |
| `AWP_ANTHROPIC_MAX_TOKENS` | `1024` | Output token cap for one Claude plan (256 to 8192) |
| `AWP_MAX_STEPS` | `12` | Maximum steps in one plan |
| `AWP_MAX_RETRIES` | `2` | Retries per step for retryable failures |

If `openai` or `anthropic` is selected without a key or model, the console falls back to the mock planner and shows
the reason.

## Security model

- **Untrusted inputs.** Model output, tool output and user input are validated against schemas.
  Unknown tools and invalid arguments are rejected. Extra fields are forbidden.
- **Loop and budget protection.** Plans are capped in length. Identical repeated calls are rejected as
  a loop. Each workflow has a tool-call budget. Tool output is truncated before it is stored.
- **No arbitrary execution.** No shell, code execution, or unrestricted network access exists in the
  tool registry. The OpenAI and Claude planners can only name registered tools.
- **Approval enforcement.** The executor checks the approval and argument digest before every
  gated action. A UI bug cannot bypass it.
- **Secrets.** Credentials are never persisted or displayed. Error text passes through a redaction
  filter. Raw provider responses are discarded after parsing.
- **Sessions.** Cross-session access returns "not found". Session identifiers are validated before
  they are used in file paths.

## Persistence and cloud limitations

- **Local mode** (`AWP_MODE=local`) keeps one SQLite file, so workflows survive restarts.
- **Demo mode** (the default) gives each browser session its own SQLite file. Sessions do not mix.
- **Ephemeral storage.** Streamlit Community Cloud and many container hosts reset the filesystem on
  redeploy or restart. Any SQLite data written there is lost. Demo sessions are designed to be
  disposable for this reason. Durable state requires a mounted volume or an external database, which
  this project does not provide.
- **Concurrency.** SQLite serializes writes per file. This suits single-user or demo use, not
  multi-tenant production load.

## Deployment

**Streamlit Community Cloud.** Point the app at `streamlit_app.py` and use `requirements.txt`. The
default configuration is mock-only and needs no secrets. The public demo is at
https://keith-agentic-workflow-platform.streamlit.app/ (mock mode).

**Docker.** The image runs as a non-root user, exposes port 8501, and has a health check on
`/_stcore/health`.

```bash
docker build -t agentic-workflow-platform .
docker run --rm -p 8501:8501 agentic-workflow-platform
```

CI builds the image and runs a smoke test against the health endpoint and the non-root user check.

## Regenerating screenshots

The browser script drives all five scenarios through the real UI in mock mode, verifies each outcome,
and writes 1440×1000 PNGs to `docs/images/`. It starts Streamlit on a free port and stops only that
process.

```bash
uv sync --group dev --group browser
uv run playwright install chromium     # or use an installed Google Chrome
uv run --group browser python scripts/capture_screenshots.py
```

## Testing

The test suite runs offline and covers:

- planner outputs, including every template, deterministic behavior and malformed provider responses
- mocked OpenAI tool calls, `store=False`, timeouts, bounded retries and error redaction
- mocked Claude tool use, forced tool choice, parallel calls, output-cap handling, retries and redaction
- tool validation, schema strictness and each of the twelve tools
- state transitions and approval enforcement, rejection, and invalidation by changed arguments
- retry limits, loop protection, budgets, idempotency and ambiguous side effects
- SQLite persistence, restart recovery, session isolation and sanitized trace export
- all five demonstration workflows

## Limitations

- **Not a security boundary.** The approval gate and session isolation are enforced in code, but the
  application has no authentication, authorization, or audit-grade tamper protection. Anyone who can
  reach the server can act as any reviewer.
- **Simulated actions only.** Notifications, escalations, access grants and routing are recorded
  in the database. Nothing is sent or changed outside the process.
- **Single-step planning.** The OpenAI and Claude planners request one batch of tool calls per
  workflow. They do not run multi-round tool loops, so they cannot react to tool output mid-plan.
- **Estimated tokens for the mock planner.** Mock token counts are estimates for display. They are
  not provider billing.
- **Synchronous execution.** Runs execute in the request that triggers them. Pause takes effect
  between steps. There is no background worker, so long-running work is not modeled.
- **SQLite and Streamlit.** Suited to demonstration and small single-user use. Not designed for
  concurrent multi-tenant load.
- **Synthetic fixtures only.** No real customer, employee or media data is included or supported.
- **OpenAI and Claude paths not exercised live.** Tests use fake clients. Live behavior is unverified
  in this repository because no paid calls are made.
