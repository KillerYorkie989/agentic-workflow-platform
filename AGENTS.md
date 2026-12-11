# AGENTS.md

Guidance for AI coding agents working in this repository.

## Purpose

Agentic Workflow Platform is a portfolio demonstration of a governed workflow console. It runs
synthetic business workflows with typed tools, policy enforcement, human approval gates, SQLite
persistence and audit trails. It is a demonstration, not a production security boundary.

## Commands

```bash
uv sync --group dev                  # install runtime and dev dependencies
uv run ruff format --check .         # format check (must pass)
uv run ruff check .                  # lint (must pass)
uv run pytest                        # unit, integration and demo tests (offline)
uv run python -m agentic_workflow_platform.demos   # five offline demonstrations
uv run streamlit run streamlit_app.py              # console at http://localhost:8501
uv run --group browser python scripts/capture_screenshots.py  # browser validation + screenshots
```

## Architecture map

- `src/agentic_workflow_platform/config.py`: environment settings. No default OpenAI or Anthropic model.
- `states.py`: workflow and step state machines. All transitions are validated here.
- `registry.py`, `tools.py`, `fixtures.py`: allowlisted typed tools and synthetic data.
- `policy.py`: plan validation, loop protection, budgets, output bounds, redaction.
- `planning/`: planner protocol, deterministic mock planner, OpenAI planner, Anthropic (Claude) planner.
- `store.py`: SQLite persistence (parameterized queries, transactions).
- `engine.py`: orchestration, approvals, retries, idempotency, recovery.
- `runtime.py`: session isolation (one SQLite file per demo session).
- `traces.py`: sanitized JSON export and metrics.
- `demos.py`: five offline scenarios. `ui/app.py`: Streamlit console.

## Invariants to preserve

1. The default provider is `mock`. Never add a default OpenAI or Anthropic model identifier or a path
   that makes paid calls without explicit configuration (`AWP_PROVIDER=openai` with `AWP_OPENAI_MODEL`,
   or `AWP_PROVIDER=anthropic` with `AWP_ANTHROPIC_MODEL`, plus a key).
2. Approval is enforced in `WorkflowEngine._execute` and `run`, never only in the UI or prompts.
   Approvals bind to the argument hash; any change invalidates them.
3. Tools must be allowlisted in `tools.build_default_registry`. Unknown tools and invalid arguments
   are rejected before persistence and before execution.
4. Ambiguous side effects are never retried automatically. Only errors raised before dispatch
   (`RetryableToolError`) may be retried, within `max_retries`.
5. Every query takes a `session_id` and checks ownership. Demo sessions use separate SQLite files.
6. Do not persist credentials or raw provider responses. Redact errors with `policy.redact`.
7. All business data is synthetic. Tools simulate side effects; nothing leaves the process.
8. Streamlit callbacks perform mutations. Rendering code must stay read-only, so reruns never
   re-execute tools.

## Working rules

- Do not read or write `.env` files. Use `.env.example` for documentation.
- Do not commit, push, tag, or deploy unless the user asks.
- Do not add browser dependencies to the runtime `requirements.txt`; they belong to the `browser` group.
- Regenerate `requirements.txt` with `uv export --frozen --no-dev --no-hashes --no-emit-project -o requirements.txt`
  after changing dependencies.
- Keep tests deterministic and offline. Mock OpenAI and Anthropic with fake clients; never call the network in tests.
- Keep `docs/images/*.png` in sync by running the capture script after UI changes.
