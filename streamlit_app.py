"""Streamlit Community Cloud entrypoint. Runs in mock mode unless configured otherwise."""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_workflow_platform.ui.app import main  # noqa: E402

main()
