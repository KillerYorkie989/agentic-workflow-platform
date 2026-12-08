"""Drive the Streamlit console in mock mode with Playwright and capture documentation screenshots.

Usage:
    uv run --group browser python scripts/capture_screenshots.py

Uses a Playwright-managed Chromium when installed (`playwright install chromium`), otherwise a
locally installed Google Chrome. Only the Streamlit process started by this script is stopped.
Every scenario is executed through the UI, so the screenshots show real rendered state.
"""

from __future__ import annotations

import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "images"
VIEWPORT = {"width": 1440, "height": 1000}
SHOTS = ["dashboard", "workflow-execution", "approval-queue", "audit-trace", "failure-recovery"]


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def start_streamlit(port: int, data_dir: str) -> subprocess.Popen[bytes]:
    env = {
        **os.environ,
        "AWP_PROVIDER": "mock",
        "AWP_MODE": "demo",
        "AWP_DATA_DIR": data_dir,
        "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
    }
    env.pop("OPENAI_API_KEY", None)  # the capture run must never reach a provider
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "streamlit_app.py",
            "--server.headless",
            "true",
            "--server.port",
            str(port),
            "--server.address",
            "127.0.0.1",
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def wait_healthy(port: int, timeout: float = 60.0) -> None:
    deadline = time.time() + timeout
    url = f"http://127.0.0.1:{port}/_stcore/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:  # noqa: S310 - local health check
                if response.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError):
            time.sleep(0.5)
    raise RuntimeError("Streamlit did not become healthy in time")


def png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as handle:
        header = handle.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path} is not a PNG")
    width, height = struct.unpack(">II", header[16:24])
    return width, height


def launch_browser(playwright):  # type: ignore[no-untyped-def]
    try:
        return playwright.chromium.launch(headless=True)
    except Exception:  # noqa: BLE001 - fall back to an installed Google Chrome
        return playwright.chromium.launch(headless=True, channel="chrome")


def go_view(page, expect, name: str) -> None:  # type: ignore[no-untyped-def]
    """Switch the console view using the navigation radio and confirm it is checked."""
    radio = page.get_by_role("radio", name=name, exact=True)
    if not radio.is_checked():
        page.locator("label").filter(has_text=re.compile(f"^{re.escape(name)}$")).first.click()
    expect(page.get_by_role("radio", name=name, exact=True)).to_be_checked(timeout=10000)
    page.wait_for_timeout(300)


def choose(page, expect, label: str, option: str) -> None:  # type: ignore[no-untyped-def]
    page.get_by_label(label, exact=True).click()
    page.get_by_role("option", name=re.compile(re.escape(option))).click()
    expect(page.get_by_role("option")).to_have_count(0, timeout=10000)
    page.wait_for_timeout(300)


def run_scenario(page, expect, template: str, decision: str | None, shot=None):  # type: ignore[no-untyped-def]
    """Drive one scenario through the UI. decision is 'approve', 'reject' or None (no approval)."""
    go_view(page, expect, "Console")
    choose(page, expect, "Workflow template", template)
    page.get_by_role("button", name="Create workflow", exact=True).click()
    expect(page.get_by_text("Workflow created", exact=False).first).to_be_visible()
    go_view(page, expect, "Execution")
    page.get_by_role("button", name="Run", exact=True).click()
    if decision is None:
        expect(page.get_by_text("Completed", exact=True).first).to_be_visible()
        return
    expect(page.get_by_text("Awaiting approval", exact=True).first).to_be_visible()
    go_view(page, expect, "Approvals")
    if shot:
        shot("approval-queue")
    label = "Approve" if decision == "approve" else "Reject"
    page.get_by_role("button", name=label, exact=True).click()
    go_view(page, expect, "Execution")
    expect(page.get_by_text("Completed", exact=True).first).to_be_visible()


def main() -> int:
    from playwright.sync_api import expect, sync_playwright

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data_dir = tempfile.mkdtemp(prefix="awp-shots-")
    port = free_port()
    server = start_streamlit(port, data_dir)
    failures: list[str] = []
    try:
        wait_healthy(port)
        with sync_playwright() as playwright:
            browser = launch_browser(playwright)
            page = browser.new_page(viewport=VIEWPORT)
            page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
            expect(page.get_by_text("Agentic Workflow Console")).to_be_visible(timeout=30000)

            def shot(name: str) -> None:
                page.evaluate(
                    "() => { window.scrollTo(0, 0); document.querySelectorAll('*').forEach(e => { "
                    "if (e.scrollTop > 0) e.scrollTop = 0; }); }"
                )
                page.wait_for_timeout(300)
                page.screenshot(path=str(OUT_DIR / f"{name}.png"), full_page=False)

            scenarios = [
                ("Customer support resolution", "approve"),
                ("Employee onboarding", "approve"),
                ("Media order exception", "approve"),
                ("Recoverable failure and retry", None),
                ("Sensitive escalation", "reject"),
            ]
            for template, decision in scenarios:
                capture = shot if template == "Employee onboarding" else None
                run_scenario(page, expect, template, decision, shot=capture)
                if page.locator('[data-testid="stException"]').count():
                    failures.append(f"{template}: exception rendered in the UI")

            go_view(page, expect, "Dashboard")
            expect(page.get_by_text("Execution dashboard", exact=True)).to_be_visible()
            shot("dashboard")

            go_view(page, expect, "Execution")
            choose(page, expect, "Selected workflow", "Employee onboarding")
            expect(page.get_by_text("validate_employee_record", exact=False).first).to_be_visible()
            shot("workflow-execution")

            choose(page, expect, "Selected workflow", "Recoverable failure and retry")
            expect(page.get_by_text("Retried", exact=False).first).to_be_visible()
            shot("failure-recovery")

            go_view(page, expect, "Audit & export")
            choose(page, expect, "Selected workflow", "Sensitive escalation")
            expect(page.get_by_text("Outcome: rejected", exact=False)).to_be_visible()
            expect(page.get_by_text("Stop reason: approval_rejected", exact=False)).to_be_visible()
            shot("audit-trace")
            browser.close()

        for name in SHOTS:
            path = OUT_DIR / f"{name}.png"
            if not path.exists() or path.stat().st_size == 0:
                failures.append(f"{name}.png missing or empty")
                continue
            size = png_size(path)
            if size != (VIEWPORT["width"], VIEWPORT["height"]):
                failures.append(f"{name}.png is {size}, expected 1440x1000")
            print(f"captured {path.relative_to(ROOT)} {size[0]}x{size[1]} {path.stat().st_size} bytes")
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
        shutil.rmtree(data_dir, ignore_errors=True)
    if failures:
        print("\n".join(f"FAILED: {f}" for f in failures))
        return 1
    print("all five scenarios validated in the browser; screenshots verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
