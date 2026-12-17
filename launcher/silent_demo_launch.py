"""100% silent, zero-terminal launcher for the live DEPI presentation demo.

- If FastAPI (:8010) and Next.js (:3010) are already running: opens http://localhost:3010 immediately.
- Otherwise: opens a clean branded Light Mode loading screen in the browser, silently boots both
  servers in hidden background processes (CREATE_NO_WINDOW), and the browser auto-redirects the
  instant both servers respond.
"""

from __future__ import annotations

import time
import webbrowser
from pathlib import Path

from launch_app import (
    BACKEND_HEALTH_URL,
    FRONTEND_URL,
    LAUNCHER_DIR,
    _http_ok,
    _save_pids,
    _start_backend,
    _start_frontend,
)

LOADING_PAGE = LAUNCHER_DIR / "launching.html"


def main() -> None:
    backend_up = _http_ok(BACKEND_HEALTH_URL, timeout=1.2)
    frontend_up = _http_ok(FRONTEND_URL, timeout=1.2)

    # Fast path: everything is already live -> open website immediately
    if backend_up and frontend_up:
        webbrowser.open(FRONTEND_URL)
        return

    # Cold-start path: show sleek branded browser loading page (zero CMD, zero splash popups)
    if LOADING_PAGE.is_file():
        webbrowser.open(LOADING_PAGE.as_uri())

    b_pid = None if backend_up else _start_backend()
    f_pid = None if frontend_up else _start_frontend()
    _save_pids(b_pid, f_pid)

    # Wait quietly in background just in case loading page wasn't present
    deadline = time.monotonic() + 75.0
    while time.monotonic() < deadline:
        if _http_ok(BACKEND_HEALTH_URL, timeout=1.5) and _http_ok(FRONTEND_URL, timeout=1.5):
            if not LOADING_PAGE.is_file():
                webbrowser.open(FRONTEND_URL)
            return
        time.sleep(0.6)


if __name__ == "__main__":
    main()
