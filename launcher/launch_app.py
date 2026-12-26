"""Windowless 1-click launcher for New Galacticos (ports :8010 backend & :3010 frontend)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
import tkinter as tk
from tkinter import messagebox


LAUNCHER_DIR = Path(__file__).resolve().parent
ROOT_DIR = LAUNCHER_DIR.parent
FRONTEND_DIR = ROOT_DIR / "apps" / "frontend"
LOGS_DIR = LAUNCHER_DIR / "logs"
PIDS_FILE = LAUNCHER_DIR / "pids.json"

BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = 8010
FRONTEND_PORT = 3010
BACKEND_HEALTH_URL = f"http://{BACKEND_HOST}:{BACKEND_PORT}/api/health"
FRONTEND_URL = f"http://localhost:{FRONTEND_PORT}"

VENV_CANDIDATES = (
    ROOT_DIR / ".venv" / "Scripts" / "python.exe",
    ROOT_DIR.parent / "ML Project" / ".venv" / "Scripts" / "python.exe",
)
NODE_FALLBACK = Path(r"C:\Program Files\nodejs\node.exe")
NEXT_BIN = FRONTEND_DIR / "node_modules" / "next" / "dist" / "bin" / "next"
CREATE_NO_WINDOW = 0x08000000


def _resolve_python() -> str:
    for cand in VENV_CANDIDATES:
        if cand.is_file():
            return str(cand)
    return str(Path(sys.executable))


def _resolve_node() -> Path:
    found = shutil.which("node")
    if found:
        return Path(found)
    return NODE_FALLBACK


def _http_ok(url: str, timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return 200 <= resp.status < 400
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def _save_pids(backend_pid: int | None, frontend_pid: int | None) -> None:
    data: dict[str, int | None] = {}
    if PIDS_FILE.is_file():
        try:
            data = json.loads(PIDS_FILE.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    if backend_pid is not None:
        data["backend_pid"] = backend_pid
    if frontend_pid is not None:
        data["frontend_pid"] = frontend_pid
    PIDS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _start_backend() -> int:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_handle = open(LOGS_DIR / "backend.log", "w", encoding="utf-8", errors="replace")
    py = _resolve_python()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    existing_pp = env.get("PYTHONPATH", "")
    pp_entries = f"{ROOT_DIR}{os.pathsep}{ROOT_DIR / 'apps'}"
    env["PYTHONPATH"] = f"{pp_entries}{os.pathsep}{existing_pp}" if existing_pp else pp_entries
    proc = subprocess.Popen(
        [
            py,
            "-m",
            "uvicorn",
            "backend.app.main:app",
            "--host",
            BACKEND_HOST,
            "--port",
            str(BACKEND_PORT),
        ],
        cwd=str(ROOT_DIR),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        env=env,
        creationflags=CREATE_NO_WINDOW,
    )
    return proc.pid


def _start_frontend() -> int:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_handle = open(LOGS_DIR / "frontend.log", "w", encoding="utf-8", errors="replace")
    node_exe = _resolve_node()
    env = os.environ.copy()
    node_dir = str(node_exe.parent)
    if node_dir not in env.get("PATH", ""):
        env["PATH"] = f"{node_dir};{env.get('PATH', '')}"

    if not node_exe.is_file():
        raise RuntimeError(f"Node.js executable not found at {node_exe}")
    if not NEXT_BIN.is_file():
        raise RuntimeError(f"Next.js binary not found at {NEXT_BIN}. Run npm install first.")

    # Auto-build only if .next build folder is missing
    if not (FRONTEND_DIR / ".next" / "BUILD_ID").is_file():
        build_proc = subprocess.run(
            [str(node_exe), str(NEXT_BIN), "build"],
            cwd=str(FRONTEND_DIR),
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=CREATE_NO_WINDOW,
        )
        if build_proc.returncode != 0:
            raise RuntimeError("Frontend production build failed. Check launcher/logs/frontend.log")

    proc = subprocess.Popen(
        [str(node_exe), str(NEXT_BIN), "start", "--port", str(FRONTEND_PORT)],
        cwd=str(FRONTEND_DIR),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        env=env,
        creationflags=CREATE_NO_WINDOW,
    )
    return proc.pid


def main() -> None:
    # Fast path if already running
    if _http_ok(BACKEND_HEALTH_URL) and _http_ok(FRONTEND_URL):
        webbrowser.open(FRONTEND_URL)
        return

    root = tk.Tk()
    root.title("New Galacticos Launcher")
    root.overrideredirect(True)
    root.configure(bg="#070a12")
    root.attributes("-topmost", True)

    w, h = 440, 210
    sw = root.winfo_screenwidth()
    sh = root.winfo_screenheight()
    root.geometry(f"{w}x{h}+{(sw - w) // 2}+{(sh - h) // 2}")

    frame = tk.Frame(root, bg="#0d1323", highlightbackground="#c8ff4d", highlightthickness=2)
    frame.pack(fill="both", expand=True)

    tk.Label(
        frame,
        text="NG  |  NEW GALACTICOS",
        font=("Segoe UI", 16, "bold"),
        fg="#c8ff4d",
        bg="#0d1323",
    ).pack(pady=(28, 6))

    tk.Label(
        frame,
        text="Football Scouting · 3 ML Models · GPU Video CV",
        font=("Segoe UI", 9),
        fg="#9aa5c4",
        bg="#0d1323",
    ).pack(pady=(0, 18))

    status_var = tk.StringVar(value="Starting FastAPI ML Backend (:8010) & Web UI (:3010)...")
    tk.Label(
        frame,
        textvariable=status_var,
        font=("Segoe UI", 10),
        fg="#eef2ff",
        bg="#0d1323",
    ).pack(pady=(0, 14))

    bar_bg = tk.Canvas(frame, width=340, height=8, bg="#171f36", highlightthickness=0)
    bar_bg.pack()
    bar_fill = bar_bg.create_rectangle(0, 0, 35, 8, fill="#c8ff4d", width=0)

    state: dict[str, object] = {
        "progress": 0.1,
        "status": "Starting FastAPI ML Backend (:8010) & Web UI (:3010)...",
        "error": None,
        "done": False,
    }

    def worker() -> None:
        try:
            b_pid: int | None = None
            f_pid: int | None = None

            if not _http_ok(BACKEND_HEALTH_URL):
                b_pid = _start_backend()
            state["progress"] = 0.35

            if not _http_ok(FRONTEND_URL):
                f_pid = _start_frontend()
            _save_pids(b_pid, f_pid)
            state["progress"] = 0.55

            deadline = time.monotonic() + 75.0
            backend_ready = False
            frontend_ready = False
            while time.monotonic() < deadline:
                backend_ready = _http_ok(BACKEND_HEALTH_URL, timeout=1.5)
                frontend_ready = _http_ok(FRONTEND_URL, timeout=1.5)
                if backend_ready and frontend_ready:
                    state["progress"] = 1.0
                    state["done"] = True
                    return
                if backend_ready:
                    state["status"] = "ML Backend Ready (:8010) — Waiting for Web UI (:3010)..."
                    state["progress"] = 0.8
                elif frontend_ready:
                    state["status"] = "Web UI Ready (:3010) — Loading 17k players & 3 ML models..."
                    state["progress"] = 0.72
                time.sleep(0.75)

            state["error"] = (
                "Timed out waiting for servers.\n"
                f"Backend ready: {backend_ready} | Frontend ready: {frontend_ready}\n"
                f"Check logs in: {LOGS_DIR}"
            )
        except Exception as exc:
            state["error"] = f"{exc}\n\nLogs folder: {LOGS_DIR}"

    def tick() -> None:
        if state["error"]:
            root.destroy()
            err_root = tk.Tk()
            err_root.withdraw()
            messagebox.showerror("New Galacticos Launch Error", str(state["error"]))
            err_root.destroy()
            return
        if state["done"]:
            status_var.set("Ready — Opening http://localhost:3010")
            bar_bg.coords(bar_fill, 0, 0, 340, 8)
            root.update()
            webbrowser.open(FRONTEND_URL)
            root.after(700, root.destroy)
            return

        status_var.set(str(state["status"]))
        w_px = max(24, int(340 * float(state["progress"])))  # type: ignore[arg-type]
        bar_bg.coords(bar_fill, 0, 0, w_px, 8)
        root.after(150, tick)

    threading.Thread(target=worker, daemon=True).start()
    root.after(120, tick)
    root.mainloop()


if __name__ == "__main__":
    main()
