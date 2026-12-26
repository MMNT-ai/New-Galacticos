"""1-click Full Reset & Rebuild launcher for New Galacticos (:8010 backend & :3010 frontend).

Stops any running servers on :8010/:3010, clears Next.js .next cache, rebuilds the frontend
production bundle, restarts both Backend & Frontend (preserving saved AI API keys in
apps/backend/data/ai_config.local.json), and opens http://localhost:3010.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
import tkinter as tk
from tkinter import messagebox

LAUNCHER_DIR = Path(__file__).resolve().parent
ROOT_DIR = LAUNCHER_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from launcher import launch_app as la
from launcher import stop_app as sa

CREATE_NO_WINDOW = 0x08000000


def _stop_running_servers() -> list[int]:
    killed: list[int] = []
    for pid in sorted(sa._pids_on_target_ports()):
        res = subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=CREATE_NO_WINDOW,
        )
        if res.returncode == 0:
            killed.append(pid)
    if la.PIDS_FILE.is_file():
        try:
            la.PIDS_FILE.unlink()
        except OSError:
            pass
    # Wait briefly for Windows to release sockets and file locks on .next
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline and sa._pids_on_target_ports():
        time.sleep(0.3)
    time.sleep(0.4)
    return killed


def _clean_and_rebuild_frontend() -> None:
    la.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    node_exe = la._resolve_node()
    if not node_exe.is_file():
        raise RuntimeError(f"Node.js executable not found at {node_exe}")
    if not la.NEXT_BIN.is_file():
        raise RuntimeError(f"Next.js binary not found at {la.NEXT_BIN}. Run npm install first.")

    next_dir = la.FRONTEND_DIR / ".next"
    if next_dir.exists():
        shutil.rmtree(next_dir, ignore_errors=True)

    env = os.environ.copy()
    node_dir = str(node_exe.parent)
    if node_dir not in env.get("PATH", ""):
        env["PATH"] = f"{node_dir};{env.get('PATH', '')}"

    log_path = la.LOGS_DIR / "reset_build.log"
    with open(log_path, "w", encoding="utf-8", errors="replace") as log_handle:
        proc = subprocess.run(
            [str(node_exe), str(la.NEXT_BIN), "build"],
            cwd=str(la.FRONTEND_DIR),
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=CREATE_NO_WINDOW,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"Frontend rebuild failed (exit {proc.returncode}). Check {log_path}")


def _run_reset_steps(on_progress) -> tuple[int, int]:
    on_progress(0.12, "Stopping old Backend (:8010) & Web UI (:3010)...")
    _stop_running_servers()

    on_progress(0.28, "Clearing Next.js cache & rebuilding Frontend production bundle...")
    _clean_and_rebuild_frontend()

    on_progress(0.68, "Starting fresh FastAPI Backend (:8010) & Web UI (:3010)...")
    b_pid = la._start_backend()
    f_pid = la._start_frontend()
    la._save_pids(b_pid, f_pid)

    deadline = time.monotonic() + 90.0
    backend_ready = False
    frontend_ready = False
    while time.monotonic() < deadline:
        backend_ready = la._http_ok(la.BACKEND_HEALTH_URL, timeout=1.5)
        frontend_ready = la._http_ok(la.FRONTEND_URL, timeout=1.5)
        if backend_ready and frontend_ready:
            on_progress(1.0, "Reset complete — Opening http://localhost:3010")
            return b_pid, f_pid
        if backend_ready:
            on_progress(0.88, "Backend Ready (:8010) — Waiting for Web UI (:3010)...")
        elif frontend_ready:
            on_progress(0.82, "Web UI Ready (:3010) — Loading ML models & saved AI config...")
        time.sleep(0.6)

    raise RuntimeError(
        "Timed out waiting for servers after reset.\n"
        f"Backend ready: {backend_ready} | Frontend ready: {frontend_ready}\n"
        f"Check logs in: {la.LOGS_DIR}"
    )


def main() -> None:
    if "--no-ui" in sys.argv:
        b_pid, f_pid = _run_reset_steps(lambda pct, msg: print(f"[{int(pct * 100):3d}%] {msg}", flush=True))
        print(f"RESET OK: backend PID={b_pid}, frontend PID={f_pid}", flush=True)
        return

    root = tk.Tk()
    root.title("Reset New Galacticos")
    root.overrideredirect(True)
    root.configure(bg="#070a12")
    root.attributes("-topmost", True)

    w, h = 460, 220
    sw = root.winfo_screenwidth()
    sh = root.winfo_screenheight()
    root.geometry(f"{w}x{h}+{(sw - w) // 2}+{(sh - h) // 2}")

    frame = tk.Frame(root, bg="#0d1323", highlightbackground="#3fd8ff", highlightthickness=2)
    frame.pack(fill="both", expand=True)

    tk.Label(
        frame,
        text="NG  |  RESET NEW GALACTICOS",
        font=("Segoe UI", 15, "bold"),
        fg="#3fd8ff",
        bg="#0d1323",
    ).pack(pady=(26, 6))

    tk.Label(
        frame,
        text="Stop Servers · Clean Rebuild Web UI · Restart Fresh (API Key Preserved)",
        font=("Segoe UI", 8),
        fg="#9aa5c4",
        bg="#0d1323",
    ).pack(pady=(0, 18))

    status_var = tk.StringVar(value="Preparing full web reset...")
    tk.Label(
        frame,
        textvariable=status_var,
        font=("Segoe UI", 9),
        fg="#eef2ff",
        bg="#0d1323",
    ).pack(pady=(0, 14))

    bar_bg = tk.Canvas(frame, width=360, height=8, bg="#171f36", highlightthickness=0)
    bar_bg.pack()
    bar_fill = bar_bg.create_rectangle(0, 0, 32, 8, fill="#3fd8ff", width=0)

    state: dict[str, object] = {
        "progress": 0.08,
        "status": "Preparing full web reset...",
        "error": None,
        "done": False,
    }

    def on_progress(pct: float, msg: str) -> None:
        state["progress"] = pct
        state["status"] = msg

    def worker() -> None:
        try:
            _run_reset_steps(on_progress)
            state["done"] = True
        except Exception as exc:
            state["error"] = f"{exc}\n\nLogs folder: {la.LOGS_DIR}"

    def tick() -> None:
        if state["error"]:
            root.destroy()
            err_root = tk.Tk()
            err_root.withdraw()
            messagebox.showerror("New Galacticos Reset Error", str(state["error"]))
            err_root.destroy()
            return
        if state["done"]:
            status_var.set("Reset complete — Opening http://localhost:3010")
            bar_bg.coords(bar_fill, 0, 0, 360, 8)
            root.update()
            webbrowser.open(la.FRONTEND_URL)
            root.after(700, root.destroy)
            return

        status_var.set(str(state["status"]))
        w_px = max(24, int(360 * float(state["progress"])))  # type: ignore[arg-type]
        bar_bg.coords(bar_fill, 0, 0, w_px, 8)
        root.after(150, tick)

    threading.Thread(target=worker, daemon=True).start()
    root.after(120, tick)
    root.mainloop()


if __name__ == "__main__":
    main()
