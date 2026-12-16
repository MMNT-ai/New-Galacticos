"""Graceful shutdown utility for New Galacticos (:8010 & :3010 only; legacy ports untouched)."""

from __future__ import annotations

import json
import subprocess
import tkinter as tk
from pathlib import Path
from tkinter import messagebox


LAUNCHER_DIR = Path(__file__).resolve().parent
PIDS_FILE = LAUNCHER_DIR / "pids.json"
PORTS = {8010, 3010}
CREATE_NO_WINDOW = 0x08000000


def _pids_on_target_ports() -> set[int]:
    pids: set[int] = set()
    try:
        out = subprocess.check_output(
            ["netstat", "-ano", "-p", "TCP"],
            text=True,
            creationflags=CREATE_NO_WINDOW,
        )
        for line in out.splitlines():
            parts = line.split()
            if len(parts) < 5 or parts[0] != "TCP":
                continue
            local_addr = parts[1]
            state = parts[3]
            if state != "LISTENING":
                continue
            try:
                port = int(local_addr.rsplit(":", 1)[-1])
                pid = int(parts[4])
            except ValueError:
                continue
            if port in PORTS and pid > 0:
                pids.add(pid)
    except Exception:
        pass
    return pids


def main() -> None:
    killed: list[int] = []
    # Only terminate PIDs actively listening on New Galacticos ports (:8010 / :3010)
    # to avoid accidentally killing unrelated processes if pids.json is stale across reboots/machines.
    target_pids = _pids_on_target_ports()

    for pid in sorted(target_pids):
        res = subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=CREATE_NO_WINDOW,
        )
        if res.returncode == 0:
            killed.append(pid)

    if PIDS_FILE.is_file():
        try:
            PIDS_FILE.unlink()
        except OSError:
            pass

    root = tk.Tk()
    root.withdraw()
    if killed:
        messagebox.showinfo(
            "New Galacticos",
            f"Stopped New Galacticos cleanly (terminated PIDs: {', '.join(map(str, killed))}).\nPorts :8010 & :3010 are now free.",
        )
    else:
        messagebox.showinfo("New Galacticos", "New Galacticos is not currently running on :8010 or :3010.")
    root.destroy()


if __name__ == "__main__":
    main()
