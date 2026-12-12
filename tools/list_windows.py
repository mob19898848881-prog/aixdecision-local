#!/usr/bin/env python3
"""List the visible top-level windows and say which process owns each one.

Used to find out whether the decision base still shows a console window, and which process owns it.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt

user32 = ctypes.windll.user32
EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)


def visible_windows() -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []

    def callback(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length == 0:
            return True
        buffer = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buffer, length + 1)
        pid = wt.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        found.append((pid.value, buffer.value))
        return True

    user32.EnumWindows(EnumWindowsProc(callback), 0)
    return found


if __name__ == "__main__":
    import psutil
    names = {}
    for proc in psutil.process_iter(["pid", "name"]):
        names[proc.info["pid"]] = proc.info["name"]

    # the processes that belong to this project
    mine = {}
    for proc in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmd = " ".join(proc.info["cmdline"] or [])
        except Exception:
            continue
        if "llama-server" in cmd or "aixdecision" in cmd or "aiXdecision" in cmd:
            mine[proc.info["pid"]] = cmd[:70]

    windows = visible_windows()
    print(f"visible top-level windows: {len(windows)}\n")
    for pid, title in windows:
        owner = names.get(pid, "?")
        note = ""
        if pid in mine:
            note = "   <<< project process"
        elif owner.lower() in ("cmd.exe", "conhost.exe", "python.exe", "powershell.exe"):
            note = "   (shell-like)"
        print(f"  pid {pid:6d}  {owner:20s}  {title[:58]}{note}")

    print("\nproject processes:")
    for pid, cmd in mine.items():
        has = any(p == pid for p, _ in windows)
        print(f"  pid {pid:6d}  window={'YES' if has else 'no ':3s}  {cmd}")
