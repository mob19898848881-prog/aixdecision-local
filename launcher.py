#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Start the aiXdecision base with no console window at all.

Why this exists
---------------
Starting the two services with `start "title" ...` from a batch file makes Windows open a Windows Terminal
tab for each one. Those tabs are visible, they sit in the taskbar, and closing one of them takes the service
down with it: the terminal owns the process, so the author can shut the whole decision base by accident.

This launcher starts both processes with CREATE_NO_WINDOW and DETACHED_PROCESS:
  - CREATE_NO_WINDOW  the child gets no console at all, so llama-server (a console program) shows no window;
  - DETACHED_PROCESS  the child is not tied to this launcher, so it survives after the launcher exits.

Both flags together give a process that runs with no window and no terminal tab. The launcher itself exits as
soon as the services are up.

Usage:
    python launcher.py            start what is not running yet
    python launcher.py --status   report the state, start nothing
    python launcher.py --stop     stop both services
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = r"D:\aiXdecision"
LLAMA_BIN = os.path.join(ROOT, "tools", "llamacpp-cpu")
LLAMA_BIN_CUDA = os.path.join(ROOT, "tools", "llamacpp-cuda124")
MODEL = os.path.join(ROOT, "weights", "gguf", "aiXdecision-261115-Q4_K_M.gguf")
PYTHON = os.path.join(ROOT, "venv", "Scripts", "python.exe")
PYTHONW = os.path.join(ROOT, "venv", "Scripts", "pythonw.exe")
LOGDIR = os.path.join(ROOT, "logs")

LLAMA_PORT = 8081
DECISION_PORT = 8090
CTX = 16384

# How many layers to put on the GPU. The card has 3 GB and the quantized model is 2.55 GB, so the whole model
# does not fit together with the context; the embedding stays in host memory and a part of the layers goes to
# the card. The read-out is a single forward pass over the prompt, so the traffic between host and device is
# paid once and not per generated token.
GPU_LAYERS = 20

# Measured on this machine (GTX 1060 3GB, sm_61, i5-9400F 6 cores):
#   CPU build   prompt eval 130-175 tokens/s, median decision 2.17 s
#   CUDA build  prompt eval  52- 56 tokens/s, median decision 2.95 s
# The card is a net loss here: the Pascal kernels are not efficient for Q4_K_M, and the layers that stay on the
# host mean the activations cross the bus at every layer boundary. Both builds give the same answers (accuracy
# 100% and an ECE of 0.088 on both), so this is purely a speed question.
# The CPU build is therefore the default. The CUDA build is opt-in.
USE_GPU = os.environ.get("AIX_USE_GPU", "0").strip().lower() in ("1", "true", "yes", "on")

CREATE_NO_WINDOW = 0x08000000
DETACHED_PROCESS = 0x00000008
CREATE_NEW_PROCESS_GROUP = 0x00000200
NO_WINDOW_FLAGS = CREATE_NO_WINDOW | DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP


def port_busy(port: int) -> bool:
    """True when something is listening on the port."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1.0)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def health(port: int, path: str = "/health") -> dict:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=6) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return {"status": f"http_{exc.code}"}
    except Exception as exc:                                      # noqa: BLE001
        return {"status": "unavailable", "error": f"{type(exc).__name__}"}


def spawn(command: list[str], log_name: str) -> int:
    """Start a process with no console window, writing its output to a log file."""
    os.makedirs(LOGDIR, exist_ok=True)
    log_path = os.path.join(LOGDIR, log_name)
    handle = open(log_path, "ab")
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=handle,
            creationflags=NO_WINDOW_FLAGS,
            close_fds=True,
        )
        return process.pid
    finally:
        handle.close()


def start_llama() -> int:
    # The CPU build is the default on this machine; the CUDA build is opt-in through AIX_USE_GPU=1.
    use_cuda = USE_GPU and os.path.exists(os.path.join(LLAMA_BIN_CUDA, "llama-server.exe"))
    binary_dir = LLAMA_BIN_CUDA if use_cuda else LLAMA_BIN
    binary = os.path.join(binary_dir, "llama-server.exe")
    if not os.path.exists(binary):
        print(f"[ERROR] llama-server not found: {binary}")
        return 0
    if not os.path.exists(MODEL):
        print(f"[ERROR] model not found: {MODEL}")
        return 0
    layers = GPU_LAYERS if use_cuda else 0
    command = [
        binary, "-m", MODEL,
        "--host", "127.0.0.1", "--port", str(LLAMA_PORT),
        "-c", str(CTX), "-ub", str(CTX), "-b", str(CTX),
        "--parallel", "1", "--ctx-checkpoints", "0",
        # The full-attention layers attend over the whole prompt while the linear-attention layers stay causal,
        # exactly as in training. Reading the prompt causally costs the model about 26 points.
        "--override-kv", "qwen35.attention.causal=bool:false",
        "-ngl", str(layers),
        "--log-file", os.path.join(LOGDIR, "llama-server.log"),
    ]
    pid = spawn(command, "llama-server-console.log")
    mode = f"CUDA, {layers} layers on the GPU" if use_cuda else "CPU"
    print(f"[1/2] llama-server started, pid {pid} ({mode})")
    return pid


def start_decision() -> int:
    # pythonw.exe is the windowless interpreter: it gives the service no console of its own.
    interpreter = PYTHONW if os.path.exists(PYTHONW) else PYTHON
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.path.join(ROOT, "runtime")
    environment["PYTHONUNBUFFERED"] = "1"
    log_path = os.path.join(LOGDIR, "decision.log")
    os.makedirs(LOGDIR, exist_ok=True)
    handle = open(log_path, "ab")
    try:
        process = subprocess.Popen(
            [interpreter, "-m", "aixdecision.server",
             "--backend", "llamacpp",
             "--model", os.path.join(ROOT, "weights", "aiXdecision-261115"),
             "--llama-url", f"http://127.0.0.1:{LLAMA_PORT}",
             "--host", "127.0.0.1", "--port", str(DECISION_PORT)],
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=handle,
            env=environment,
            creationflags=NO_WINDOW_FLAGS,
            close_fds=True,
        )
        print(f"[2/2] decision service started, pid {process.pid} ({os.path.basename(interpreter)})")
        return process.pid
    finally:
        handle.close()


def stop() -> None:
    """Stop both services, by command line and by listening port."""
    import psutil
    killed = []
    for proc in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmd = " ".join(proc.info["cmdline"] or [])
        except Exception:
            continue
        if "llama-server" in cmd or "aixdecision.server" in cmd:
            try:
                proc.terminate()
                killed.append(proc.info["pid"])
            except Exception:
                pass
    time.sleep(1.5)
    for pid in killed:
        try:
            psutil.Process(pid).kill()
        except Exception:
            pass

    # anything still holding the ports has to go as well
    for port in (LLAMA_PORT, DECISION_PORT):
        for proc in psutil.process_iter(["pid"]):
            try:
                for connection in proc.connections(kind="inet"):
                    if connection.laddr.port == port and connection.status == psutil.CONN_LISTEN:
                        proc.kill()
                        killed.append(proc.pid)
                        break
            except Exception:
                continue
    print(f"stopped {len(killed)} process(es)")


def status() -> None:
    print(json.dumps({
        "llama": health(LLAMA_PORT),
        "decision": health(DECISION_PORT),
        "ports_busy": {"llama": port_busy(LLAMA_PORT), "decision": port_busy(DECISION_PORT)},
    }, ensure_ascii=False, indent=1))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--stop", action="store_true")
    args = parser.parse_args()

    if args.stop:
        stop()
        return 0
    if args.status:
        status()
        return 0

    started = []
    if not port_busy(LLAMA_PORT):
        started.append(start_llama())
    else:
        print(f"[1/2] llama-server already listening on {LLAMA_PORT}")

    if not port_busy(DECISION_PORT):
        # the decision server needs the weights server to answer, but it starts fine either way
        started.append(start_decision())
    else:
        print(f"[2/2] decision service already listening on {DECISION_PORT}")

    for _ in range(40):
        if port_busy(LLAMA_PORT) and port_busy(DECISION_PORT):
            break
        time.sleep(1.5)

    print()
    status()
    return 0 if port_busy(DECISION_PORT) else 1


if __name__ == "__main__":
    sys.exit(main())
