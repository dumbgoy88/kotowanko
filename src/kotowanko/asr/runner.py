"""Run a worker script in its own interpreter and stream its JSON events."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
from collections import deque
from typing import Callable

from ..media.extract import Cancelled

EventFn = Callable[[dict], None]


class WorkerError(RuntimeError):
    def __init__(self, message: str, stderr_tail: str = "", event: dict | None = None):
        super().__init__(message)
        self.stderr_tail = stderr_tail
        self.event = event or {}


def run_worker(python: str, script: str, request: dict, on_event: EventFn | None = None,
               cancel: threading.Event | None = None, threads: int | None = None,
               nice: int = 5) -> dict:
    """Start ``python script`` with ``request`` on stdin; return the ``done`` event."""
    env = dict(os.environ)
    # bound CPU use; never let a worker see the parent's PYTHONPATH
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    if threads:
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env[var] = str(threads)
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HUB_OFFLINE"] = "1"  # workers never download; weights are pre-installed
    env["TRANSFORMERS_OFFLINE"] = "1"

    def _pre():
        os.setsid()
        try:
            os.nice(nice)
        except OSError:
            pass

    proc = subprocess.Popen([python, script], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, env=env, preexec_fn=_pre,
                            text=True, encoding="utf-8", errors="replace")
    stderr_tail: deque[str] = deque(maxlen=60)

    def _drain():
        for line in proc.stderr:
            stderr_tail.append(line.rstrip())

    t = threading.Thread(target=_drain, daemon=True)
    t.start()

    stop_watch = threading.Event()

    def _watch_cancel():
        while not stop_watch.wait(0.2):
            if cancel is not None and cancel.is_set():
                _kill(proc)
                return

    w = threading.Thread(target=_watch_cancel, daemon=True)
    w.start()

    done: dict | None = None
    error: dict | None = None
    try:
        proc.stdin.write(json.dumps(request, ensure_ascii=False))
        proc.stdin.close()
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                stderr_tail.append(f"[non-protocol stdout] {line[:200]}")
                continue
            kind = ev.get("event")
            if kind == "done":
                done = ev
            elif kind == "error":
                error = ev
            if on_event:
                on_event(ev)
        proc.wait()
    except BaseException:
        _kill(proc)
        raise
    finally:
        stop_watch.set()
        t.join(timeout=2)
    if cancel is not None and cancel.is_set():
        raise Cancelled()
    tail = "\n".join(stderr_tail)
    if error is not None:
        raise WorkerError(error.get("message", "worker error"), tail, error)
    if proc.returncode != 0 or done is None:
        raise WorkerError(f"worker exited with code {proc.returncode}", tail)
    return done


def _kill(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=3)
    except (ProcessLookupError, subprocess.TimeoutExpired, PermissionError):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait()
