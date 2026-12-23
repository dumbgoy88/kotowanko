"""Shared by the command modules: exit codes, output, progress, Ctrl+C."""

from __future__ import annotations

import json
import signal
import sys
import threading

EXIT_OK, EXIT_ERR, EXIT_USAGE, EXIT_MISSING, EXIT_VERIFY, EXIT_CANCEL = 0, 1, 2, 3, 4, 130


def _print(args, data, human=None) -> None:
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2, default=str))
    elif human is not None:
        print(human)


def _cast_tip(args, jobs) -> None:
    """Before a first recognition: name the series whose cast was never looked up (the app asks in a dialog)."""
    if args.json:
        return
    from ..services.pipeline import series_to_ask
    for series in series_to_ask(jobs):
        name = json.dumps(series, ensure_ascii=False)
        print(f"tip: with the characters' names looked up first, {series} is heard and spelled better:\n"
              f"     kotowanko names lookup --series {name}   (anime; sends the title to AniList)\n"
              f"     kotowanko names lookup --series {name} --never   (not for this series: no more tips)", file=sys.stderr)


def _progress_printer(args):
    if args.json or not sys.stderr.isatty():
        last = [-1]

        def quiet(f, stage):
            pct = int(f * 100)
            if not args.json and pct // 10 != last[0] // 10:
                print(f"{pct:3d}% {stage}", file=sys.stderr)
            last[0] = pct
        return quiet

    def bar(f, stage):
        width = 30
        filled = int(f * width)
        print(f"\r[{'#' * filled}{'.' * (width - filled)}] {f*100:5.1f}% {stage:<24}", end="",
              file=sys.stderr, flush=True)
        if f >= 1:
            print(file=sys.stderr)
    return bar


def _cancel_on_sigint() -> tuple[threading.Event, object]:
    ev = threading.Event()
    previous = signal.getsignal(signal.SIGINT)

    def handler(signum, frame):
        if ev.is_set():
            raise KeyboardInterrupt
        print("\ncancelling… (Ctrl+C again to force)", file=sys.stderr)
        ev.set()
    signal.signal(signal.SIGINT, handler)
    return ev, previous


def _err(args, exc, code) -> None:
    msg = str(exc).strip("'\"")
    if getattr(args, "json", False):
        print(json.dumps({"ok": False, "error": msg, "type": type(exc).__name__, "exit": code}, ensure_ascii=False))
    else:
        print(f"kotowanko: error: {msg}", file=sys.stderr)
