"""SubRip reader/writer.  Times are rounded to milliseconds only here."""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable

from ..timebase import to_milliseconds


@dataclass
class SrtEvent:
    index: int
    start_ms: int
    end_ms: int
    text: str


def ms_to_srt(ms: int) -> str:
    if ms < 0:
        raise ValueError("negative timestamp")
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, milli = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{milli:03d}"


def neutralize(text: str) -> tuple[str, bool]:
    """SubRip has no escaping: a body line that looks like a timing line would
    split the cue on read-back.  Break such lines with a zero-width space."""
    lines = text.split("\n")
    changed = False
    for i, line in enumerate(lines):
        if _ARROW.match(line):
            lines[i] = line.replace("-->", "--\u200b>")
            changed = True
    return "\n".join(lines), changed


def write_srt(events: Iterable[tuple[Fraction, Fraction, str]]) -> str:
    """``events`` are (start_seconds, end_seconds, text) with exact Fractions."""
    out = []
    n = 0
    for start, end, text in events:
        text = (text or "").strip().replace("\r\n", "\n").replace("\r", "\n")
        if not text:
            continue
        # SRT cannot express blank lines inside an event
        text = "\n".join(line for line in text.split("\n") if line.strip())
        text, _ = neutralize(text)
        s, e = to_milliseconds(start), to_milliseconds(end)
        if e <= s:
            e = s + 1
        n += 1
        out.append(f"{n}\n{ms_to_srt(s)} --> {ms_to_srt(e)}\n{text}\n")
    return "\n".join(out)


_TIME = r"(\d{1,3}):(\d{2}):(\d{2})[,.](\d{1,3})"
_ARROW = re.compile(rf"^\s*{_TIME}\s*-->\s*{_TIME}")


def _ms(h: str, m: str, s: str, frac: str) -> int:
    return ((int(h) * 60 + int(m)) * 60 + int(s)) * 1000 + int(frac.ljust(3, "0")[:3])


def parse_srt(text: str) -> list[SrtEvent]:
    text = text.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    events: list[SrtEvent] = []
    i = 0
    while i < len(lines):
        m = _ARROW.match(lines[i])
        if not m:
            i += 1
            continue
        idx = len(events) + 1
        if i > 0 and lines[i - 1].strip().isdigit():
            idx = int(lines[i - 1].strip())
        g = m.groups()
        start, end = _ms(*g[:4]), _ms(*g[4:])
        i += 1
        body = []
        while i < len(lines) and lines[i].strip() != "":
            # stop if the next cue starts without a blank separator
            if _ARROW.match(lines[i]) or (lines[i].strip().isdigit() and i + 1 < len(lines)
                                          and _ARROW.match(lines[i + 1])):
                break
            body.append(lines[i])
            i += 1
        events.append(SrtEvent(idx, start, end, "\n".join(body)))
    return events
