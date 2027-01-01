"""WebVTT writer/reader (times rounded to milliseconds only here)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..timebase import to_milliseconds

_ARROW = re.compile(r"-->")
_CUE_TIME = re.compile(r"^(?:(\d+):)?(\d{2}):(\d{2})\.(\d{3})\s+-->\s+(?:(\d+):)?(\d{2}):(\d{2})\.(\d{3})")


def ms_to_vtt(ms: int) -> str:
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, milli = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{milli:03d}"


def escape_cue(text: str) -> str:
    """Cue text is markup: escape &, <, > and break '-->' so untrusted text stays text."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return _ARROW.sub("--&gt;", text)


def write_vtt(events) -> str:
    out = ["WEBVTT", ""]
    for start, end, text in events:
        lines = [l.strip() for l in (text or "").replace("\r", "").split("\n") if l.strip()]
        if not lines:
            continue
        s, e = to_milliseconds(start), to_milliseconds(end)
        if e <= s:
            e = s + 1
        out += [f"{ms_to_vtt(s)} --> {ms_to_vtt(e)}", *[escape_cue(l) for l in lines], ""]
    return "\n".join(out)


@dataclass
class VttCue:
    start_ms: int
    end_ms: int
    text: str
    settings: str = ""  # where it shows: "line:0% position:59%"


def parse_vtt(data: str) -> list[VttCue]:
    cues, block = [], []
    for line in data.replace("\r\n", "\n").split("\n") + [""]:
        if line.strip():
            block.append(line)
            continue
        if block:
            for i, l in enumerate(block):
                m = _CUE_TIME.match(l)
                if m:
                    g = [int(x) if x else 0 for x in m.groups()]
                    s = ((g[0] * 60 + g[1]) * 60 + g[2]) * 1000 + g[3]
                    e = ((g[4] * 60 + g[5]) * 60 + g[6]) * 1000 + g[7]
                    text = "\n".join(block[i + 1:]).replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
                    cues.append(VttCue(s, e, text, " ".join(l[m.end():].split())))
                    break
            block = []
    return cues
