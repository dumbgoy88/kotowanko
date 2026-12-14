"""LRC (lyrics) writer/reader: one line per event, [mm:ss.xx] start times."""

from __future__ import annotations

import re

from ..timebase import to_centiseconds

_TAG = re.compile(r"^\[(\d+):(\d{2})\.(\d{2})\](.*)$")


def cs_to_lrc(cs: int) -> str:
    m, rem = divmod(cs, 6000)
    s, c = divmod(rem, 100)
    return f"{m:02d}:{s:02d}.{c:02d}"


def write_lrc(events, title: str | None = None) -> str:
    """LRC has no end times: a blank timed line is written after a gap so the last lyric clears."""
    out = []
    if title:
        out.append(f"[ti:{title.replace(']', ')')}]")
    out.append("[re:Kotowanko]")
    prev_end = None
    for start, end, text in events:
        text = " ".join(l.strip() for l in (text or "").splitlines() if l.strip())  # \r too: no injected lines
        if text.startswith("["):
            text = "\u200b" + text  # a lyric must never read back as a time tag
        if not text:
            continue
        if prev_end is not None and to_centiseconds(start) - to_centiseconds(prev_end) > 150:
            out.append(f"[{cs_to_lrc(to_centiseconds(prev_end))}]")
        out.append(f"[{cs_to_lrc(to_centiseconds(start))}]{text}")
        prev_end = end
    if prev_end is not None:
        out.append(f"[{cs_to_lrc(to_centiseconds(prev_end))}]")
    return "\n".join(out) + "\n"


def parse_lrc(data: str) -> list[tuple[int, str]]:
    rows = []
    for line in data.splitlines():
        m = _TAG.match(line.strip())
        if m:
            mi, s, c, text = m.groups()
            rows.append(((int(mi) * 60 + int(s)) * 100 + int(c), text.removeprefix("\u200b")))
    return rows
