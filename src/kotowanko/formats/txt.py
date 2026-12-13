"""Plain-text exports: pure text, no labels unless asked."""

from __future__ import annotations

from fractions import Fraction
from typing import Iterable

from ..timebase import fmt_clock


def write_txt(lines: Iterable[tuple[Fraction, Fraction, str]], timestamps: bool = False,
              speakers: Iterable[str | None] | None = None) -> str:
    out = []
    spk = list(speakers) if speakers is not None else None
    for i, (start, end, text) in enumerate(lines):
        text = (text or "").strip()
        if not text:
            continue
        prefix = ""
        if timestamps:
            prefix += f"[{fmt_clock(start)} → {fmt_clock(end)}] "
        if spk is not None and spk[i]:
            prefix += f"{spk[i]}: "
        out.append(prefix + text.replace("\n", " "))
    return "\n".join(out) + ("\n" if out else "")
