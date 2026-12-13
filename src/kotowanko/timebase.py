"""Exact time handling.

Every timestamp in a project is an integer tick count paired with an explicit
rational time base (seconds per tick).  Values are converted with Fractions so
nothing is rounded until an export format demands it.

The *presentation timeline* is the one players show: seconds since the
container's start_time (mpv's ``time-pos`` and subtitle files both use it).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import lcm

ASR_SAMPLE_RATE = 16000


def parse_rational(text: str | None, default: Fraction | None = None) -> Fraction | None:
    """Parse ffprobe's ``1/1000`` or decimal ``0.123000`` strings exactly."""
    if text in (None, "", "N/A"):
        return default
    if "/" in text:
        num, den = text.split("/", 1)
        if int(den) == 0:
            return default
        return Fraction(int(num), int(den))
    return Fraction(text)


@dataclass(frozen=True, slots=True)
class TimeBase:
    num: int
    den: int

    @classmethod
    def of(cls, value: Fraction) -> "TimeBase":
        return cls(value.numerator, value.denominator)

    @property
    def fraction(self) -> Fraction:
        return Fraction(self.num, self.den)

    def to_seconds(self, ticks: int) -> Fraction:
        return ticks * self.fraction

    def from_seconds_exact(self, seconds: Fraction) -> int:
        """Convert, requiring the value to be exactly representable."""
        ticks = Fraction(seconds) / self.fraction
        if ticks.denominator != 1:
            raise ValueError(f"{seconds} s is not an integer tick count in {self}")
        return int(ticks)

    def from_seconds_round(self, seconds: Fraction | float | str) -> int:
        """Quantize user input (e.g. a typed range) to this base, half-up."""
        ticks = Fraction(seconds) / self.fraction
        return int((ticks + Fraction(1, 2)) // 1)

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.num}/{self.den}"


def segment_timebase(stream_tb: TimeBase, sample_rate: int = ASR_SAMPLE_RATE) -> TimeBase:
    """Finest base that represents both stream ticks and ASR sample positions.

    E.g. Matroska 1/1000 with 16 kHz audio -> 1/16000; MPEG-TS 1/90000 -> 1/720000.
    Requires numerator 1 bases after reduction, which holds for every container
    FFmpeg reports in practice; otherwise we fall back to the sample base.
    """
    f = stream_tb.fraction
    if f.numerator != 1:
        den = lcm(f.denominator, sample_rate)
        g = Fraction(1, den)
        if (f / g).denominator == 1:
            return TimeBase(1, den)
        return TimeBase(1, sample_rate)
    return TimeBase(1, lcm(f.denominator, sample_rate))


def round_half_up(value: Fraction) -> int:
    return int((value + Fraction(1, 2)) // 1)


def to_milliseconds(seconds: Fraction) -> int:
    """Export-time rounding to whole milliseconds (SRT/VTT)."""
    return round_half_up(seconds * 1000)


def to_centiseconds(seconds: Fraction) -> int:
    """Export-time rounding to centiseconds (ASS/SSA)."""
    return round_half_up(seconds * 100)


def fmt_clock(seconds: Fraction | float, ms: bool = True) -> str:
    """Human display ``H:MM:SS.mmm`` (display only, never stored)."""
    total_ms = to_milliseconds(Fraction(seconds))
    sign = "-" if total_ms < 0 else ""
    total_ms = abs(total_ms)
    h, rem = divmod(total_ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, milli = divmod(rem, 1000)
    if ms:
        return f"{sign}{h}:{m:02d}:{s:02d}.{milli:03d}"
    return f"{sign}{h}:{m:02d}:{s:02d}"


def parse_clock(text: str) -> Fraction:
    """Parse ``90``, ``1:30``, ``0:01:30.250`` or ``01:30,250`` into seconds."""
    text = text.strip().replace(",", ".")
    if not text:
        raise ValueError("empty time")
    parts = text.split(":")
    if len(parts) > 3:
        raise ValueError(f"bad time {text!r}")
    total = Fraction(0)
    for part in parts:
        total = total * 60 + Fraction(part)
    if total < 0:
        raise ValueError("negative time")
    return total
