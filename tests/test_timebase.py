from fractions import Fraction

import pytest

from kotowanko.timebase import (TimeBase, fmt_clock, parse_clock, parse_rational, segment_timebase,
                                to_centiseconds, to_milliseconds)


def test_parse_rational_exact():
    assert parse_rational("1/1000") == Fraction(1, 1000)
    assert parse_rational("1.929978") == Fraction(1929978, 1000000)
    assert parse_rational("N/A") is None


def test_segment_timebase_covers_stream_and_samples():
    assert segment_timebase(TimeBase(1, 1000)) == TimeBase(1, 16000)
    assert segment_timebase(TimeBase(1, 90000)) == TimeBase(1, 720000)
    tb = segment_timebase(TimeBase(1, 44100))
    assert (Fraction(1, 44100) / tb.fraction).denominator == 1
    assert (Fraction(1, 16000) / tb.fraction).denominator == 1


def test_exact_conversion_refuses_inexact():
    tb = TimeBase(1, 16000)
    assert tb.from_seconds_exact(Fraction(3, 2)) == 24000
    with pytest.raises(ValueError):
        tb.from_seconds_exact(Fraction(1, 3))


def test_rounding_only_at_export_half_up():
    assert to_milliseconds(Fraction(15, 10000)) == 2  # 1.5 ms -> 2
    assert to_milliseconds(Fraction(14999, 10000000)) == 1
    assert to_centiseconds(Fraction(1234, 1000)) == 123
    assert to_centiseconds(Fraction(1235, 1000)) == 124


def test_clock_parse_and_format():
    assert parse_clock("1:30") == 90
    assert parse_clock("0:01:30,250") == Fraction(361, 4)
    assert fmt_clock(Fraction(361, 4)) == "0:01:30.250"
    with pytest.raises(ValueError):
        parse_clock("")
