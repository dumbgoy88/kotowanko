from fractions import Fraction

from kotowanko.formats.srt import parse_srt, write_srt
from kotowanko.formats.txt import write_txt


def test_srt_round_trip_unicode_multiline():
    rows = [(Fraction(1, 3), Fraction(5, 2), "昨日、学校に行かなかった。"),
            (Fraction(3), Fraction(4), "一行目\n二行目「かっこ」"),
            (Fraction(5), Fraction(6), "   "),  # blank lines are skipped
            (Fraction(3600 * 2 + 1, 1), Fraction(3600 * 2 + 2), "ワン🐾")]
    text = write_srt(rows)
    ev = parse_srt(text)
    assert [e.text for e in ev] == ["昨日、学校に行かなかった。", "一行目\n二行目「かっこ」", "ワン🐾"]
    assert ev[0].start_ms == 333 and ev[0].end_ms == 2500
    assert ev[2].start_ms == 7_201_000
    assert [e.index for e in ev] == [1, 2, 3]


def test_parse_srt_bom_crlf_and_missing_blank_line():
    raw = "﻿1\r\n00:00:01,000 --> 00:00:02,500\r\nあ\r\n2\r\n00:00:03,000 --> 00:00:04,000\r\nい\r\n"
    ev = parse_srt(raw)
    assert [(e.start_ms, e.end_ms, e.text) for e in ev] == [(1000, 2500, "あ"), (3000, 4000, "い")]


def test_zero_length_events_get_one_ms():
    ev = parse_srt(write_srt([(Fraction(1), Fraction(1), "x")]))
    assert ev[0].end_ms == ev[0].start_ms + 1


def test_txt_pure_text():
    assert write_txt([(Fraction(0), Fraction(1), "あ"), (Fraction(1), Fraction(2), "")]) == "あ\n"
