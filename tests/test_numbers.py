"""Readings of numbers written in digits."""

from kotowanko.japanese.numbers import counter_kana, digits_value, number_kana


def test_number_kana():
    assert number_kana(0) == "ゼロ"
    assert number_kana(20) == "ニジュウ"
    assert number_kana(11) == "ジュウイチ"
    assert number_kana(300) == "サンビャク"
    assert number_kana(1983) == "センキュウヒャクハチジュウサン"
    assert number_kana(8000) == "ハッセン"
    assert number_kana(20000) == "ニマン"
    assert number_kana(100000000) == "イチオク"


def test_digits_and_counters():
    assert digits_value("１０") == 10 and digits_value("20") == 20 and digits_value("二十") is None
    assert counter_kana(3, "つ") == "ミッツ" and counter_kana(2, "人") == "フタリ" and counter_kana(3, "人") is None
