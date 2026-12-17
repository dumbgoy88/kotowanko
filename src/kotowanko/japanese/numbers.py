"""How numbers written in digits are read aloud (20 → ニジュウ), for timing sung or spoken text."""

from __future__ import annotations

import unicodedata

_DIGIT = ["", "イチ", "ニ", "サン", "ヨン", "ゴ", "ロク", "ナナ", "ハチ", "キュウ"]
_HUNDRED = {1: "ヒャク", 3: "サンビャク", 6: "ロッピャク", 8: "ハッピャク"}
_THOUSAND = {1: "セン", 3: "サンゼン", 8: "ハッセン"}
_BIG = [(10**12, "チョウ"), (10**8, "オク"), (10**4, "マン")]
# counters whose reading of 1–9 is native Japanese (みっつ, ふたり): the digit and the counter read together
_COUNTER = {
    "つ": {1: "ヒトツ", 2: "フタツ", 3: "ミッツ", 4: "ヨッツ", 5: "イツツ", 6: "ムッツ", 7: "ナナツ", 8: "ヤッツ",
          9: "ココノツ"},
    "人": {1: "ヒトリ", 2: "フタリ"},
}


def digits_value(text: str) -> int | None:
    """The number written in ASCII or full-width digits, or None."""
    plain = unicodedata.normalize("NFKC", text)
    return int(plain) if plain.isascii() and plain.isdigit() else None


def _below_10000(n: int) -> str:
    th, h, t, o = n // 1000, n // 100 % 10, n // 10 % 10, n % 10
    out = _THOUSAND.get(th, _DIGIT[th] + "セン") if th else ""
    out += _HUNDRED.get(h, _DIGIT[h] + "ヒャク") if h else ""
    out += ("" if t == 1 else _DIGIT[t]) + "ジュウ" if t else ""
    return out + _DIGIT[o]


def number_kana(n: int) -> str:
    """Katakana reading of a non-negative integer (2024 → ニセンニジュウヨン)."""
    if n == 0:
        return "ゼロ"
    out = ""
    for size, name in _BIG:
        if n >= size:
            out += _below_10000(n // size) + name
            n %= size
    return out + _below_10000(n)


def counter_kana(n: int, counter: str) -> str | None:
    """The reading of a number and the counter after it when they change together (3つ → ミッツ), else None."""
    return _COUNTER.get(counter, {}).get(n)
