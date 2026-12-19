"""Usual kanji spellings for the translator.

Recognisers often write ordinary nouns in hiragana (はんにん, じけん), especially in children's shows,
and a small translation model then reads the kana as something else ("killed Han" for はんにん).
``with_usual_kanji`` rewrites such nouns to their usual kanji spelling (犯人, 事件) in the text sent
to the translator only; the subtitle keeps the Japanese as heard.

A word is rewritten only when every check passes: a hiragana-only noun of 3+ characters, whose
dictionary form (UniDic lemma) has kanji, and that JMdict lists as a common word with that reading
and does not mark "usually written using kana alone". Short words are skipped because a mis-split
line yields short false nouns (しょう in たい|しょう). Without the dictionary pack nothing changes.
"""

from __future__ import annotations

import functools
import re

_HIRAGANA = re.compile(r"[ぁ-ゖー]+")
_KANJI = re.compile(r"[\u3400-\u9fff]")
MIN_LENGTH = 3


@functools.lru_cache(maxsize=4096)
def _usual(surface: str, lemma: str) -> str | None:
    from . import dictionary

    try:
        entries = dictionary.lookup(lemma, surface, limit=5)
    except Exception:  # pack missing or unreadable: no hint
        return None
    for entry in entries:
        if lemma in entry.kanji and surface in entry.readings and entry.common:
            kana_alone = any("kana alone" in m or m == "uk" for s in entry.senses[:2] for m in s.misc)
            return None if kana_alone else lemma
    return None


_ready = False


def _dictionary_ready() -> bool:
    """Remembered once found, so installing the dictionary mid-session takes effect."""
    global _ready
    if not _ready:
        from . import dictionary

        _ready = dictionary.available()[0]
    return _ready


def with_usual_kanji(text: str, keep: tuple[str, ...] = ()) -> str:
    """``text`` with qualifying hiragana nouns spelled in kanji; ``keep`` substrings (names) untouched."""
    if not _HIRAGANA.search(text) or not _dictionary_ready():
        return text
    from . import morph

    try:
        tokens = morph.tokenize(text)
    except morph.MorphUnavailable:
        return text
    protected = [(m.start(), m.end()) for k in keep if k for m in re.finditer(re.escape(k), text)]
    out, pos = [], 0
    for t in tokens:
        a = t.offset
        if a < pos or a < 0:
            continue
        b = a + len(t.surface)
        if (t.pos1 == "名詞" and len(t.surface) >= MIN_LENGTH and _HIRAGANA.fullmatch(t.surface)
                and _KANJI.search(t.lemma or "") and not any(a < pe and b > ps for ps, pe in protected)):
            usual = _usual(t.surface, t.lemma)
            if usual:
                out.append(text[pos:a] + usual)
                pos = b
    out.append(text[pos:])
    return "".join(out)
