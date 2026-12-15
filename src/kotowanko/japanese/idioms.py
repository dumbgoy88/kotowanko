"""Idioms, set phrases and slang in a line, with their meaning, from the offline JMdict index.

A translator that renders 猫の手も借りたい word for word ("I want to borrow even a cat's paws") loses the
meaning ("we're desperately short-handed"), and お祈りメール is not a "prayer email" but a job rejection.
JMdict knows these: senses marked idiomatic expression, proverb or yojijukugo, phrase entries
("expressions") such as 空気を読む, and colloquial or slang compounds such as お祈りメール. We find them in a
line by UniDic dictionary forms, so conjugated uses match too (猫を被ってる matches 猫を被る), and hand the
translator their meaning as a hint.

Heuristic, labelled as such: a match says the words are there, not that the speaker meant them figuratively.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path

INDEX_VERSION = 4
IDIOM_TAGS = {"idiomatic expression": "idiom", "proverb": "proverb", "yojijukugo": "yojijukugo"}
SLANG_TAGS = {"colloquial", "slang", "Internet slang", "manga slang", "jocular, humorous term", "euphemistic"}
KINDS = ("idiom", "proverb", "yojijukugo", "expression", "slang")
# Phrase entries ("expressions") are mostly everyday language the translator already knows, and their first
# gloss is often the wrong sense (そういう → "which reminds me"), so they are not hinted by default.
DEFAULT_KINDS = ("idiom", "proverb", "yojijukugo", "slang")
# A headword must hold two content words (猫/手/借りる, 顔/広い), or be one kanji word of 3+ characters
# (嘘八百). One conjugated verb is ordinary grammar: 覚えてる must not read as 覚えてろ "you'll regret this!".
MIN_SINGLE_CHARS = 3
_CONTENT_POS = ("名詞", "動詞", "形容詞", "形状詞", "副詞", "代名詞", "連体詞")
_JAPANESE = re.compile(r"^[぀-ヿ㐀-鿿豈-﫿々〆ヶー・]+$")
_KANJI = re.compile(r"[㐀-鿿豈-﫿]")
_PAREN = re.compile(r"\s*\([^)]*\)")
# Tokens that do not change which phrase it is (punctuation, spaces).
_SKIP_POS = ("補助記号", "記号", "空白")
# Phrase entries that are plain politeness or grammar: no hint needed, and hints cost attention.
_DULL_TAGS = {"polite (teineigo) language", "honorific or respectful (sonkeigo) language",
              "humble (kenjougo) language", "archaic", "obsolete term", "rare term"}
_lock = threading.Lock()
_INDEX: dict[str, list[tuple[tuple[str, ...], str, str, str]]] | None = None


@dataclass(frozen=True)
class Idiom:
    surface: str  # the words as they appear in the line
    form: str  # the dictionary headword
    meaning: str  # short gloss of the idiomatic sense
    kind: str  # one of KINDS
    start: int
    end: int


def _gloss(glosses: list[str]) -> str:
    """Short meaning: up to two glosses without parenthetical notes."""
    out: list[str] = []
    for g in glosses:
        g = _PAREN.sub("", g).strip()
        if g and g not in out:
            out.append(g)
        if len(out) == 2 or sum(map(len, out)) > 60:
            break
    return "; ".join(out)


def _lemmas(tokens) -> tuple[str, ...]:
    from .dictionary import dictionary_form
    return tuple(dictionary_form(t) for t in tokens if t.pos1 not in _SKIP_POS)


def _classify(senses) -> tuple[str, list[str]] | None:
    """(kind, glosses) of the sense worth a hint, or None. Senses: [pos, glosses, misc, ...]."""
    hit = [s for s in senses if any(m in IDIOM_TAGS for m in s[2])]
    if hit:
        return next(IDIOM_TAGS[m] for m in hit[0][2] if m in IDIOM_TAGS), [g for s in hit for g in s[1]]
    if senses and set(senses[0][2]) & SLANG_TAGS:
        # only when slang is the main meaning: 三番 is "number three" first and restaurant slang for
        # "toilet" last, and that hint would be wrong in almost every line
        return "slang", list(senses[0][1])
    first = senses[0] if senses else None
    if first and any("expressions" in p for p in first[0]) and not set(first[2]) & _DULL_TAGS:
        return "expression", list(first[1])
    return None


def _cache_path() -> Path:
    from . import dictionary as D
    return D.dict_dir() / f"idioms-v{INDEX_VERSION}.json"


def _build() -> dict[str, list]:
    """Tokenise every candidate headword once; cached next to the dictionary index."""
    from . import dictionary as D
    from . import morph
    cache, index = _cache_path(), D.dict_dir() / "jmdict.sqlite"
    if cache.is_file() and index.is_file() and cache.stat().st_mtime >= index.stat().st_mtime:
        raw = json.loads(cache.read_text(encoding="utf-8"))
        return {k: [(tuple(a), b, c, d) for a, b, c, d in v] for k, v in raw.items()}
    out: dict[str, list] = {}
    seen: set[tuple] = set()
    with D._open() as db:
        for (data,) in db.execute("SELECT data FROM entries WHERE names=0"):
            _seq, forms, readings, senses, *_ = json.loads(data)
            found = _classify(senses)
            if not found:
                continue
            kind, glosses = found
            meaning = _gloss(glosses)
            if not meaning:
                continue
            for form in forms or readings:
                if not _JAPANESE.match(form):
                    continue  # "αにしてω", "〜を切った": symbols vanish in tokenising and leave bare grammar
                toks = morph.tokenize(form)
                lem = _lemmas(toks)
                content = sum(t.pos1 in _CONTENT_POS for t in toks)
                if not lem or not (content >= 2 or (len(toks) == 1 and len(form) >= MIN_SINGLE_CHARS
                                                    and _KANJI.search(form))):
                    continue
                if kind == "slang" and len(toks) == 1:
                    continue  # one-word slang (ドタキャン) is in the translator's vocabulary; compounds are not
                key = (lem, meaning)
                if key in seen:
                    continue
                seen.add(key)
                out.setdefault(lem[0], []).append((lem, form, meaning, kind))
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    tmp.replace(cache)
    return out


def index() -> dict[str, list]:
    """The phrase index, or {} when the dictionary or UniDic is missing (hints are optional)."""
    global _INDEX
    with _lock:
        if _INDEX is None:
            try:
                _INDEX = _build()
            except Exception:
                return {}
        return _INDEX


def find(line: str, tokens=None, kinds: tuple[str, ...] = DEFAULT_KINDS) -> list[Idiom]:
    """Phrases in ``line``, longest first, never overlapping."""
    idx = index()
    if not idx or not line.strip():
        return []
    from . import morph
    if tokens is None:
        try:
            tokens = morph.tokenize(line)
        except morph.MorphUnavailable:
            return []
    toks = [t for t in tokens if t.pos1 not in _SKIP_POS and t.offset >= 0]
    lem = _lemmas(toks)
    hits: list[Idiom] = []
    for i, first in enumerate(lem):
        for seq, form, meaning, kind in idx.get(first, ()):
            n = len(seq)
            if kind not in kinds or tuple(lem[i:i + n]) != seq:
                continue
            a = toks[i].offset
            b = toks[i + n - 1].offset + len(toks[i + n - 1].surface)
            if n == 1 and not _KANJI.search(line[a:b]):
                continue  # めちゃめちゃ is just a word; only a written 目茶目茶-style compound is a hit
            hits.append(Idiom(line[a:b], form, meaning, kind, a, b))
    hits.sort(key=lambda h: (-(h.end - h.start), h.start))
    taken: list[Idiom] = []
    for h in hits:
        if not any(h.start < t.end and t.start < h.end for t in taken):
            taken.append(h)
    return sorted(taken, key=lambda h: h.start)
