"""Find character and other names in Japanese dialogue (heuristic, evidence-counted).

Evidence per surface form:
- ``proper``: UniDic tags it as a proper noun (人名 person, 地名 place, 一般 other);
- ``honorific``: it is directly followed by さん/くん/ちゃん/様/先輩/先生… or a title such as 社長;
- ``unknown``: the word is not in the dictionary (often a name or coined term);
- ``count`` / ``lines``: how often it recurs, at token boundaries only (学 never matches inside 大学).

Nothing here decides on its own that something *is* a name: ``classify`` turns the counts into a
labelled guess (``confidence``: high / medium / low), and low-confidence entries start disabled.
"""

from __future__ import annotations

import difflib
import re
from collections import Counter
from dataclasses import dataclass, field

from . import morph
from .romaji import Options, Token, is_kana, romanize_tokens, to_katakana

HONORIFICS = {"さん", "くん", "君", "ちゃん", "様", "さま", "先輩", "先生", "氏", "殿", "たん", "っち"}
TITLES = {"社長", "部長", "課長", "係長", "専務", "常務", "会長", "店長", "監督", "選手", "博士", "教授", "警部", "刑事",
          "隊長", "団長", "姫", "王子", "嬢", "兄", "姉"}
# words that take さん/ちゃん without being names (お母さん, 皆さん, お客さん, 運転手さん …)
NOT_NAMES = {"母", "父", "兄", "姉", "皆", "客", "奥", "坊", "爺", "婆", "叔父", "叔母", "伯父", "伯母", "おじ", "おば",
             "嬢", "赤", "お母", "お父", "お兄", "お姉", "お爺", "お婆", "おじい", "おばあ", "運転手", "店員", "先生",
             "先輩", "後輩", "社長", "部長", "課長", "係長", "会長", "専務", "常務", "店長", "監督", "刑事", "警部",
             "お嬢", "お客", "皆様", "皆さん", "あんた", "お前", "おまえ", "君", "僕", "俺", "私", "自分", "相手", "彼",
             "彼女", "その", "この", "あの", "どの", "誰", "何", "お巡り", "お医者", "看護師", "弁護士", "大家", "女将",
             "神", "仏", "王", "姫", "殿", "様", "ちゃん", "さん", "くん", "おっさん", "ばあ", "じい", "ねえ", "にい"}
_KANA_ONLY = re.compile(r"^[ァ-ヺー]+$")
_HAS_KANJI = re.compile(r"[㐀-鿿]")


@dataclass
class Candidate:
    surface: str
    reading: str = ""  # katakana, best guess
    kind: str = "person"  # person / place / other
    count: int = 0  # occurrences at token boundaries
    lines: int = 0
    proper: int = 0
    honorific: int = 0
    unknown: int = 0
    readings: Counter = field(default_factory=Counter)
    examples: list[str] = field(default_factory=list)

    def merge(self, other: "Candidate") -> None:
        for k in ("count", "lines", "proper", "honorific", "unknown"):
            setattr(self, k, getattr(self, k) + getattr(other, k))
        self.readings.update(other.readings)
        for e in other.examples:
            if len(self.examples) < 3 and e not in self.examples:
                self.examples.append(e)
        if self.kind != "person" and other.kind == "person":
            self.kind = "person"


def _is_noun(t: Token) -> bool:
    return t.pos1 in ("名詞", "代名詞") or (t.pos1 == "接頭辞" and t.surface in ("お", "ご"))


def _name_like(t: Token) -> bool:
    """A token that can be part of a name."""
    if t.pos1 != "名詞":
        return False
    return t.pos2 == "固有名詞" or t.unk or bool(_KANA_ONLY.match(t.surface)) or bool(_HAS_KANJI.search(t.surface))


def _reading(tokens: list[Token]) -> str:
    out = []
    for t in tokens:
        r = t.kana or (t.surface if is_kana(t.surface) else "")
        if not r:
            return ""
        out.append(to_katakana(r))
    return "".join(out)


def _spans(tokens: list[Token]) -> list[tuple[int, int, str]]:
    """(start, end, why) token ranges that look like names in one line."""
    spans: list[tuple[int, int, str]] = []
    i, n = 0, len(tokens)
    while i < n:
        t = tokens[i]
        if t.pos2 == "固有名詞" and t.pos1 == "名詞":
            j = i
            # 平 + 学 (姓 + 名) form one full name; keep consecutive person-name parts together
            while j + 1 < n and tokens[j + 1].pos2 == "固有名詞" and tokens[j + 1].pos3 == t.pos3 == "人名":
                j += 1
            spans.append((i, j + 1, "proper"))
            if j > i:  # the parts are used alone in dialogue too
                spans.extend((k, k + 1, "proper") for k in range(i, j + 1))
            i = j + 1
            continue
        i += 1
    # name + honorific / title: the run of name-like nouns right before it
    for k, t in enumerate(tokens):
        honor = (t.pos1 == "接尾辞" and t.surface in HONORIFICS) or (t.surface in TITLES and t.pos1 == "名詞")
        if not honor or k == 0:
            continue
        j = k
        while j > 0 and _name_like(tokens[j - 1]) and k - (j - 1) <= 3:
            j -= 1
        if j < k:
            spans.append((j, k, "honorific"))
    for k, t in enumerate(tokens):
        if t.unk and t.pos1 == "名詞" and len(t.surface) >= 2:
            spans.append((k, k + 1, "unknown"))
    return spans


def extract(lines: list[str]) -> dict[str, Candidate]:
    found: dict[str, Candidate] = {}
    for line in lines:
        if not line.strip():
            continue
        toks = morph.tokenize(line)
        seen_here: set[str] = set()
        for a, b, why in _spans(toks):
            part = toks[a:b]
            surface = "".join(t.surface for t in part)
            if surface in NOT_NAMES or len(surface) < 1 or not any(_name_like(t) for t in part):
                continue
            if len(surface) == 1 and not _HAS_KANJI.search(surface):
                continue  # single kana is never a useful glossary term
            c = found.get(surface)
            if c is None:
                kind = "person"
                if why == "proper" and all(t.pos3 == "地名" for t in part):
                    kind = "place"
                elif why in ("proper", "unknown") and not any(t.pos3 == "人名" for t in part):
                    kind = "other"
                c = found[surface] = Candidate(surface, kind=kind)
            if why == "honorific":
                c.kind = "person"
            setattr(c, why, getattr(c, why) + 1)
            r = _reading(part)
            if r:
                c.readings[r] += 1
            if surface not in seen_here and len(c.examples) < 3:
                c.examples.append(line)
            seen_here.add(surface)
    # occurrence counts at token boundaries for every candidate (the evidence above counts kinds)
    for line in lines:
        if not line.strip():
            continue
        toks = None
        for s, c in found.items():
            if s not in line:
                continue
            toks = toks or morph.tokenize(line)
            hits = count_at_boundaries(line, s, toks)
            if hits:
                c.count += hits
                c.lines += 1
    for c in found.values():
        c.reading = c.readings.most_common(1)[0][0] if c.readings else (to_katakana(c.surface) if is_kana(c.surface) else "")
    return found


def is_kana_name(surface: str) -> bool:
    """Written in katakana (or hiragana): the reading is the spelling, so romanising it is safe."""
    return is_kana(surface)


def count_at_boundaries(line: str, term: str, tokens: list[Token] | None = None) -> int:
    """Occurrences of ``term`` in ``line`` that start and end on token boundaries."""
    if not term or term not in line:
        return 0
    tokens = tokens if tokens is not None else morph.tokenize(line)
    starts = {t.offset for t in tokens if t.offset >= 0}
    ends = {t.offset + len(t.surface) for t in tokens if t.offset >= 0}
    n, pos = 0, line.find(term)
    while pos >= 0:
        if pos in starts and pos + len(term) in ends:
            n += 1
        pos = line.find(term, pos + 1)
    return n


_LAUGH = re.compile(r"([ハヒフヘホはひふへほ])\1")  # フフ, ハハ: a repeated syllable (ヒフミ is a name)


def not_a_name(surface: str) -> bool:
    """Never a name worth a glossary entry: numbers and Latin letters (the translator copies them), a syllable
    cut off by a small tsu (エリッ, ニャッ: a word broken off or an exclamation) and laughter (クフフ, ハハッ)."""
    if not surface or surface.isascii():
        return True
    if surface[-1] in "っッ":
        return True
    return is_kana(surface) and bool(_LAUGH.search(surface))


def suggest_only(c: Candidate, episodes: int = 1) -> str:
    """Why an entry is listed but not switched on automatically ("" = no reason). Measured on 224 enabled
    entries from eight anime episodes, judged by hand: repeated unknown words were names 4 times in 50
    (mostly misheard words), two-kana "dictionary names" once in 14 (ゴー, ブン, ゾノ), and ordinary kanji
    words used with an honorific (黒金くん for a lead called Kurogane) were mishearings 6 times in 10."""
    if c.unknown and not c.proper and not c.honorific:
        return "only evidence: an unknown word"
    if is_kana(c.surface) and len(c.surface) <= 2 and c.proper and not c.unknown and not c.honorific:
        return "two kana, rarely a name on their own"
    kanji_common = bool(_HAS_KANJI.search(c.surface)) and not c.proper and not c.unknown
    if kanji_common and episodes < 2:
        return "an ordinary word; needs a second episode"
    return ""


def classify(c: Candidate, episodes: int = 1) -> tuple[str, str]:
    """(confidence, reason) — a labelled heuristic, not a fact."""
    kanji_common = bool(_HAS_KANJI.search(c.surface)) and not c.proper and not c.unknown
    if c.honorific >= 2 and not kanji_common:
        return "high", f"used with an honorific or title {c.honorific}×"
    if c.proper and c.count >= 3 and c.kind == "person":
        return "high", f"dictionary person name, {c.count}×"
    if c.honorific >= 1 and (c.proper or _KANA_ONLY.match(c.surface) or c.unknown):
        return "medium", f"used with an honorific {c.honorific}×"
    if c.honorific >= 3:
        return "medium", f"used with an honorific {c.honorific}× (also a common word)"
    if c.proper and c.count >= 2:
        return "medium", f"dictionary proper noun ({c.kind}), {c.count}×"
    if c.unknown and c.count >= 3:
        return "medium", f"unknown word repeated {c.count}×"
    return "low", f"seen {c.count}×" + (" with an honorific" if c.honorific else "")


# --- English spellings -------------------------------------------------------------------------

_NAME_OPT = Options(system="hepburn", long_vowels="ascii", capitalize=True)


def romanize_name(reading: str) -> str:
    """Subtitle-style name spelling from a katakana reading: Tennoji, Yuki, Shinichi (no macrons)."""
    if not reading:
        return ""
    tok = Token(reading, reading, _pron(reading), "名詞", "固有名詞")
    out = romanize_tokens([tok], _NAME_OPT).replace("'", "").replace(" ", "")
    return out[:1].upper() + out[1:]


def _pron(kana: str) -> str:
    """Approximate UniDic pron: ou/uu/oo → ー so long vowels collapse like real names."""
    out = []
    for i, ch in enumerate(kana):
        prev = out[-1] if out else ""
        nxt = kana[i + 1] if i + 1 < len(kana) else ""
        if nxt and nxt in "アイウエオ":  # イノウエ: the ウ starts its own mora (Inoue), never a long vowel
            out.append(ch)
        elif ch in "ウ" and prev and _vowel(prev) in ("o", "u"):
            out.append("ー")
        elif ch == "オ" and prev and _vowel(prev) == "o":
            out.append("ー")
        else:
            out.append(ch)
    return "".join(out)


_O_ROW = set("オコソトノホモヨロゴゾドボポョォ")
_U_ROW = set("ウクスツヌフムユルグズヅブプュゥ")


def _vowel(ch: str) -> str:
    return "o" if ch in _O_ROW else "u" if ch in _U_ROW else ""


def _fold(s: str) -> str:
    s = s.lower()
    for a, b in (("ō", "o"), ("ū", "u"), ("ā", "a"), ("ē", "e"), ("ī", "i"), ("ou", "o"), ("oo", "o"), ("uu", "u")):
        s = s.replace(a, b)
    return re.sub(r"[^a-z]", "", s)


def similarity(a: str, b: str) -> float:
    fa, fb = _fold(a), _fold(b)
    if not fa or not fb:
        return 0.0
    return difflib.SequenceMatcher(None, fa, fb).ratio()


_EN_WORD = re.compile(r"[A-Z][a-zA-Z'’]+(?:[- ][A-Z][a-zA-Z'’]+)?")
_EN_HONORIFIC = re.compile(r"-(?:san|kun|chan|sama|senpai|sensei|dono|tan)$", re.I)


def english_mentions(text: str) -> list[str]:
    """Capitalised words (and two-word names) in an English line, honorific suffixes removed."""
    out = []
    for m in _EN_WORD.finditer(text or ""):
        w = _EN_HONORIFIC.sub("", m.group(0).replace("’", "'"))
        w = re.sub(r"'s\b", "", w)  # "Sakuragawa's Hinaka": the possessive is not part of the name
        out.append(w)
        if " " in w:
            out.extend(w.split(" "))
    return out


def best_mention(reading_romaji: str, english: str, threshold: float = 0.67) -> str | None:
    """The word in ``english`` that spells the name, if any."""
    best, score = None, threshold
    for w in english_mentions(english):
        s = similarity(reading_romaji, w)
        if s > score or (s == score and best is None):
            best, score = w, s
    return best
