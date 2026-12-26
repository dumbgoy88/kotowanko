"""Split recognised Japanese into subtitle-sized lines using word timings.

Rules (in priority order):
* always break after sentence-final punctuation and at pauses ≥ ``hard_gap``;
* pieces longer than ``max_dur`` seconds or ``max_chars`` characters are split
  recursively at the best *safe* boundary, scored by pause length, punctuation,
  sentence-final grammar (UniDic) and balance between the halves;
* never split before a particle, auxiliary verb, suffix or punctuation, after
  a prefix, or inside a number;
* fragments shorter than ``min_dur`` merge into a neighbour.
Times come from the recogniser's word timestamps; no text is altered.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

SENT_END = "。！？!?"
NO_START_POS = {"助詞", "助動詞", "接尾辞", "補助記号"}
# compound particles (複合辞): に+とって, に+ついて, と+して, に+よって … must not be split
_COMPOUND_NEXT = ("とっ", "つい", "よっ", "よる", "より", "対し", "対す", "関し", "関す", "おい", "おけ", "かけ",
                  "めぐっ", "通し", "向け", "とり", "わたっ", "して", "し", "比べ", "従っ", "伴っ", "基づい", "応じ")


@dataclass
class Piece:
    start: float
    end: float
    text: str
    char_start: int
    char_end: int


@dataclass
class Settings:
    max_dur: float = 6.0
    max_chars: int = 28
    hard_gap: float = 0.6
    min_dur: float = 0.7
    min_chars: int = 2
    language: str = "ja"  # "en": breaks between words only (english/song_text.breaks)


def char_times(text: str, words: list[dict], seg_start: float, seg_end: float) -> list[tuple[float, float]]:
    """Per-character (start, end) from word timings; falls back to linear spread."""
    n = len(text)
    times: list[tuple[float, float] | None] = [None] * n
    pos = 0
    for w in words:
        wt = (w.get("text") or "").strip()
        if not wt or w.get("start") is None:
            continue
        idx = text.find(wt, pos)
        if idx < 0 or idx - pos > 3:  # word text does not line up: skip it
            continue
        ws = float(w["start"])
        we = float(w["end"]) if w.get("end") is not None else ws
        for k in range(len(wt)):
            a = ws + (we - ws) * k / len(wt)
            b = ws + (we - ws) * (k + 1) / len(wt)
            times[idx + k] = (a, b)
        pos = idx + len(wt)
    # fill gaps by interpolation between known neighbours
    known = [i for i, t in enumerate(times) if t is not None]
    if not known:
        step = (seg_end - seg_start) / max(1, n)
        return [(seg_start + i * step, seg_start + (i + 1) * step) for i in range(n)]
    for i in range(n):
        if times[i] is None:
            left = max((k for k in known if k < i), default=None)
            right = min((k for k in known if k > i), default=None)
            a = times[left][1] if left is not None else seg_start
            b = times[right][0] if right is not None else seg_end
            times[i] = (a, max(a, b))
    return times  # type: ignore[return-value]


def safe_boundaries(text: str, language: str = "ja") -> dict[int, float]:
    """Character offsets where a split is grammatically safe → grammar bonus."""
    if language == "en":
        from .english.song_text import breaks
        return breaks(text)
    try:
        from .japanese.morph import tokenize
        toks = tokenize(text)
    except Exception:  # no morphology: only punctuation and spaces are safe
        return {i + 1: (2.0 if c in SENT_END else 1.0) for i, c in enumerate(text[:-1]) if c in SENT_END + "、, "}
    out: dict[int, float] = {}
    off = 0
    prev = None
    for i, t in enumerate(toks):
        start = text.find(t.surface, off)
        if start < 0:
            continue
        off = start + len(t.surface)
        if prev is not None and start > 0:
            ok = t.pos1 not in NO_START_POS and prev.pos1 != "接頭辞"
            if prev.surface[-1:].isdigit() and t.surface[:1].isdigit():
                ok = False
            if prev.cform.startswith("連体形"):  # attributive form modifies what follows: いい|もの
                ok = False
            if prev.pos1 == "助詞" and prev.surface in ("に", "と", "を") and t.surface.startswith(_COMPOUND_NEXT):
                ok = False
            if t.pos1 == "名詞" and t.pos2 in ("普通名詞",) and t.lemma in ("事", "物", "所", "為", "訳", "筈",
                                                                       "儘", "様", "積もり", "時"):
                ok = False  # formal nouns こと/もの/まま… belong to the preceding clause
            if ok:
                bonus = 0.0
                if prev.surface[-1:] in SENT_END:
                    bonus = 5.0
                elif prev.surface[-1:] in "、,":
                    bonus = 2.0
                elif prev.pos1 == "助詞" and prev.pos2 == "終助詞":
                    bonus = 2.5
                elif prev.pos1 in ("助動詞", "動詞", "形容詞") and t.pos1 in ("名詞", "代名詞", "感動詞", "副詞",
                                                                    "接続詞", "連体詞"):
                    bonus = 1.5  # predicate followed by a new phrase: likely clause/sentence end
                elif prev.pos1 == "助詞" and prev.pos2 in ("接続助詞",):
                    bonus = 1.0
                elif t.pos1 == "感動詞":
                    bonus = 1.0
                out[start] = bonus
        prev = t
    return out


def clip_to_speech(start: float, end: float, spans: list[tuple[float, float]],
                   min_dur: float = 0.3) -> tuple[float, float, bool]:
    """Shrink [start, end] to the speech it overlaps.  Returns (start, end, has_speech)."""
    over = [(a, b) for a, b in spans if b > start and a < end]
    if not over:
        return start, end, False
    s = max(start, over[0][0])
    e = min(end, over[-1][1])
    if e - s < min_dur:
        mid = (s + e) / 2
        s, e = max(start, mid - min_dur / 2), min(end, mid + min_dur / 2)
    return s, e, True


def sentence_ends(text: str) -> dict[int, int]:
    """Character offsets inside ``text`` where a sentence ends → how sure: 3 written punctuation, 2 grammar (a final
    particle or closing verb form, then something new), 1 a comma, a space or an interjection."""
    out: dict[int, int] = {}
    for m in re.finditer(r"[。！？!?…]+[」』）)]*|[、,\s]+", text):
        if 0 < m.end() < len(text):
            out[m.end()] = 1 if m.group()[0] in "、," or m.group().isspace() else 3
    try:
        from .japanese.morph import tokenize
        toks = [t for t in tokenize(text) if t.offset >= 0]
    except Exception:  # no morphology: written marks only
        return out
    for t, nxt in zip(toks, toks[1:]):
        if nxt.pos1 in NO_START_POS or t.pos1 in ("接頭辞", "補助記号") or nxt.offset in out:
            continue
        if nxt.pos2.startswith("非自立") and t.cform.startswith(("連用形", "未然形", "語幹")):
            continue  # inside one verb: 気にし|ない, わかり|やすい
        if nxt.lemma.split("-")[0] in ("言う", "という"):
            continue
        if (t.pos1 == "助詞" and t.pos2 == "終助詞") or t.cform.startswith(("終止形", "命令形", "意志推量形")):
            out[nxt.offset] = 2
        elif "感動詞" in (t.pos1, nxt.pos1):
            out[nxt.offset] = 1
    return out


def segment(text: str, words: list[dict], seg_start: float, seg_end: float, settings: Settings | None = None,
            times: list[tuple[float, float]] | None = None, cuts: list[int] | None = None) -> list[Piece]:
    """``times`` (per character of the stripped text) and ``cuts`` replace the word times and the hard breaks."""
    s = settings or Settings()
    raw = text
    lead = len(raw) - len(raw.lstrip())
    text = raw.strip()
    if not text:
        return []
    times = times or char_times(text, words, seg_start, seg_end)
    bounds = safe_boundaries(text, s.language)

    def gap_at(i: int) -> float:
        before = i - 1
        while s.language == "en" and before > 0 and text[before].isspace():  # the pause sits on the space
            before -= 1
        return max(0.0, times[i][0] - times[before][1]) if 0 < i < len(text) else 0.0

    # 1. hard breaks
    if cuts is None:
        cuts = [i for i, b in bounds.items() if b >= 5.0 or gap_at(i) >= s.hard_gap]
    cuts = sorted(cuts)

    def piece(a: int, b: int) -> Piece:
        return Piece(times[a][0], times[b - 1][1], text[a:b], a + lead, b + lead)

    spans = []
    prev = 0
    for c in cuts + [len(text)]:
        if c > prev:
            spans.append((prev, c))
            prev = c

    # 2. recursive split of long pieces
    def split(a: int, b: int) -> list[tuple[int, int]]:
        dur = times[b - 1][1] - times[a][0]
        if (dur <= s.max_dur and (b - a) <= s.max_chars) or b - a < 2 * s.min_chars:
            return [(a, b)]
        best, best_score = None, float("-inf")
        for i, bonus in bounds.items():
            if not (a + s.min_chars <= i <= b - s.min_chars):
                continue
            left = times[i - 1][1] - times[a][0]
            right = times[b - 1][1] - times[i][0]
            balance = abs(left - right) / max(dur, 1e-6)
            score = 6.0 * min(gap_at(i), 1.0) + bonus - 2.5 * balance
            if score > best_score:
                best, best_score = i, score
        if best is None:  # no safe boundary: keep long rather than break a word
            return [(a, b)]
        return split(a, best) + split(best, b)

    out: list[tuple[int, int]] = []
    for a, b in spans:
        out += split(a, b)
    # 3. merge tiny fragments
    merged: list[tuple[int, int]] = []
    for a, b in out:
        dur = times[b - 1][1] - times[a][0]
        tiny = (b - a) < s.min_chars or dur < s.min_dur
        if merged and tiny and text[a:b].strip(SENT_END + "、 ") == "":
            merged[-1] = (merged[-1][0], b)  # lone punctuation joins the previous line
        elif merged and tiny and (times[a][0] - times[merged[-1][1] - 1][1]) < s.hard_gap \
                and (b - merged[-1][0]) <= s.max_chars:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return [piece(a, b) for a, b in merged]
