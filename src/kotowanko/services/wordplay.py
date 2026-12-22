"""Wordplay notes (dictionary only, heuristic): puns someone calls out and twisted idioms.

1. **Pun call-outs**: a line says ダジャレ / 洒落 / うまいこと言う / 座布団…; the lines just before it are searched
   for a word with a common homophone (至福 "bliss" / 私服 "plain clothes", both シフク).
2. **Twisted idioms**: a line holds the start of a known idiom or proverb but not the idiom itself
   (目に入れてもかわいくない ← 目に入れても痛くない), or reuses half of a four-character idiom said just before.
   Not a twist: the idiom conjugated (お鉢が回ってきた) or written another way that reads the same (三文の得).

A note marks the line with a heuristic ``wordplay`` flag (the editor shows it; the line's review state is left
alone) and goes to the review pass as a note. It says the words are there, not what the speaker meant; a
"twist" can also be a mishearing. Measured on eight anime episodes: few notes (about one an episode at most),
the ones kept right. Needs the offline dictionary and UniDic.
"""

from __future__ import annotations

import functools
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from ..project.store import Project

CALLOUT = re.compile(r"ダジャレ|駄洒落|だじゃれ|(?<![おオ御])洒落|(?<![おオ御])シャレ|(?<![おオ御])しゃれ|おやじギャグ|"
                     r"親父ギャグ|うまいこと言|上手いこと言|上手い事言|うまい事言|座布団|掛詞|かけ言葉|掛け言葉|寒いギャグ")
KANJI = re.compile(r"[㐀-鿿]")
IDIOM_TAGS = {"idiomatic expression", "proverb", "yojijukugo"}
LOOK_BACK = 4  # lines before a call-out that may hold the pun
YOJI_BACK = 10  # lines before a reused half of a four-character idiom


@dataclass
class WordplayResult:
    project: Path
    notes: list = field(default_factory=list)  # {"at", "line", "note"}

    def to_json(self) -> dict:
        return {"project": str(self.project), "notes": self.notes}


@functools.lru_cache(maxsize=1)
def _idioms() -> tuple[list, dict]:
    """(idiom headwords (text, gloss, yojijukugo?), index kanji → headword numbers)."""
    from ..japanese import dictionary as D
    out = []
    with D._open() as db:
        for (data,) in db.execute("SELECT data FROM entries WHERE names=0"):
            e = json.loads(data)
            if not e[1] or not any(IDIOM_TAGS & set(s[2]) for s in e[3]):
                continue
            gloss = next(s[1][0] for s in e[3] if IDIOM_TAGS & set(s[2]))
            yoji = any("yojijukugo" in s[2] for s in e[3])
            for k in e[1]:
                if len(k) >= (4 if yoji else 5):
                    out.append((k, gloss, yoji))
    by_kanji: dict[str, set] = {}
    for n, (k, _g, _y) in enumerate(out):
        for ch in set(KANJI.findall(k)):
            by_kanji.setdefault(ch, set()).add(n)
    return out, by_kanji


def _lcs(a: str, b: str) -> str:
    best, at = 0, 0
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best, at = cur[j], i
        prev = cur
    return a[at - best:at]


def _reading(text: str) -> str:
    from .lyrics import _reading as r
    return r(text)


@functools.lru_cache(maxsize=4096)
def _homophone(surface: str, reading: str) -> tuple[str, str] | None:
    """A common word read like ``surface`` but written differently, with its gloss."""
    from ..japanese import dictionary as D
    from ..japanese.romaji import to_katakana
    for e in D.lookup(to_katakana(reading), limit=30):
        if e.common and e.kanji and surface not in e.kanji and any(
                to_katakana(r) == to_katakana(reading) for r in e.readings):
            return e.kanji[0], e.senses[0].glosses[0]
    return None


def callout_puns(lines: list[str]) -> list[tuple[int, str]]:
    from ..japanese import dictionary as D, morph
    notes = []
    for i, text in enumerate(lines):
        if not CALLOUT.search(text):
            continue
        for k in range(i, max(-1, i - LOOK_BACK), -1):
            cands = []
            for t in morph.tokenize(lines[k]):
                if t.pos1 != "名詞" or t.pos2 in ("数詞", "代名詞") or len(t.surface) < 2 or not KANJI.search(t.surface):
                    continue
                if len(t.kana or "") < 3:
                    continue
                alt = _homophone(t.surface, t.kana)
                if alt:
                    cands.append((t.surface, t.kana, *alt))
            if cands:
                w, r, alt, gloss = cands[-1]
                own = D.lookup(w, limit=1)
                mine = own[0].senses[0].glosses[0] if own and own[0].senses else "?"
                notes.append((k, f"pun: {w} ({mine}) / {alt} ({gloss}), both read {r}"))
                break
    return notes


def twisted_idioms(lines: list[str]) -> list[tuple[int, str]]:
    from ..japanese import idioms
    table, by_kanji = _idioms()
    notes: list[tuple[int, str]] = []
    for i, text in enumerate(lines):
        chars = set(KANJI.findall(text))
        if len(chars) < 2:
            continue
        cands = {n for ch in chars for n in by_kanji.get(ch, ())}
        used = {h.form for h in idioms.find(text, kinds=idioms.KINDS)}  # the idiom itself, conjugated
        for n in sorted(cands):
            k, gloss, yoji = table[n]
            if k in text or any(u[:3] == k[:3] for u in used):
                continue  # said as it is (perhaps conjugated: お鉢が回ってきた), not twisted
            common = _lcs(k, text)
            if len(KANJI.findall(common)) < 2:
                continue
            at = text.find(common)
            if not yoji and len(common) >= 4 and len(common) / len(k) >= 0.5 and k.startswith(common):
                said = text[at:at + len(k)]
                if _reading(said) and _reading(said) == _reading(k):
                    continue  # the same words written another way (三文の得 / 三文の徳)
                if any(o.startswith(common) and o in text for o, _g, _y in table if o != k and len(o) > len(common)):
                    continue  # another idiom with the same start is said in full
                if not any(j == i and note.startswith(f"near {k[:3]}") for j, note in notes):
                    notes.append((i, f"near {k} ({gloss}): a twist on it, or misheard"))
            elif (yoji and len(common) == 2 and k.startswith(common)
                  and not KANJI.match(text[at + 2:at + 3] or "x") and not KANJI.match(text[at - 1:at] if at else "x")
                  and any(k in lines[j] for j in range(max(0, i - YOJI_BACK), i))
                  and not any(note.startswith(f"plays on {k}") for _j, note in notes)):
                notes.append((i, f"plays on {k} ({gloss}), said just before"))
    return notes


def find(lines: list[str]) -> list[tuple[int, str]]:
    """(line number, note) for every wordplay note, in line order (one note per idiom and line)."""
    out = sorted(set(callout_puns(lines) + twisted_idioms(lines)))
    seen, keep = set(), []
    for i, note in out:
        if (i, note.split(" (")[0]) not in seen:
            seen.add((i, note.split(" (")[0]))
            keep.append((i, note))
    return keep


def available() -> tuple[bool, str]:
    from ..japanese import dictionary, morph
    if not morph.available()[0]:
        return False, "UniDic is not installed"
    if not dictionary.available()[0]:
        return False, "the offline dictionary is not installed"
    return True, ""


def mark(project: Path) -> WordplayResult:
    """Find the notes and put them on the lines as heuristic ``wordplay`` flags (replacing earlier ones)."""
    res = WordplayResult(Path(project))
    with Project.open(project) as proj:
        segs = [s for s in proj.segments() if s.text_ja.strip()]
        notes = find([s.text_ja for s in segs])
        by_line: dict[int, list[str]] = {}
        for i, note in notes:
            by_line.setdefault(i, []).append(note)
        with proj.edit("Wordplay notes") as g:
            for i, seg in enumerate(segs):
                old = [f for f in seg.flags if f.get("code") == "wordplay"]
                new = [{"code": "wordplay", "heuristic": True, "detail": n} for n in by_line.get(i, [])]
                if old == new:
                    continue
                before = seg.snapshot()
                seg.flags = [f for f in seg.flags if f.get("code") != "wordplay"] + new
                g.update(seg, before)
        for i, note in notes:
            res.notes.append({"at": round(float(segs[i].start), 2), "line": segs[i].text_ja, "note": note})
    return res
