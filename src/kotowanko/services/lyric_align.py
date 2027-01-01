"""Time pasted lyrics against what the recogniser heard (the text is yours; only the timing is found).

Recognising sung Japanese is unreliable, but finding *where* known words are sung is much easier: both the
lyrics and the recognised text are turned into their pronunciation in kana (UniDic), and the two kana
sequences are aligned (Needleman–Wunsch: same kana scores, same vowel scores a little, because singing blurs
consonants; extra recognised sounds before, after and in between cost little, because the recogniser also
hears fillers and backing vocals). Every lyric kana that lines up with a heard one takes its time; the rest
are interpolated between those anchors. Lines where few sounds matched are flagged ``lyric_timing_guess``.

Each recognition run of the song (first pass and second hearing) is tried; the best-matching one is used.
The result replaces the project's lines (one edit, Ctrl+Z undoes it) and stores per-character times, so the
karaoke export and the lyrics video light up each character when it is sung.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable

from ..project.store import Project, ProjectError, Segment, new_id
from ..timebase import TimeBase

ProgressFn = Callable[[float, str], None]
MATCH, SAME_VOWEL, MISMATCH = 2.0, 0.5, -1.0
SKIP_LYRIC, SKIP_HEARD = -1.0, -0.4  # a lyric sound not heard / a heard sound not in the lyrics
GUESS_BELOW = 0.35  # share of a line's sounds that must line up, or its timing is flagged as estimated
FIRST_WORD_GAP = 1.5  # seconds of silence after a segment's first word that mark its time as a glitch
MAX_SECONDS_PER_CHAR = 1.2  # a held note can be long, but not longer than this per character
FAR = 1.5  # a line the aligner is not sure of and puts this many seconds from where it was heard keeps its place
SECONDS_PER_KANA = 0.28  # sung pace, for sounds before the first or after the last anchor
# singing the sheet leaves out (a verse missing from a lyrics site): this many heard sounds over this many seconds
# that line up with no lyric, interrupted by at most one lyric line's sounds (the line they pull out of place)
UNLISTED_MIN_SOUNDS = 8
UNLISTED_MIN_SECONDS = 4.0

_ROWS = {"ア": "アカサタナハマヤラワガザダバパァャヮヵ", "イ": "イキシチニヒミリギジヂビピィ",
         "ウ": "ウクスツヌフムユルグズヅブプゥュヴ", "エ": "エケセテネヘメレゲゼデベペェヶ",
         "オ": "オコソトノホモヨロヲゴゾドボポォョ"}
VOWEL = {c: v for v, row in _ROWS.items() for c in row}


@dataclass(frozen=True)
class Reading:
    """How one language's lyrics are lined up with what was heard (Japanese below, English in ``english_song``)."""
    units: Callable  # line → [(sound, offset)], what the two are compared by
    heard: Callable  # (project, run id) → [(sound, start, end)]
    align: Callable  # (lyric sounds, heard sounds) → (index of the heard sound for each or None, score)
    refine: Callable  # times each syllable with the karaoke aligner, in place; → (lines timed, singing that is in none, unsure lines)
    pace: float  # seconds a sound takes, before the first and after the last anchor
    unlisted: int  # this many sounds the lyrics do not have are worth telling the user
    fine_engine: str | tuple[str, ...]  # engines whose word times are the finer ones
    nothing: str  # what to say when the lyrics have no sounds


@dataclass
class AlignResult:
    project: Path
    lines: int
    matched: float  # share of lyric sounds lined up with heard ones
    guessed: int  # lines flagged lyric_timing_guess
    run: str | None
    elapsed_s: float
    tried: dict = field(default_factory=dict)  # run id → matched share
    refined: int = 0  # lines whose syllables the karaoke aligner timed (services/karaoke_timing.py)
    fine_timing_error: str = ""
    unlisted: list = field(default_factory=list)  # {"start", "end", "heard"}: sung, but not in the pasted lyrics

    def to_json(self) -> dict:
        d = dict(self.__dict__)
        d["project"] = str(self.project)
        return d


@dataclass
class LyricLine:
    ja: str  # the sung line (Japanese, or English that is sung as such)
    en: str | None = None  # a translation pasted next to it
    sung_english: bool = False
    row: int | None = field(default=None, compare=False)  # the line of the text it was
    at: tuple[float, float] | None = field(default=None, compare=False)  # when its cue shows, in subtitles (``uploaded_lyrics``)


def _has_japanese(text: str) -> bool:
    return any("\u3040" <= c <= "\u30ff" or "\u4e00" <= c <= "\u9fff" or c == "々" for c in text)


def _letters(text: str) -> str:
    import unicodedata
    plain = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in plain if "a" <= c <= "z")


def _is_romaji_of(ascii_line: str, ja_line: str) -> bool:
    import difflib
    from . import romanize as rz
    try:
        reading = rz.romanize_text(ja_line, rz.options_from(None))
    except Exception:
        return False
    a, b = _letters(ascii_line), _letters(reading)
    collapse = lambda x: x.replace("ou", "o").replace("oo", "o").replace("uu", "u").replace("aa", "a")  # noqa: E731
    return bool(a and b) and difflib.SequenceMatcher(None, collapse(a), collapse(b)).ratio() >= 0.6


_LRC_TIME = re.compile(r"^(?:\[\d+:\d\d(?:[.:]\d+)?\]\s*)+")  # a timed sheet: [00:12.34]


def _is_section_header(line: str) -> bool:
    """[Verse 1], [ヴァース1], 【サビ】, [歌手「曲名」 歌詞]: labels, not sung."""
    return len(line) >= 2 and (line[0], line[-1]) in {("[", "]"), ("［", "］"), ("【", "】")}


def _is_site_junk(line: str) -> bool:
    """Lines lyrics sites add: Genius's "123Embed" trailer and Mojim's watermark (which replaces a sung line)."""
    return bool(re.fullmatch(r"\d*Embed", line)) or line.startswith("もっと沢山の歌詞は")


def parse_lyrics(text: str) -> list[LyricLine]:
    """The sung lines of a pasted lyric sheet.

    Sheets often interleave each Japanese line with its romaji and a translation (in any order). When they
    do, romaji lines are dropped and a translation line next to its Japanese line becomes that line's English.
    Lines without Japanese that stand apart (a chorus of "KNOCK KNOCK KNOCK") are sung English."""
    blocks: list[list[str]] = [[]]
    rows: list[list[int]] = [[]]
    skipping = False  # inside a lyrics site's "You might also like" list
    for row, raw in enumerate((text or "").splitlines()):
        line = _LRC_TIME.sub("", raw.strip()).replace("\u3000", " ").strip()
        header = bool(line) and _is_section_header(line)
        if skipping and line and not header:
            continue
        skipping = False
        if line.lower() == "you might also like":
            skipping = True
            line = ""
        elif header or _is_site_junk(line):
            line = ""  # a header ends a stanza like a blank line does
        if line:
            blocks[-1].append(line)
            rows[-1].append(row)
        elif blocks[-1]:
            blocks.append([])
            rows.append([])
    blocks, rows = [b for b in blocks if b], [r for r in rows if r]
    japanese = [(bi, i) for bi, b in enumerate(blocks) for i, line in enumerate(b) if _has_japanese(line)]

    def beside(bi: int, i: int, step: int) -> bool:
        """There is a line without Japanese ``step`` lines from a Japanese one, in its group."""
        b, one = blocks[bi], 1 if step > 0 else -1
        return 0 <= i + step < len(b) and not any(_has_japanese(b[k]) for k in range(i + one, i + step + one, one))
    romaji: set[tuple[int, int]] = set()
    for bi, i in japanese:
        k = next((i + d for d in (1, -1, 2, -2) if beside(bi, i, d) and _is_romaji_of(blocks[bi][i + d], blocks[bi][i])),
                 None)
        if k is not None:
            romaji.add((bi, k))
    en_for: dict[tuple[int, int], int] = {}
    if japanese and len(romaji) * 3 >= len(japanese):
        # a sheet keeps to one order: the translation is where most lines have one (in "Japanese, romaji, English, Japanese…"
        # two lines below; one line above there is the translation of the line before)
        where = {d: [(bi, i) for bi, i in japanese if beside(bi, i, d) and (bi, i + d) not in romaji] for d in (1, -1, 2, -2)}
        step = max(where, key=lambda d: len(where[d]))
        en_for = {(bi, i): i + step for bi, i in where[step]}
    used = {(bi, k) for (bi, _i), k in en_for.items()} | romaji
    out: list[LyricLine] = []
    for bi, b in enumerate(blocks):
        for i, line in enumerate(b):
            if (bi, i) in used:
                continue
            en = en_for.get((bi, i))
            out.append(LyricLine(line, None if en is None else b[en], sung_english=not _has_japanese(line),
                                 row=rows[bi][i]))
    return out


_LABEL = re.compile(r"(?:(?:pre|post)[- ]?)?(?:verse|chorus|bridge|intro|outro|hook|refrain|interlude|break|"
                    r"instrumental|solo|coda)\b[\s\d.:()\-–x×]*", re.IGNORECASE)
_TIMES_SUNG = re.compile(r"\s*[(\[]?\s*(?:[x×]\s?([2-9])|([2-9])\s?[x×])\s*[)\]]?$", re.IGNORECASE)


def parse_english(text: str) -> list[LyricLine]:
    """The sung lines of an English sheet: section labels without brackets ("Chorus:") are dropped, and a line
    marked (x2) is sung twice."""
    out: list[LyricLine] = []
    for x in parse_lyrics(text):
        if _LABEL.fullmatch(x.ja):
            continue
        m = _TIMES_SUNG.search(x.ja)
        line = x.ja[:m.start()].rstrip() if m else x.ja
        out += [LyricLine(line, None, sung_english=True, row=x.row)] * (int(m.group(1) or m.group(2)) if m and line else 1)
    return out


def clean_lyrics(text: str) -> list[str]:
    """The sung lines only (see ``parse_lyrics``)."""
    return [x.ja for x in parse_lyrics(text)]


def _kana(text: str) -> list[tuple[str, int]]:
    """(katakana sound, character offset in ``text``) for each sound; ー becomes the vowel before it."""
    from ..japanese import morph
    from ..japanese.numbers import counter_kana, digits_value, number_kana
    from ..japanese.romaji import to_katakana
    out: list[tuple[str, int]] = []
    tokens = morph.tokenize(text)
    skip = -1
    for ti, t in enumerate(tokens):
        if t.pos1 == "補助記号" or ti == skip:
            continue
        surface = t.surface
        if (n := digits_value(surface)) is not None:  # 20 世紀 → ニジュウ, 3つ → ミッツ
            nxt = tokens[ti + 1] if ti + 1 < len(tokens) else None
            both = counter_kana(n, nxt.surface) if nxt and nxt.offset == t.offset + len(surface) else None
            if both:
                surface, skip = surface + nxt.surface, ti + 1
            reading = both or number_kana(n)
        elif _has_japanese(surface):
            reading = to_katakana(t.pron or t.kana or (surface if _is_kana(surface) else ""))
        elif surface.isascii() and any(c.isalpha() for c in surface):
            # English sung the Japanese way: the dictionary would spell it out (ケー・エヌ・オー…), so read it
            # roughly as katakana instead (KNOCK → ノック; same-vowel matching absorbs ナック)
            reading = latin_kana(surface)
        else:
            continue
        units = [c for c in reading if VOWEL.get(c) or c in "ンーッ"]
        if not units:
            continue
        n, m = len(surface), len(units)
        for i, u in enumerate(units):
            if u == "ー":
                prev = out[-1][0] if out else ""
                u = VOWEL.get(prev, "ー")
            out.append((u, max(0, t.offset) + min(n - 1, i * n // m)))
    return out


_K = {"": "アイウエオ", "k": "カキクケコ", "s": "サシスセソ", "t": "タチツテト", "n": "ナニヌネノ",
      "h": "ハヒフヘホ", "m": "マミムメモ", "y": "ヤイユエヨ", "r": "ラリルレロ", "w": "ワイウエオ",
      "g": "ガギグゲゴ", "z": "ザジズゼゾ", "d": "ダヂヅデド", "b": "バビブベボ", "p": "パピプペポ"}
_SPECIAL = {"f": "ファフィフフェフォ", "j": "ジャジジュジェジョ", "sh": "シャシシュシェショ",
            "ch": "チャチチュチェチョ"}


def latin_kana(word: str) -> str:
    """A rough katakana reading of an English word as Japanese singers pronounce it (KNOCK → ノック)."""
    w = "".join(c for c in word.lower() if "a" <= c <= "z")
    if len(w) > 3 and w.endswith("e") and w[-2] not in "aiueo":
        w = w[:-1]  # silent e: shine, love
    if len(w) > 1 and w.endswith("h") and w[-2] in "aiueo":
        w = w[:-1]  # oh, yeah
    if len(w) > 2 and w.endswith("y") and w[-2] not in "aiueo":
        w = w[:-1] + "ii"  # baby
    for a, b in (("igh", "ai"), ("gh", ""), ("kn", "n"), ("wr", "r"), ("ph", "f"), ("tch", "1"), ("ch", "1"),
                 ("sh", "2"), ("ck", "kk"), ("th", "s"), ("x", "ks"), ("q", "k"), ("ce", "se"), ("ci", "si"),
                 ("c", "k"), ("l", "r"), ("v", "b"), ("ea", "ii"), ("ee", "ii"), ("oo", "uu"), ("ou", "au")):
        w = w.replace(a, b)
    w = w.replace("1", "C").replace("2", "S")  # ch / sh, kept apart from c → k above
    out, i = [], 0
    vowels = "aiueo"
    while i < len(w):
        c = w[i]
        if c in vowels:
            out.append(_K[""][vowels.index(c)])
            i += 1
            continue
        if c == "y" and (i + 1 >= len(w) or w[i + 1] not in vowels):
            out.append("イ")
            i += 1
            continue
        if c == "n" and (i + 1 >= len(w) or w[i + 1] not in vowels + "y"):
            out.append("ン")
            i += 1
            continue
        if i + 1 < len(w) and w[i + 1] == c and c not in "SC":  # doubled consonant: a small pause (ッ)
            out.append("ッ")
            i += 1
            continue
        cons = {"S": "sh", "C": "ch"}.get(c, c)
        j = i + 1
        vowel = w[j] if j < len(w) and w[j] in vowels else None
        table = _SPECIAL.get(cons)
        if table:
            v = vowel or "u"
            idx = vowels.index(v)
            # fixed-width syllables: ファ フィ フ フェ フォ / ジャ ジ ジュ ジェ ジョ (two, one, two, two, two)
            parts = {"f": ["ファ", "フィ", "フ", "フェ", "フォ"], "j": ["ジャ", "ジ", "ジュ", "ジェ", "ジョ"],
                     "sh": ["シャ", "シ", "シュ", "シェ", "ショ"], "ch": ["チャ", "チ", "チュ", "チェ", "チョ"]}[cons]
            out.append(parts[idx])
        elif cons in _K:
            v = vowel or ("o" if cons in "td" else "u")
            out.append(_K[cons][vowels.index(v)])
        else:
            out.append("ウ")
        i = j + (1 if vowel else 0)
    return "".join(out)


def _is_kana(text: str) -> bool:
    from ..japanese.romaji import is_kana
    return is_kana(text)


def heard_sounds(proj: Project, run_id: str) -> list[tuple[str, float, float]]:
    """(sound, start s, end s) for everything a run heard, in order."""
    run = next(r for r in proj.runs() if r["id"] == run_id)
    origin = float(Fraction(json.loads(run["audio_json"] or "{}").get("origin", "0")))
    rows = proj.db.execute("SELECT text, words_json, start_ticks, end_ticks, tb_num, tb_den FROM raw_segments "
                           "WHERE run_id=? ORDER BY seq", (run_id,)).fetchall()
    out: list[tuple[str, float, float]] = []
    for text, words_json, s_t, e_t, num, den in rows:
        text = (text or "").strip()
        if not text:
            continue
        seg_s, seg_e = float(s_t * Fraction(num, den)), float(e_t * Fraction(num, den))
        # a start and end time for every character of the text, from the recogniser's word times
        starts: list[float | None] = [None] * len(text)
        ends: list[float | None] = [None] * len(text)
        pos = 0
        words = [w for w in json.loads(words_json or "[]") if (w.get("text") or "").strip()
                 and w.get("start") is not None]
        if len(words) >= 2 and words[1]["start"] - (words[0].get("end") or words[0]["start"]) > FIRST_WORD_GAP:
            # Whisper's other first-word glitch: stamped at the segment start, then seconds of nothing
            n0 = len(words[0]["text"].strip())
            words[0] = dict(words[0], start=words[1]["start"] - 0.35 * n0, end=words[1]["start"])
        for w in words:
            wt = w["text"].strip()
            at = text.find(wt, pos)
            if at < 0:
                continue
            ws = origin + float(w["start"])
            we = origin + float(w["end"]) if w.get("end") is not None else ws + 0.2
            # Whisper often stamps a segment's first word as starting where the previous segment ended
            # (幸 21.6 s, せ 27.0 s): a word far longer than it could be sung starts shortly before its end
            longest = MAX_SECONDS_PER_CHAR * len(wt) + 0.3
            if we - ws > longest:
                ws = we - MAX_SECONDS_PER_CHAR * len(wt)
            ws, we = min(max(ws, seg_s), seg_e), min(max(we, seg_s), seg_e)
            for k in range(len(wt)):
                starts[at + k] = ws + (we - ws) * k / len(wt)
                ends[at + k] = ws + (we - ws) * (k + 1) / len(wt)
            pos = at + len(wt)
        _fill(starts, seg_s, seg_e)
        _fill(ends, seg_s, seg_e)
        units = _kana(text)
        for i, (u, ch) in enumerate(units):
            # several sounds on one character (a kanji): spread them over the character's time
            same = [k for k, (_u, c) in enumerate(units) if c == ch]
            k, n = same.index(i), len(same)
            a, b = starts[ch], max(ends[ch], starts[ch])
            out.append((u, a + (b - a) * k / n, a + (b - a) * (k + 1) / n))
    return out


def _fill(xs: list, lo: float, hi: float) -> None:
    """Interpolate missing values in place between known ones (ends: the segment bounds)."""
    known = [(i, x) for i, x in enumerate(xs) if x is not None]
    if not known:
        for i in range(len(xs)):
            xs[i] = lo + (hi - lo) * i / max(1, len(xs))
        return
    pts = [(-1, lo), *known, (len(xs), hi)]
    for (i0, x0), (i1, x1) in zip(pts, pts[1:]):
        for i in range(i0 + 1, i1):
            xs[i] = x0 + (x1 - x0) * (i - i0) / (i1 - i0)


def align(lyric: list[str], heard: list[str]) -> tuple[list[int | None], float]:
    """For each lyric sound, the index of the heard sound it lines up with (or None), and the score.

    Global on the lyrics, free at both ends of what was heard (intro chatter, outro)."""
    L, R = len(lyric), len(heard)
    W = R + 1
    lv = [VOWEL.get(c, c) for c in lyric]
    hv = [VOWEL.get(c, c) for c in heard]
    ptr = bytearray((L + 1) * W)  # 0 diagonal, 1 up (lyric skipped), 2 left (heard skipped)
    prev = [0.0] * W  # leading heard sounds are free
    for j in range(1, W):
        ptr[j] = 2
    for i in range(1, L + 1):
        a, av = lyric[i - 1], lv[i - 1]
        cur = [0.0] * W
        cur[0] = prev[0] + SKIP_LYRIC
        row = i * W
        ptr[row] = 1
        for j in range(1, W):
            b = heard[j - 1]
            d = prev[j - 1] + (MATCH if a == b else SAME_VOWEL if av == hv[j - 1] else MISMATCH)
            u = prev[j] + SKIP_LYRIC
            left = cur[j - 1] + SKIP_HEARD
            if d >= u and d >= left:
                cur[j], ptr[row + j] = d, 0
            elif u >= left:
                cur[j], ptr[row + j] = u, 1
            else:
                cur[j], ptr[row + j] = left, 2
        prev = cur
    j = max(range(W), key=lambda k: prev[k])  # trailing heard sounds are free
    score = prev[j]
    out: list[int | None] = [None] * L
    i = L
    while i > 0:
        p = ptr[i * W + j] if j > 0 else 1
        if p == 0:
            if lyric[i - 1] == heard[j - 1] or lv[i - 1] == hv[j - 1]:
                out[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif p == 1:
            i -= 1
        else:
            j -= 1
    return out, score


def _times(match: list[int | None], heard: list[tuple[str, float, float]], end_of_audio: float,
           pace: float = SECONDS_PER_KANA) -> list[float]:
    """A start time for every lyric sound: its heard sound's, else interpolated between anchors."""
    t: list[float | None] = [heard[m][1] if m is not None else None for m in match]
    anchors = [i for i, x in enumerate(t) if x is not None]
    if not anchors:
        return [0.0] * len(t)
    first, last = anchors[0], anchors[-1]
    for i in range(first):
        t[i] = max(0.0, t[first] - pace * (first - i))
    for i in range(last + 1, len(t)):
        t[i] = min(end_of_audio, t[last] + pace * (i - last))
    for a, b in zip(anchors, anchors[1:]):
        for i in range(a + 1, b):
            t[i] = t[a] + (t[b] - t[a]) * (i - a) / (b - a)
    # never backwards (a bad anchor would otherwise make a line end before it starts)
    for i in range(1, len(t)):
        t[i] = max(t[i], t[i - 1])
    return t  # type: ignore[return-value]


def char_times(text: str, sounds: list[tuple[str, float, float]], start: float, end: float) -> list[float] | None:
    """When each character of ``text`` is sung, from a run's heard sounds between ``start`` and ``end``."""
    window = [h for h in sounds if start - 0.3 <= h[1] <= end + 0.3]
    units = _kana(text)
    if not units or not window:
        return None
    match, _ = align([u for u, _c in units], [h[0] for h in window])
    if not any(m is not None for m in match):
        return None
    t = _times(match, window, end)
    ct: list[float | None] = [None] * len(text)
    for (_u, c), x in zip(units, t):
        if ct[c] is None:
            ct[c] = x
    _fill(ct, start, end)
    out, last = [], start
    for x in ct:
        last = min(max(x, last, start), end)
        out.append(round(last, 3))
    return out


def _song_runs(proj: Project, source_id: str | None) -> list[dict]:
    runs = [r for r in proj.runs() if r["status"] == "done" and (source_id is None or r["source_id"] == source_id)]
    with_text = [r for r in runs if proj.db.execute("SELECT 1 FROM raw_segments WHERE run_id=? AND text<>'' "
                                                    "LIMIT 1", (r["id"],)).fetchone()]
    return with_text


def _reading_of(language: str) -> Reading:
    if language == "en":
        from .english_song import READING
        return READING
    return Reading(_kana, heard_sounds, align, _refine, SECONDS_PER_KANA, UNLISTED_MIN_SOUNDS, ("reazonspeech", "haas"),
                   "the lyrics have no Japanese to time")


def align_lyrics(project: Path, text: str | list[LyricLine], progress: ProgressFn | None = None, cancel=None,
                 language: str = "ja") -> AlignResult:
    from ..media.probe import probe
    reading = _reading_of(language)
    progress = progress or (lambda f, s: None)
    t0 = time.monotonic()
    parsed = text if isinstance(text, list) else parse_lyrics(text) if language == "ja" else parse_english(text)
    lines = [x.ja for x in parsed]
    if not lines:
        raise ValueError("no lyrics to time: paste the lyrics, one sung line per line")
    lyric_units: list[tuple[str, int, int]] = []  # sound, line, character in line
    for li, line in enumerate(lines):
        lyric_units += [(u, li, ch) for u, ch in reading.units(line)]
    if not lyric_units:
        raise ValueError(reading.nothing)
    with Project.open(project) as proj:
        runs = _song_runs(proj, None)
        if not runs:
            raise ProjectError("recognise the song first (Lyrics preset): its timing comes from what was heard")
        source_id = runs[-1]["source_id"]
        runs = [r for r in runs if r["source_id"] == source_id]
        try:
            duration = float(probe(proj.source(source_id)["path"]).duration or 0)
        except Exception:
            duration = 0.0
        best = None
        tried = {}
        for k, run in enumerate(runs[-4:]):
            progress(0.1 + 0.6 * k / min(3, len(runs)), "lining the lyrics up with the song")
            heard = reading.heard(proj, run["id"])
            if not heard:
                continue
            match, score = reading.align([u for u, _l, _c in lyric_units], [h[0] for h in heard])
            share = sum(m is not None for m in match) / len(match)
            tried[run["id"]] = round(share, 3)
            # ReazonSpeech and Haas time every character; Whisper's word times are coarser and glitch at segment
            # starts. Measured on a song: both matched the lyrics equally, Reazon's line starts were right.
            fine = run["engine"].startswith(reading.fine_engine)
            rank = (round(share / 0.05), fine, score)
            if best is None or rank > best[0]:
                best = (rank, run, heard, match, share)
        if best is None:
            raise ProjectError("the recognition of this song heard nothing to line the lyrics up with")
        _score, run, heard, match, share = best
        end_of_audio = duration or (heard[-1][2] + 2.0)
        starts = _times(match, heard, end_of_audio, reading.pace)
        progress(0.8, "writing the timed lyrics")
        # per line: the times of its characters, and how much of it was really heard
        per_line: list[dict] = [{"chars": {}, "n": 0, "hit": 0, "last_end": None} for _ in lines]
        for idx, (_u, li, ch) in enumerate(lyric_units):
            d = per_line[li]
            d["chars"].setdefault(ch, starts[idx])
            d["n"] += 1
            if match[idx] is not None:
                d["hit"] += 1
                d["last_end"] = heard[match[idx]][2]
            else:
                d["last_end"] = starts[idx] + reading.pace
        tb = TimeBase(run["tb_num"], run["tb_den"])
        unlisted = _unlisted(heard, match, [li for _u, li, _c in lyric_units], reading.unlisted)
        timed: list[tuple[float, float, list[float], bool]] = []
        for li, line in enumerate(lines):
            d = per_line[li]
            if not d["chars"]:
                timed.append((None, None, [], True))  # no Japanese sounds: placed between its neighbours below
                continue
            ct: list[float | None] = [d["chars"].get(c) for c in range(len(line))]
            known = [x for x in ct if x is not None]
            _fill(ct, known[0], d["last_end"])
            timed.append((known[0], max(d["last_end"], known[-1] + 0.2), ct, d["hit"] < GUESS_BELOW * d["n"]))
        li = 0
        while li < len(timed):  # lines without Japanese sounds share the gap between their neighbours
            if timed[li][0] is not None:
                li += 1
                continue
            run_end = li
            while run_end < len(timed) and timed[run_end][0] is None:
                run_end += 1
            before = timed[li - 1][1] if li > 0 else 0.0
            after = timed[run_end][0] if run_end < len(timed) else before + 2.5 * (run_end - li)
            if after - before < 0.6 * (run_end - li) and li > 0:
                # no room: the line before ran on (it took the gap); give these lines part of its time
                before = max(timed[li - 1][0] + 0.5, after - 1.2 * (run_end - li))
                p_s, _p_e, p_ct, p_g = timed[li - 1]
                timed[li - 1] = (p_s, before, [min(x, before) for x in p_ct], p_g)
            step = max(0.3, (after - before) / (run_end - li))
            for k in range(li, run_end):
                s = before + step * (k - li)
                e = s + step
                n = max(1, len(lines[k]))
                timed[k] = (s, e, [s + (e - s) * c / n for c in range(len(lines[k]))], True)
            li = run_end
        refined, fine_error, found = 0, "", None
        from . import karaoke_timing
        if karaoke_timing.enabled(language):
            try:
                refined, found, _unsure = reading.refine(proj, runs, source_id, lines, timed,
                                                         lambda f, s: progress(0.8 + 0.15 * f, s), cancel)
            except (RuntimeError, OSError, ValueError) as e:  # keep our own timing
                fine_error = str(e).splitlines()[0][:300] if str(e) else type(e).__name__
        _to_cues(parsed, timed)
        early: set[int] = set()
        if found is None:
            early = _around_unlisted(timed, unlisted)
        else:  # the aligner has kept the lines out of it already
            unlisted = found
        guessed = 0
        with proj.edit("Paste lyrics") as g:
            for old in proj.segments(source_id):
                before = old.snapshot()
                old.deleted = True
                g.update(old, before)
            for li, line in enumerate(lines):
                s, e, ct, guess = timed[li]
                nxt = timed[li + 1][0] if li + 1 < len(timed) else None
                if nxt is not None and e > nxt:
                    e = max(s + 0.3, nxt - 0.05)
                ps, pe = tb.from_seconds_round(Fraction(s).limit_denominator(100000)), \
                    tb.from_seconds_round(Fraction(e).limit_denominator(100000))
                if pe <= ps:
                    pe = ps + tb.from_seconds_round(Fraction(1, 10))
                flags = []
                if guess or li in early:
                    guessed += 1
                    flags.append({"code": "lyric_timing_guess", "heuristic": True,
                                  "detail": "it is not clear where this line is sung: it shows when its subtitle "
                                            "does" if guess and parsed[li].at else
                                            "few sounds of this line lined up with what was heard: its timing is "
                                            "estimated from the lines around it" if guess else
                                            "this line starts inside singing that is not in the pasted lyrics: it "
                                            "may start too early (add the missing lines and paste again)"})
                fmt = {"lyrics_pasted": True, "char_times": [round(x, 3) for x in ct]}
                translations = {}
                if parsed[li].sung_english:
                    fmt["lang"] = "en"
                    translations["en"] = {"text": line, "state": "kept", "stale": False, "source_text": line,
                                          "model": "sung in English", "problems": []}
                elif parsed[li].en:
                    translations["en"] = {"text": parsed[li].en, "state": "manual", "stale": False,
                                          "source_text": line, "model": "pasted with the lyrics", "problems": []}
                g.insert(Segment(id=new_id(), source_id=source_id, stream_index=run["stream_index"],
                                 start_ticks=ps, end_ticks=pe, tb_num=tb.num, tb_den=tb.den, text_ja=line,
                                 run_id=run["id"], flags=flags, review_state="flagged" if flags else "new",
                                 seq=li, formatting=fmt, translations=translations))
        missing = [{"start": round(a, 2), "end": round(b, 2), "heard": _heard_text(proj, run["id"], a, b)}
                   for a, b in unlisted]
    progress(1.0, "done")
    return AlignResult(Path(project), len(lines), round(share, 3), guessed, run["id"],
                       round(time.monotonic() - t0, 2), tried, refined, fine_error, missing)


def _to_cues(parsed: list[LyricLine], timed: list) -> None:
    """Lines whose place is a guess, or is not even near their subtitle, go where it shows, when that fits between their
    neighbours (in place). They are flagged: their syllables are spread evenly, and they may not be sung at all."""
    lost = [x.at is not None and (timed[li][3] or not x.at[0] - FAR <= timed[li][0] <= x.at[1] + FAR)
            for li, x in enumerate(parsed)]
    for li, line in enumerate(parsed):
        if not lost[li]:
            continue
        same = [k for k, x in enumerate(parsed) if x.at == line.at]  # lines of one cue share its time by their length
        size, (a, b) = sum(len(parsed[k].ja) for k in same) or 1, line.at
        s = a + (b - a) * sum(len(parsed[k].ja) for k in same if k < li) / size
        e = s + (b - a) * len(line.ja) / size
        before = timed[li - 1][0] if li else 0.0
        after = next((timed[k][0] for k in range(li + 1, len(timed)) if not lost[k]), float("inf"))
        if before <= s < after:
            timed[li] = (s, e, [s + (e - s) * c / max(1, len(line.ja)) for c in range(len(line.ja))], True)


def _around_unlisted(timed: list, unlisted: list[tuple[float, float]]) -> set[int]:
    """Keep lines out of singing the sheet does not have (in place): a line stops being shown where such
    singing starts, and a line that starts inside it (its first sounds pulled in) starts where it ends.
    Returns the lines that started inside (flagged)."""
    early: set[int] = set()
    for li, (s, e, ct, g) in enumerate(timed):
        for a, b in unlisted:
            if s < a < e:
                e = max(a, ct[-1] + 0.5)
                ct = [min(x, e) for x in ct]
            if a <= s < b - 1.0 and e > b:
                kept = [x if x >= b else None for x in ct]
                if kept[0] is None:
                    kept[0] = b
                _fill(kept, b, e)
                s, ct = b, kept
                early.add(li)
        timed[li] = (s, e, ct, g)
    return early


def _unlisted(heard: list[tuple[str, float, float]], match: list[int | None],
              unit_line: list[int], least: int = UNLISTED_MIN_SOUNDS) -> list[tuple[float, float]]:
    """Stretches of heard singing that no lyric lines up with (seconds). A stretch may contain the sounds of
    one lyric line (pulled into it because nothing else fit); a second line's sounds end it."""
    line_of = {m: unit_line[k] for k, m in enumerate(match) if m is not None}
    spans: list[tuple[float, float]] = []
    cur: list | None = None  # [start, end, sounds, lines]
    for i, (_u, s, e) in enumerate(heard + [("", float("inf"), float("inf"))]):
        if i < len(heard) and i not in line_of:
            cur = [s, e, 1, set()] if cur is None else [cur[0], e, cur[2] + 1, cur[3]]
            continue
        if cur is not None and i < len(heard) and len(cur[3] | {line_of[i]}) < 2:
            cur[3].add(line_of[i])
            continue
        if cur is not None and cur[2] >= least and cur[1] - cur[0] >= UNLISTED_MIN_SECONDS:
            if spans and cur[0] - spans[-1][1] < 2.0:  # one stretch, split where a stray lyric sound matched
                spans[-1] = (spans[-1][0], cur[1])
            else:
                spans.append((cur[0], cur[1]))
        cur = None
    return spans


def _heard_text(proj: Project, run_id: str, a: float, b: float) -> str:
    """What the recogniser wrote for the segments overlapping a..b seconds (for the user to recognise)."""
    run = next(r for r in proj.runs() if r["id"] == run_id)
    origin = float(Fraction(json.loads(run["audio_json"] or "{}").get("origin", "0")))
    rows = proj.db.execute("SELECT text, start_ticks, end_ticks, tb_num, tb_den FROM raw_segments WHERE run_id=? "
                           "ORDER BY seq", (run_id,)).fetchall()
    parts = [(t or "").strip() for t, s, e, num, den in rows
             if origin + float(s * Fraction(num, den)) < b and origin + float(e * Fraction(num, den)) > a]
    text = " ".join(x for x in parts if x)
    return text if len(text) <= 80 else text[:79] + "…"


def _vocals(proj: Project, runs: list, source_id: str) -> tuple[Path, float]:
    """The separated vocals the song was recognised from (cached), and the time of their first sample. The longest
    of them: "Try harder" on a line leaves runs of a few seconds."""
    for r in sorted(reversed(runs), key=lambda r: -int(json.loads(r["audio_json"] or "{}").get("num_samples") or 0)):
        a = json.loads(r["audio_json"] or "{}")
        p = Path(a.get("path") or "")
        if ".vocals." in p.name and p.is_file():
            return p, float(Fraction(a.get("origin") or "0"))
    from ..media.probe import probe
    from .variants import extract_variant, separator
    r = runs[-1]
    a = json.loads(r["audio_json"] or "{}")
    info = probe(Path(proj.source(source_id)["path"]))
    ex = extract_variant(info, info.stream(r["stream_index"]), Fraction(a.get("origin") or "0"), None, "vocals",
                         channel_mode=a.get("channel_mode") or "mix",
                         separator_kind=separator(json.loads(r["settings_json"] or "{}").get("separator")))
    return ex.path, float(ex.origin)


def _refine(proj: Project, runs: list, source_id: str, lines: list[str], timed: list, progress: ProgressFn,
            cancel=None) -> tuple[int, list[tuple[float, float]], set[int]]:
    """Time every syllable of the lines with the karaoke aligner, in place; returns the number of lines timed, the
    singing that is in none of them, and the lines it was not sure of. It also finds lines the recogniser never heard, and lines our own alignment put in
    the wrong place. A line it is not sure of keeps our timing, unless both agree about where the line is."""
    from . import karaoke_timing
    audio, origin = _vocals(proj, runs, source_id)
    units = {li: _kana(line) for li, line in enumerate(lines)}
    todo = [li for li in units if units[li]]
    if not todo:
        return 0, [], set()
    got, others = karaoke_timing.listen(
        audio, [karaoke_timing.unit_romaji([u for u, _c in units[li]]) for li in todo], "ja", progress, cancel)
    done: set[int] = set()
    unsure = {li for li, r in zip(todo, got) if not r or r["score"] < karaoke_timing.SURE["ja"]}
    for li, r in zip(todo, got):
        if not r:
            continue
        s, _e, _ct, guess = timed[li]
        ct: list[float | None] = [None] * len(lines[li])
        for (_u, c), t in zip(units[li], r["times"]):
            if t is not None and ct[c] is None:
                ct[c] = t + origin
        known = [x for x in ct if x is not None]
        if not known or (li in unsure and (guess or s is None or abs(known[0] - s) > FAR)):
            continue
        end = max(r["end"] + origin, known[-1] + 0.2)
        _fill(ct, known[0], end)
        timed[li] = (known[0], end, ct, False)
        done.add(li)
    _between(lines, timed, done)
    return len(done), [(a + origin, b + origin) for a, b in others if b - a >= UNLISTED_MIN_SECONDS], unsure


def _between(lines: list[str], timed: list, done: set[int]) -> None:
    """Lines the aligner did not place (not in ``done``) and whose neighbours it moved past them: spread over the gap
    they belong in, as guesses (in place)."""
    i = 0
    while i < len(timed):
        j = i
        while j < len(timed) and j not in done:
            j += 1
        if j > i:
            before = timed[i - 1] if i else (-1.0, 0.0)
            after = timed[j][0] if j < len(timed) else float("inf")
            if timed[i][0] <= before[0] or timed[j - 1][0] >= after:
                each = [0.3 + SECONDS_PER_KANA * len(x) for x in lines[i:j]]
                share = max(0.05 * (j - i), min(sum(each), after - before[1])) / sum(each)
                s = min(before[1], after - share * sum(each))
                for k, d in zip(range(i, j), each):
                    d *= share
                    timed[k] = (s, s + d, [s + d * c / max(1, len(lines[k])) for c in range(len(lines[k]))], True)
                    s += d
        i = j + 1
