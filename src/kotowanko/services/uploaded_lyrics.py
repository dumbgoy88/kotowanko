"""Lyrics from the subtitles that a video's uploader wrote (``youtube`` fetches them with the video).

They are often the real lyrics, but not always: some are a translation of a song in another language, some hold only what
is said before and after the song, and many begin with the credits. So every cue is compared with what was heard while it
shows, and the subtitles are used only when they are what is sung, and all of it. What the cues say about time is a second
opinion: the aligner places the lines, and a line it cannot place, or puts far from its cue, goes where the cue is.

Some are animated, like a karaoke video: a cue for every syllable, and the lyrics, their kana and a translation in
different places on the screen.
"""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path

from ..english.song_text import language_of
from ..formats.vtt import parse_vtt
from ..project.store import Project
from .lyric_align import LyricLine, _reading_of, _song_runs, parse_english, parse_lyrics

SUNG = 0.5  # share of the lines' sounds heard while they show. Real lyrics: 0.66 to 0.99; any other text: below 0.3
ALL_OF_IT = 0.6  # share of what was heard that falls into the lines: below this, a part of the song is missing
EARLY_LATE = 1.0  # seconds a cue may be off
NOT_SUNG = 0.34  # a line of which less than this was heard, while nothing else was, or that reads like a credit
_CREDIT = re.compile(
    r"(?:(?:lyrics?|words?|music|composed|composer|compose|arranged|arrangement|arranger|arrange|vocals?|guitars?|[ae]\. ?guitar|"
    r"bass|drums?|piano|keyboards?|strings|chorus|mix(?:ed|ing)?|master(?:ed|ing)?|movie|video|illust(?:ration|rator)?|"
    r"animation|director|directed|produced|producer|artwork|design|original|singer|song|title)\b|"
    r"作詞|作曲|編曲|作編曲|詞|曲|歌|唄|うた|絵|映像|動画|イラスト|アニメーション|調声|調教|ミックス|マスタリング|演奏|監督|制作|企画|原作|"
    r"ギター|ベース|ドラム|ピアノ|ボーカル|コーラス)"
    r"(?:\s*+(?:[,、&＆・/／+]|and|と)\s*+\w++)*+\s*(?:$|[:：/／\-]|by\b)", re.IGNORECASE)


@dataclass
class Found:
    lines: list[LyricLine] | None  # the lyrics, or None when the subtitles are not
    note: str  # what to tell the user


@dataclass
class _Cue:
    start: float
    end: float
    lines: list[str]  # as shown
    new: list[str]  # without the ones the cue before shows already
    raw: str


def read(vtt: str, language: str) -> list[list[LyricLine]]:
    """The lines of subtitles in the order they are sung, each with the time its cue shows (``at``).

    One list for every place on the screen: animated subtitles show the lyrics, their kana and a translation at the same
    time, each in its own place."""
    places: dict[str, list[_Cue]] = {}
    for c in sorted(parse_vtt(vtt), key=lambda c: c.start_ms):  # some files run backwards
        text = html.unescape(re.sub(r"<[^>]*>|\{\\[^}]*\}", "", c.text))
        text = "".join(unicodedata.normalize("NFKC", x) if "\u2e80" <= x <= "\u2fdf" else "" if x in "\u200b\ufeff" else x
                       for x in text)  # ⽇ → 日
        said = [x for x in (re.sub(r"^[♪♫♬〜～\s]*[♪♫♬][\s]*|\s*[♪♫♬][♪♫♬〜～\s]*$", "", " ".join(x.split()))
                            for x in text.split("\n")) if any(map(str.isalnum, x))]
        if said:
            _add(places.setdefault(c.settings, []), _Cue(c.start_ms / 1000, c.end_ms / 1000, said, said, c.text))
    parse = parse_english if language == "en" else parse_lyrics
    out = []
    for cues in places.values():
        rows = [x for c in cues for x in (*c.new, "")]  # a cue is a group of lines
        at = [(c.start, c.end) for c in cues for _x in (*c.new, "")]
        out.append([replace(x, at=at[x.row]) for x in parse("\n".join(rows))])
    return [x for x in out if x]


def _add(cues: list[_Cue], c: _Cue) -> None:
    """The next cue of a place. Animated ones come once per syllable, in new colours: they are one."""
    def plain(x: _Cue) -> str:
        return "".join("".join(x.lines).split())
    for old in reversed(cues[-4:]):
        if c.start > old.end + 0.05:
            continue
        again = plain(old) == plain(c) and (c.raw != old.raw or c.start < old.end - 0.05)  # else it is sung twice
        brief = min(old.end - old.start, c.end - c.start) < 0.7
        if again or (brief and plain(c).startswith(plain(old))):  # written out letter by letter
            if plain(c) != plain(old):
                old.lines, old.new = c.lines, c.new
            old.end, old.raw = max(old.end, c.end), c.raw
            return
    if cues and c.start <= cues[-1].end + 0.05:  # it shows the last line of the cue before once more
        before = cues[-1].lines
        k = next((k for k in range(min(len(before), len(c.lines) - 1), 0, -1) if before[-k:] == c.lines[:k]), 0)
        c.new = c.lines[k:]
    cues.append(c)


@dataclass
class Fit:
    lines: list[LyricLine]  # without the ones that are not sung
    sung: float  # share of their sounds that were heard while they show
    whole: float  # share of what was heard that falls into them


def compare(lines: list[LyricLine], heard: list[tuple[str, float, float]], loud: list[tuple[float, float]],
            language: str) -> Fit:
    """How well subtitles fit what was ``heard``; ``loud``: where the separated voice is."""
    reading = _reading_of(language)
    found = []  # per line: its sounds, and how many of them were heard
    for x in lines:
        said = [u for u, _at in reading.units(x.ja)]
        s, e = x.at[0] - EARLY_LATE, x.at[1] + EARLY_LATE
        near = [u for u, t, _e in heard if s <= t <= e]
        match = reading.align(said, near)[0] if said and near else []
        # a kana of the same vowel is no evidence here; a word heard a little differently is
        found.append((len(said), sum(m is not None and (language == "en" or near[m] == u) for u, m in zip(said, match))))
    low = [hit < NOT_SUNG * n or not n for n, hit in found]
    credit = [weak and bool(_CREDIT.match(x.ja)) for weak, x in zip(low, lines)]
    sung = [k for k, weak in enumerate(low) if not weak] or [0]
    fits = sum(hit for _n, hit in found) >= SUNG * sum(n for n, _hit in found)
    for part in (range(sung[0]), range(sung[-1] + 1, len(lines))):  # names and titles around the credits
        if fits and any(credit[k] for k in part):
            for k in part:
                credit[k] = True
    japanese = {x.row for x in lines if not x.sung_english}
    meant: dict[int, str] = {}  # row of a Japanese line → its translation in the same cue
    kept, hits, sounds = [], 0, 0
    for x, weak, is_credit, (n, hit) in zip(lines, low, credit, found):
        silent = sum(max(0.0, min(b, x.at[1]) - max(a, x.at[0])) for a, b in loud) < 0.3 * (x.at[1] - x.at[0])
        if weak and (silent or is_credit):
            continue
        if weak and x.sung_english and language == "ja" and (
                own := next((r for r in (x.row - 1, x.row + 1) if r in japanese and r not in meant), None)) is not None:
            meant[own] = x.ja
            continue
        kept.append(x)
        hits += hit
        sounds += n
    inside = sum(any(x.at[0] - EARLY_LATE <= t <= x.at[1] + EARLY_LATE for x in kept) for _u, t, _e in heard)
    kept = [replace(x, en=x.en or meant.get(x.row)) for x in kept]
    return Fit(kept, hits / sounds if sounds else 0.0, inside / len(heard) if heard else 0.0)


def pick(project: Path, files: list[Path], language: str) -> Found | None:
    """The lyrics in a song's subtitles, compared with what has just been heard. None: there are no subtitles."""
    name = {"ja": "Japanese", "en": "English"}[language]
    fits: list[Fit] = []
    with Project.open(project) as proj:
        runs = _song_runs(proj, None)
        heard = _reading_of(language).heard(proj, runs[-1]["id"]) if runs else []
        loud = _loud(proj, runs) if heard and files else []
        for f in files:
            sheets = read(f.read_text(encoding="utf-8", errors="replace"), language)
            if heard and (fit := judge(sheets, heard, loud, language)):
                fits.append(fit)
    if not files:
        return None
    best = max(fits, key=lambda f: f.sung * f.whole, default=None)
    if best is None:
        return Found(None, f"The video's {name} subtitles hold no lyrics, so they were not used.")
    if best.sung < SUNG:
        return Found(None, f"The video has {name} subtitles, but they are not what is sung, so they were not used.")
    if best.whole < ALL_OF_IT:
        return Found(None, f"The video has {name} subtitles, but they leave out much of the song, so they were not used.")
    return Found(best.lines, f"The lyrics are from the subtitles its uploader wrote ({len(best.lines)} lines, checked "
                             "against the singing).")


def judge(sheets: list[list[LyricLine]], heard: list[tuple[str, float, float]], loud: list[tuple[float, float]],
          language: str) -> Fit | None:
    """The lyrics out of all the places on the screen: the best one, and what others add while it shows nothing (a second
    singer's lines). One that repeats it in kana or translates it adds nothing. None: no place has any in the language."""
    def worth(f: Fit) -> float:
        kanji = any("\u4e00" <= c <= "\u9fff" for x in f.lines for c in x.ja)
        return f.sung * f.whole + (0.15 if kanji else 0.0)  # the lyrics as written, rather than their kana
    spoken = [language_of("\n".join(x.ja for x in lines)) for lines in sheets]  # None: too little to tell, or romaji
    fits = [compare(lines, heard, loud, language) for lines in sheets]
    best = max((f for f, lang in zip(fits, spoken) if lang == language), key=worth, default=None)
    if best is None or best.sung < SUNG:
        return best
    others = [f for f, lang in zip(fits, spoken) if f is not best and (language == "ja" or lang != "ja")]
    lines = best.lines
    for f in sorted(others, key=worth, reverse=True):
        if f.sung >= SUNG:
            lines = lines + [x for x in f.lines if not any(min(x.at[1], y.at[1]) - max(x.at[0], y.at[0]) >
                                                           0.3 * (x.at[1] - x.at[0]) for y in lines)]
    if len(lines) == len(best.lines):
        return best
    return compare(sorted(lines, key=lambda x: x.at[0]), heard, loud, language)


def _loud(proj: Project, runs: list) -> list[tuple[float, float]]:
    from .lyric_align import _vocals
    from .transcribe import loud_regions
    try:
        audio, origin = _vocals(proj, runs, runs[-1]["source_id"])
    except (RuntimeError, OSError):  # no separated voice: nothing is known to be silent
        return [(0.0, float("inf"))]
    return [(a + origin, b + origin) for a, b in loud_regions(audio, gap=0.3, pad=0.0)]
