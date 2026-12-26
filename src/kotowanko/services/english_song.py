"""English songs: the lyrics timed to the singing, syllable by syllable, for karaoke.

The Japanese path compares lyrics and hearing by their kana; here they are compared word by word. Whisper hears
the song (preset ``lyrics-en``), and then:

- **Pasted lyrics** (``lyric_align.align_lyrics(..., language="en")``): the words are lined up with the heard ones
  to find where each line is sung, and the karaoke aligner (``karaoke_timing``, its English pack) times each
  syllable.
- **Recognised lyrics** (``analyze``): the same aligner times the lines as heard, says which ones do not fit the
  singing (likely misheard), and repeated passages are linked.
- **Lyrics corrected in the editor** (``retime``): lines whose text no longer matches their timing are timed again.

Per-character times (``formatting["char_times"]``) carry the result, as for Japanese: the characters of a syllable
share its time evenly, and the space after a word starts when the word ends.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable

from ..english import song_text as T
from ..project.store import Project, ProjectError
from . import karaoke_timing
from .lyric_align import FIRST_WORD_GAP, MAX_SECONDS_PER_CHAR, UNLISTED_MIN_SECONDS, Reading, _song_runs, _vocals

ProgressFn = Callable[[float, str], None]
PACE = 0.35  # seconds a sung word takes, for words before the first or after the last one heard
ALIKE = 0.6  # words at least this alike are the same word heard differently
# mean log-probability of a line's letters. Measured on 20 songs with hand-timed words (BENCHMARKS.md): above this,
# 96% of the words were within 0.3 s; below, 73%, and one line in six was seconds off
SURE = -2.5
WHOLE_SONG = 1e5  # seconds around the lines to listen to: all there is
# singing that is in none of the lines passes between them. On the same songs this cost nothing with complete lyrics
# (and claimed no missing part), and with a verse left out it kept 93% of the words in place instead of 88%
WILDCARD = 0.5
FAR = 1.5  # an unsure line this many seconds from where it was heard is a guess
BREATH = 0.15  # shorter gaps between words are sung through: the word lasts until the next one


# --- lining pasted words up with heard ones ------------------------------------------------------------------

def heard_words(proj: Project, run_id: str) -> list[tuple[str, float, float]]:
    """(word, start s, end s) for everything a run heard, in order."""
    run = next(r for r in proj.runs() if r["id"] == run_id)
    origin = float(Fraction(json.loads(run["audio_json"] or "{}").get("origin", "0")))
    rows = proj.db.execute("SELECT words_json, start_ticks, tb_num, tb_den FROM raw_segments WHERE run_id=? ORDER BY "
                           "seq", (run_id,)).fetchall()
    out: list[tuple[str, float, float]] = []
    for words_json, *_ in rows:
        timed = [(w["text"], origin + float(w["start"]), origin + float(w["end"] or w["start"]))
                 for w in json.loads(words_json or "[]") if (w.get("text") or "").strip() and w.get("start") is not None]
        if len(timed) >= 2 and timed[1][1] - timed[0][2] > FIRST_WORD_GAP:
            # Whisper stamps a segment's first word at the segment's start, sometimes seconds before it is sung
            timed[0] = (timed[0][0], timed[1][1] - PACE, timed[1][1])
        for text, s, e in timed:
            s = max(s, e - MAX_SECONDS_PER_CHAR * len(text.strip()) - 0.3)
            said = T.words(text)
            for k, (w, _at) in enumerate(said):
                out.append((w, s + (e - s) * k / len(said), s + (e - s) * (k + 1) / len(said)))
    return out


def align_words(lyric: list[str], heard: list[str]) -> tuple[list[int | None], float]:
    """For each lyric word the index of the heard word it lines up with (or None), and the score: global on the
    lyrics, free at both ends of what was heard."""
    known: dict[tuple[str, str], float] = {}

    def score(a: str, b: str) -> float:
        if (a, b) not in known:
            like = T.alike(a, b)
            # "the" or "and" turns up everywhere: a short word says less about the place than a long one
            known[a, b] = like * (2.0 if len(a) > 3 else 1.3) if like >= ALIKE else -1.0
        return known[a, b]

    R = len(heard)
    prev, back = [0.0] * (R + 1), []
    for a in lyric:
        cur, row = [prev[0] - 1.0], bytearray(R + 1)
        row[0] = 1
        for j, b in enumerate(heard, 1):
            diagonal, skipped, extra = prev[j - 1] + score(a, b), prev[j] - 1.0, cur[j - 1] - 0.4
            best = max(diagonal, skipped, extra)
            cur.append(best)
            row[j] = 0 if best == diagonal else 1 if best == skipped else 2
        back.append(row)
        prev = cur
    j = max(range(R + 1), key=lambda k: prev[k])
    total, i = prev[j], len(lyric)
    out: list[int | None] = [None] * i
    while i:
        step = back[i - 1][j]
        if step == 0:
            if score(lyric[i - 1], heard[j - 1]) > 0:
                out[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    return out, total


# --- syllables -----------------------------------------------------------------------------------------------

def char_times(line: str, sounds: list[T.Syllable], times: list[float | None],
               ends: list[float | None]) -> tuple[list[float], float] | None:
    """When each character lights up, and when the line ends, from the start and end of every syllable."""
    known = [(s, t, e) for s, t, e in zip(sounds, times, ends) if t is not None]
    if not known:
        return None
    marks: dict[int, float] = {}  # offset → time
    last = 0.0
    for k, (s, t, e) in enumerate(known):
        last = max(t, last)
        marks.setdefault(s.at, last)
        after = known[k + 1] if k + 1 < len(known) else None
        if after is not None and after[0].word == s.word:
            continue
        stop = max(e if e is not None else last, last + 0.05)
        if after is not None and after[1] - stop < BREATH:
            stop = max(after[1], last + 0.05)
        gap = next((i for i in range(s.at, len(line)) if line[i].isspace()), len(line))
        marks.setdefault(gap, stop)
        last = marks[gap]
        if after is not None:  # quotes and brackets before a word light up with it
            lead = gap
            while lead < len(line) and line[lead].isspace():
                lead += 1
            if gap < lead < after[0].at:
                marks.setdefault(lead, max(last, after[1]))
    marks.setdefault(0, marks[min(marks)])
    stop = marks.setdefault(len(line), last)
    points = sorted(marks.items())
    out: list[float] = []
    for (a, ta), (b, tb) in zip(points, points[1:]):
        out += [ta + max(0.0, tb - ta) * (i - a) / (b - a) for i in range(a, b)]
    for i in range(1, len(out)):
        out[i] = max(out[i], out[i - 1])
    return [round(t, 3) for t in out], round(max(stop, out[-1] + 0.05), 3)


def _place(lines: list[str], path: Path, origin: float, progress: ProgressFn,
           cancel=None) -> tuple[list[tuple[list[float], float, bool] | None], list[tuple[float, float]]]:
    """Listen for every line's syllables in one pass over the whole song. Per line (character times, end, sure), or
    None when it has nothing to sing; and (start, end) of singing that is in none of the lines."""
    sounds = [T.sung(line) for line in lines]
    todo = [i for i, s in enumerate(sounds) if s]
    out: list[tuple[list[float], float, bool] | None] = [None] * len(lines)
    if not todo:
        return out, []
    # the recogniser may have missed the first or last verse, so where it heard the lines is not passed on
    got, others = karaoke_timing.listen(
        path, [{"start": 0.0, "end": 0.0, "units": [s.letters for s in sounds[i]]} for i in todo], "en", progress,
        cancel, pad=WHOLE_SONG, wildcard=WILDCARD)
    for i, r in zip(todo, got):
        done = char_times(lines[i], sounds[i], *([None if t is None else t + origin for t in r[k]]
                                                 for k in ("times", "ends"))) if r else None
        out[i] = (*done, r["score"] >= SURE) if done else None
    return out, [(a + origin, b + origin) for a, b in others if b - a >= UNLISTED_MIN_SECONDS]


def _refine(proj: Project, runs: list, source_id: str, lines: list[str], timed: list, progress: ProgressFn,
            cancel=None) -> tuple[int, list]:
    """Time every syllable of pasted lyrics, in place (``lyric_align`` calls it); returns the number of lines timed
    for sure and the singing that is in none of them. The aligner also finds lines the recogniser never heard: a line
    is a guess only when it is unsure too, or unsure and far from where the line was heard."""
    path, origin = _vocals(proj, runs, source_id)
    placed, others = _place(lines, path, origin, progress, cancel)
    n = 0
    for i, r in enumerate(placed):
        if r:
            times, end, sure = r
            start, _e, _ct, guess = timed[i]
            timed[i] = (times[0], end, times, not sure and (guess or abs(times[0] - start) > FAR))
            n += sure
    return n, others


READING = Reading(T.words, heard_words, align_words, _refine, PACE, 5, "faster-whisper",
                  "the lyrics have no words to time")


# --- recognised and corrected lyrics -------------------------------------------------------------------------

@dataclass
class SongResult:
    project: Path
    lines: int
    timed: int  # lines timed syllable by syllable
    uncertain: int
    repeats: int
    elapsed_s: float
    fine_timing_error: str = ""
    rewritten: int = 0
    dropped: int = 0

    def to_json(self) -> dict:
        d = dict(self.__dict__)
        d["project"] = str(self.project)
        return d


def analyze(project: Path, progress: ProgressFn | None = None, cancel=None) -> SongResult:
    """After recognition: time every line syllable by syllable, mark the lines whose words do not fit what is sung,
    and link repeated passages. The words are left as heard."""
    progress = progress or (lambda f, s: None)
    t0 = time.monotonic()
    return _time_lines(Path(project), None, progress, cancel, t0, check=True)


def retime(project: Path, progress: ProgressFn | None = None, cancel=None) -> SongResult | None:
    """Time the lines whose text no longer matches their times (corrected in the editor). None when all match, or
    when the song was never listened to (imported lyrics keep their own times)."""
    progress = progress or (lambda f, s: None)
    t0 = time.monotonic()
    with Project.open(project) as proj:
        stale = {s.id for s in proj.segments() if s.text_ja.strip() and not _timed(s)} if _song_runs(proj, None) else ()
    return _time_lines(Path(project), stale, progress, cancel, t0, check=False) if stale else None


def _timed(seg) -> bool:
    return len(seg.formatting.get("char_times") or []) == len(seg.text_ja.strip())


def _time_lines(project: Path, only: set[str] | None, progress: ProgressFn, cancel, t0: float,
                check: bool) -> SongResult:
    with Project.open(project) as proj:
        runs = _song_runs(proj, None)
        if not runs:
            raise ProjectError("recognise the song first (Lyrics (English) preset)")
        source_id = runs[-1]["source_id"]
        runs = [r for r in runs if r["source_id"] == source_id]
        segs = [s for s in proj.segments(source_id) if s.text_ja.strip()]
        texts = [s.text_ja.strip() for s in segs]
        sounds = [T.sung(t) for t in texts]
        whole = [r for r in runs if not json.loads(r["settings_json"]).get("candidate_only")] or runs
        words = heard_words(proj, whole[-1]["id"])
        path, origin = _vocals(proj, runs, source_id)
    # every line goes to the aligner, even when only some need it: a line's sounds must not be looked for in its
    # neighbours' singing
    placed: list = [None] * len(segs)
    error = ""
    fine = karaoke_timing.enabled("en")
    if fine:
        try:
            placed, _others = _place(texts, path, origin, progress, cancel)
        except (RuntimeError, OSError, ValueError) as e:  # the recogniser's own word times are used
            fine, error = False, str(e).splitlines()[0][:300] if str(e) else type(e).__name__
    groups = _repeats(texts) if check else {}
    timed = uncertain = 0
    with Project.open(project) as proj, proj.edit("Time the lyrics") as g:
        for i, (old, r) in enumerate(zip(segs, placed)):
            if only is not None and old.id not in only:
                continue
            seg = proj.get_segment(old.id)
            before = seg.snapshot()
            if r:
                timed += 1
            else:
                r = char_times(texts[i], sounds[i], *_from_words(sounds[i], words, float(seg.start), float(seg.end)))
            if r:
                fmt = {k: v for k, v in seg.formatting.items() if k != "char_times"}
                seg.formatting = {**fmt, "lang": "en", "char_times": r[0]}
                if "timing" not in seg.locks:
                    a, b = (seg.tb.from_seconds_round(Fraction(t).limit_denominator(100000)) for t in (r[0][0], r[1]))
                    seg.start_ticks, seg.end_ticks = a, max(b, a + 1)
            if check:
                flags = [f for f in seg.flags if f.get("code") not in ("uncertain_lyric", "repeat")]
                if fine and not (placed[i] and placed[i][2]):
                    uncertain += 1
                    flags.append({"code": "uncertain_lyric", "heuristic": True,
                                  "detail": "these words fit the singing poorly: likely misheard (listen, or paste "
                                            "the real lyrics)"})
                if (k := groups.get(i)) is not None:
                    seg.formatting = dict(seg.formatting, repeat_group=k)
                    others = [j for j, n in groups.items() if n == k and j != i]
                    when = ", ".join(_clock(float(segs[j].start)) for j in others[:4])
                    flags.append({"code": "repeat", "heuristic": True, "detail": f"repeated passage {k}: also at {when}"})
                    cands = list(seg.formatting.get("candidates", []))
                    for j in others:
                        if texts[j].lower() != texts[i].lower() and all(c["text"] != texts[j] for c in cands):
                            cands.append({"text": texts[j], "engine": f"same passage at {_clock(float(segs[j].start))}",
                                          "lyrics": True})
                    if cands:
                        seg.formatting = dict(seg.formatting, candidates=cands)
                seg.flags = flags
                if any(f["code"] == "uncertain_lyric" for f in flags) and seg.review_state == "new":
                    seg.review_state = "flagged"
            g.update(seg, before)
    progress(1.0, "done")
    return SongResult(project, len(segs), timed, uncertain, len(set(groups.values())),
                      round(time.monotonic() - t0, 1), error)


def _from_words(sounds: list[T.Syllable], heard: list[tuple[str, float, float]], start: float,
                end: float) -> tuple[list[float | None], list[float | None]]:
    """Syllable starts and ends from the recogniser's word times, where there is no karaoke aligner."""
    window = [w for w in heard if start - 0.3 <= w[1] <= end + 0.3]
    order = sorted({s.word for s in sounds})
    match, _score = align_words(["".join(s.letters for s in sounds if s.word == w) for w in order],
                                [w[0] for w in window])
    where = {w: window[m][1:] for w, m in zip(order, match) if m is not None}
    if not where:  # nothing lines up: spread over the line
        step = (end - start) / max(1, len(sounds))
        return [start + step * i for i in range(len(sounds))], [start + step * (i + 1) for i in range(len(sounds))]
    starts: list[float | None] = []
    ends: list[float | None] = []
    for s in sounds:
        same = [x for x in sounds if x.word == s.word]
        a, b = where.get(s.word, (None, None))
        k = same.index(s)
        starts.append(None if a is None else a + (b - a) * k / len(same))
        ends.append(None if a is None else a + (b - a) * (k + 1) / len(same))
    return starts, ends


def _repeats(texts: list[str]) -> dict[int, int]:
    """Line → number of the repeated passage it belongs to (lines whose words are nearly the same)."""
    import difflib
    said = [[w for w, _at in T.words(t)] for t in texts]
    groups: dict[int, int] = {}
    n = 0
    for i, a in enumerate(said):
        if i in groups or len(a) < 3:
            continue
        same = [j for j in range(i + 1, len(said)) if j not in groups and len(said[j]) >= 3
                and difflib.SequenceMatcher(None, a, said[j], autojunk=False).ratio() >= 0.75]
        if same:
            n += 1
            groups.update({j: n for j in [i, *same]})
    return groups


def _clock(t: float) -> str:
    return f"{int(t) // 60}:{int(t) % 60:02d}"
