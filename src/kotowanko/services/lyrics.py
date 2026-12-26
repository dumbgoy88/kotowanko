"""Lyrics mode follow-up: a second hearing of the separated vocals, uncertainty marks, phonetic
guesses, repeated passages, and karaoke timing.

Nothing is decided for you. A line the two recognisers heard differently is flagged
``uncertain_lyric`` (heuristic) and keeps its text; the other hearing and a kana-only phonetic guess
become alternatives (keys 1–9). Repeated passages (choruses) are linked so you can make them
consistent; agreement between recognisers is shown, never taken as proof.
"""

from __future__ import annotations

import difflib
import json
import re
import threading
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable

from ..project.store import Project, ProjectError, Segment, new_id
from ..timebase import TimeBase
from . import transcribe as tsvc
from .escalate import _map_span, _run_text

ProgressFn = Callable[[float, str], None]
SWAP_FROM = 0.3  # hearings this alike are the same line heard twice: take the second hearing's words
UNSURE_BELOW = 0.6  # reading similarity under which two hearings count as different words
GAP_SOUNDS = 5  # this many sounds only the second hearing has are a line the first one missed
REPEAT_AT = 0.8  # reading similarity at which two lines count as the same passage
_FILLERS = {"はい", "うん", "あ", "ああ", "え", "えー", "おー", "おお", "ん", "ふう", "ねえ", "よ", "ほら"}


@dataclass
class LyricsResult:
    project: Path
    lines: int
    uncertain: int
    repeats: int
    second_run: str | None
    elapsed_s: float
    rewritten: int = 0  # lines whose words come from the second hearing (Whisper), timing from the first
    dropped: int = 0  # filler-only lines (はい, うん…) the second hearing didn't hear: removed, Ctrl+Z restores
    added: int = 0  # lines only the second hearing has (marked uncertain)
    timed: int = 0  # lines timed syllable by syllable (``retime``)
    fine_timing_error: str = ""

    def to_json(self) -> dict:
        d = dict(self.__dict__)
        d["project"] = str(self.project)
        return d


def _reading(text: str) -> str:
    from ..japanese import morph
    from ..japanese.romaji import to_katakana
    try:
        return "".join(to_katakana(t.reading or t.surface) for t in morph.tokenize(text) if t.pos1 not in ("補助記号",))
    except Exception:
        return to_katakana(text)


def _similar(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def _phonetic(text: str) -> str:
    """Kana-only rendering: what was heard, without committing to kanji (a guess, said as one)."""
    from ..japanese.romaji import to_hiragana
    return to_hiragana(_reading(text))


def _other_hearing(run) -> tuple[str, dict] | None:
    """The preset, and settings over it, for hearing a song a second time: another recogniser, on the same vocals. None
    when there is no other."""
    from ..asr import engines, presets
    from . import speech_models
    if run["engine"] != "faster-whisper":
        return "accurate", {}
    same = {"separator": json.loads(run["settings_json"]).get("separator")}
    if speech_models.installed("haas-ja"):
        return "haas", same
    reazon = presets.PRESETS["lyrics"]
    if any(m.id == reazon.model for m in engines.discover_models()):
        return "reazon", {**same, "vad_parameters": reazon.settings["vad_parameters"]}
    return None


# what Whisper writes over music when nobody sings, and no song says
_INVENTED = re.compile(r"(?:最後まで)?ご(?:視聴|清聴|覧)(?:いただき|頂き)?(?:、)?(?:誠に)?ありがとうござい(?:ました|ます)|チャンネル登録.*")


def _is_invented(text: str) -> bool:
    return bool(_INVENTED.fullmatch(text.strip("、。！？!?ー〜…・♪ ")))


def _is_thanks(text: str) -> bool:
    return text.strip("、。！？!? ") == "ありがとうございました"


_AGAIN = re.compile(r"(.{1,12}?)\1{7,}")


def _is_stuck(text: str) -> bool:
    """One sound over and over for 40 characters and more: Whisper lost the thread. (Sung ones were 24 at most.)"""
    text = re.sub(r"\s", "", text)
    longest = max((len(m[0]) for m in _AGAIN.finditer(text)), default=0)
    return longest >= 40 and longest >= 0.7 * len(text)


@dataclass
class _Missed:
    """Singing only the second hearing has: a line to add."""
    after: int  # the first hearing's line it comes after (-1: before all)
    text: str
    times: list[float]  # when each character starts
    end: float
    raw: str  # the raw segment, and which of its characters
    span: tuple[int, int]


def _missed(lines: list[str], raws: list, origin: float) -> list[_Missed]:
    """Stretches of ``GAP_SOUNDS`` or more that the second hearing has where the first has nothing, as lines. (Words the
    two heard differently are no gap.) On 13 songs with hand-made lyrics the sounds left out fell from 3.5 to 2.0%
    and the added ones stayed the same."""
    from .. import segmentation
    from .lyric_align import _kana
    first, line_of = [], []
    for i, text in enumerate(lines):
        for u, _c in _kana(text):
            first.append(u)
            line_of.append(i)
    second, place = [], []
    for k, raw in enumerate(raws):
        if not _is_invented(raw["text"]):
            for u, c in _kana(raw["text"]):
                second.append(u)
                place.append((k, c))
    alone: dict[int, dict[int, int]] = {}  # raw segment → character → the line before it
    matcher = difflib.SequenceMatcher(None, "".join(first), "".join(second), autojunk=False)
    for op, i1, _i2, j1, j2 in matcher.get_opcodes():
        if op == "insert" and j2 - j1 >= GAP_SOUNDS:
            for k, c in place[j1:j2]:
                alone.setdefault(k, {})[c] = line_of[i1 - 1] if i1 else -1
    out: list[_Missed] = []
    for k, chars in alone.items():
        raw = raws[k]
        text = raw["text"].strip()
        words = json.loads(raw["words_json"] or "[]")
        start, end = (float(Fraction(raw[t] * raw["tb_num"], raw["tb_den"])) - origin for t in ("start_ticks", "end_ticks"))
        at = segmentation.char_times(text, words, start, end)
        cuts = sorted({0, len(text), *segmentation.safe_boundaries(text)})
        for pc in segmentation.segment(text, words, start, end):
            inside = [c for c in chars if pc.char_start <= c < pc.char_end]
            heard = [c for _u, c in _kana(text) if pc.char_start <= c < pc.char_end]
            if sum(c in chars for c in heard) >= 0.7 * len(heard) > 0:
                a, b = pc.char_start, pc.char_end
            elif len(inside) >= 3 and sum(c in chars for c in heard) >= GAP_SOUNDS:  # part of the line: whole words
                a = max(pc.char_start, min(cuts, key=lambda x: abs(x - inside[0])))
                b = min(pc.char_end, min(cuts, key=lambda x: abs(x - inside[-1] - 1)))
            else:
                continue
            while a < b and (text[a].isspace() or text[a] in "、。"):
                a += 1
            line = text[a:b].rstrip()
            if len(line) > 1 and not _is_filler(line):
                b = a + len(line)
                out.append(_Missed(chars[inside[0]], line, [origin + at[c][0] for c in range(a, b)], origin + at[b - 1][1],
                                   raw["id"], (a, b)))
    return out


def _fit_in(proj: Project, segs: list, m: _Missed, last: _Missed | None) -> tuple[int, int]:
    """Start and end ticks for a missed line, between the lines around it (whose own times are rough)."""
    start, end = m.times[0], max(m.end, m.times[-1] + 0.1)
    if last is not None and last.after == m.after:
        start = max(start, last.end)
    if m.after >= 0:
        start = max(start, float(proj.get_segment(segs[m.after].id).start) + 0.1)
    if m.after + 1 < len(segs):
        start = min(start, float(proj.get_segment(segs[m.after + 1].id).start) - 0.01)
    tb = TimeBase(segs[0].tb_num, segs[0].tb_den) if segs else TimeBase(1, 1000)
    a, b = (tb.from_seconds_round(Fraction(max(0.0, x)).limit_denominator(100000)) for x in (start, end))
    return a, max(b, a + 1)


def analyze(project: Path, second_hearing: bool = True, progress: ProgressFn | None = None,
            cancel: threading.Event | None = None, fine_timing: bool = True) -> LyricsResult:
    """Hear the song a second time, mark the lines the two hearings disagree on, link repeated passages, time every
    syllable. When ReazonSpeech heard the song first, Whisper's words replace a line's where the two roughly agree
    (12% of the sounds wrong against 20% on one song) and ReazonSpeech keeps boundaries and timing."""
    progress = progress or (lambda f, s: None)
    t0 = time.monotonic()
    with Project.open(project) as proj:
        runs = [r for r in proj.runs() if r["status"] == "done" and json.loads(r["settings_json"]).get("lyrics")
                and not json.loads(r["settings_json"]).get("candidate_only")]
        if not runs:
            raise ProjectError("no lyrics-mode recognition in this project (use the Lyrics preset first)")
        run = runs[-1]
        tb = Fraction(run["tb_num"], run["tb_den"])
        ws = float(run["range_start_ticks"] * tb)
        we = float(run["range_end_ticks"] * tb) if run["range_end_ticks"] is not None else None
        media = Path(proj.source(run["source_id"])["path"])
        segs = [s for s in proj.segments(run["source_id"]) if s.text_ja.strip()
                and float(s.end) > ws and (we is None or float(s.start) < we)]
    untouched = lambda s: s.review_state in ("new", "flagged") and not s.locks  # noqa: E731
    invented = [s for s in segs if _is_invented(s.text_ja) and untouched(s)]
    other = _other_hearing(run) if second_hearing else None
    if other:  # the second hearing fills the place of a passage the first got stuck in
        with Project.open(project) as proj:
            stuck = {r["id"] for r in proj.raw_segments(run["id"]) if _is_stuck(r["text"])}
        invented += [s for s in segs if s.raw_segment_id in stuck and untouched(s)]
    segs = [s for s in segs if s not in invented]
    second = sounds = None
    missed: list[_Missed] = []
    hearings: dict[str, str] = {}
    swap = other is not None and run["engine"] != "faster-whisper"  # the second hearing is the better one
    if other:
        preset, over = other
        r = tsvc.transcribe(tsvc.TranscribeRequest(
            media=media, project=Path(project), start=Fraction(ws).limit_denominator(1000),
            end=Fraction(we).limit_denominator(1000) if we is not None else None, preset=preset,
            candidate_only=True, audio_variant="vocals", vad_clip=False, settings=over),
            lambda f, s: progress(0.6 * f, f"second hearing: {s}"), cancel)
        second = r.run_id
        with Project.open(project) as proj:
            if not swap:
                from .lyric_align import char_times, heard_sounds
                sounds = heard_sounds(proj, second)
                origin = float(Fraction(json.loads(next(x for x in proj.runs() if x["id"] == second)["audio_json"])
                                        .get("origin", "0")))
                missed = _missed([s.text_ja for s in segs], proj.raw_segments(second), origin)
            # what became a line of its own is no other version of the lines beside it
            heard = _run_text(proj, second, skip=_is_invented, without={m.raw: [x.span for x in missed if x.raw == m.raw]
                                                                        for m in missed})
        original = "".join(s.text_ja for s in segs)
        pos = 0
        for s in segs:
            hearings[s.id] = _map_span(original, pos, pos + len(s.text_ja), heard)
            pos += len(s.text_ja)
    progress(0.62, "comparing hearings and finding repeats")
    readings = {s.id: _reading(s.text_ja) for s in segs}
    # repeated passages: link lines whose readings match closely (choruses)
    groups: dict[str, int] = {}
    n_groups = 0
    for i, a in enumerate(segs):
        if a.id in groups or len(readings[a.id]) < 4:
            continue
        members = [b for b in segs[i + 1:] if b.id not in groups and len(readings[b.id]) >= 4
                   and _similar(readings[a.id], readings[b.id]) >= REPEAT_AT]
        if members:
            n_groups += 1
            for m in [a, *members]:
                groups[m.id] = n_groups
    uncertain = dropped = rewritten = added = 0
    if swap:
        from .lyric_align import heard_sounds
        with Project.open(project) as proj:
            sounds = heard_sounds(proj, run["id"])
    with Project.open(project) as proj:
        with proj.edit("Lyrics analysis") as g:
            for s in invented:
                before = s.snapshot()
                s.deleted = True
                g.update(s, before)
                dropped += 1
            for s in segs:
                seg = proj.get_segment(s.id)
                before = seg.snapshot()
                heard = hearings.get(seg.id)
                if other and untouched(seg) and (
                        (_is_filler(seg.text_ja) and not heard)
                        or (_is_thanks(seg.text_ja) and "アリガト" not in _reading(heard or ""))):
                    # a lone はい/うん (or thank you) over music, heard by one recogniser only: not lyrics
                    seg.deleted = True
                    g.update(seg, before)
                    dropped += 1
                    continue
                flags = [f for f in seg.flags if f.get("code") not in ("uncertain_lyric", "repeat")]
                cands = [c for c in seg.formatting.get("candidates", []) if not c.get("lyrics")]
                if other:
                    sim = _similar(readings[seg.id], _reading(heard or ""))
                    if swap and heard and SWAP_FROM <= sim < 1.0 and not _is_filler(heard) \
                            and untouched(seg):
                        # Whisper's words, ReazonSpeech's timing; the first hearing stays as an alternative
                        from .lyric_align import char_times
                        first = seg.text_ja
                        seg.text_ja = heard
                        times = char_times(heard, sounds, float(seg.start), float(seg.end))
                        seg.formatting = {k: v for k, v in seg.formatting.items() if k != "raw_span"}
                        if times:
                            seg.formatting["char_times"] = times
                        if seg.romaji is not None and "romaji" not in seg.locks:
                            seg.romaji_stale = True
                        cands.append({"text": first, "engine": "first hearing (ReazonSpeech)", "lyrics": True})
                        heard, readings[seg.id] = first, _reading(heard)
                        rewritten += 1
                    filler = _is_filler(seg.text_ja)
                    if sim < UNSURE_BELOW or (filler and not heard):
                        uncertain += 1
                        why = ("only one recogniser heard this (possibly a backing vocal or an artefact)"
                               if not heard else f"the two recognisers heard different words (similarity {sim:.2f})")
                        flags.append({"code": "uncertain_lyric", "heuristic": True, "detail": why})
                        if heard and all(c["text"] != heard for c in cands):
                            cands.append({"text": heard, "engine": "second hearing", "run": second,
                                          "lyrics": True})
                        guess = _phonetic(seg.text_ja)
                        if guess and guess != seg.text_ja:
                            cands.append({"text": guess, "engine": "phonetic guess (kana only)", "lyrics": True})
                if seg.id in groups:
                    k = groups[seg.id]
                    others = [o for o in segs if groups.get(o.id) == k and o.id != seg.id]
                    when = ", ".join(f"{int(float(o.start)) // 60}:{int(float(o.start)) % 60:02d}" for o in others[:4])
                    flags.append({"code": "repeat", "heuristic": True,
                                  "detail": f"repeated passage {k}: also at {when}"})
                    for o in others:
                        if o.text_ja != seg.text_ja and all(c["text"] != o.text_ja for c in cands):
                            cands.append({"text": o.text_ja, "engine": f"same passage at "
                                          f"{int(float(o.start)) // 60}:{int(float(o.start)) % 60:02d}", "lyrics": True})
                    seg.formatting = dict(seg.formatting, repeat_group=k)
                seg.flags = flags
                seg.formatting = dict(seg.formatting, candidates=cands)
                if any(f["code"] == "uncertain_lyric" for f in flags) and seg.review_state == "new":
                    seg.review_state = "flagged"
                if other and not swap and untouched(seg) and (
                        times := char_times(seg.text_ja.strip(), sounds, float(seg.start), float(seg.end))):
                    # Whisper stamps a line's first word up to seconds early; the other recognisers do not
                    seg.formatting["char_times"] = times
                    seg.start_ticks = min(seg.tb.from_seconds_round(Fraction(times[0]).limit_denominator(100000)),
                                          seg.end_ticks - 1)
                g.update(seg, before)
            for k, m in enumerate(missed):
                line = _fit_in(proj, segs, m, missed[k - 1] if k else None)
                g.insert(Segment(id=new_id(), source_id=run["source_id"], stream_index=run["stream_index"], text_ja=m.text,
                                 start_ticks=line[0], end_ticks=line[1], tb_num=run["tb_num"], tb_den=run["tb_den"],
                                 run_id=second, raw_segment_id=m.raw, seq=0, review_state="flagged",
                                 flags=[{"code": "uncertain_lyric", "heuristic": True,
                                         "detail": "only the second recogniser heard this"}],
                                 formatting={"raw_span": list(m.span), "char_times": [round(x, 3) for x in m.times]}))
                added += 1
                uncertain += 1
    timed, error = 0, ""
    if fine_timing:
        try:
            timed = retime(project, lambda f, s: progress(0.65 + 0.35 * f, s), cancel)
        except (RuntimeError, OSError, ValueError) as e:  # the recogniser's own times are used
            error = (str(e).splitlines() or [type(e).__name__])[0][:300]
    progress(1.0, "done")
    return LyricsResult(Path(project), len(segs) + len(invented) + added - dropped, uncertain, n_groups, second,
                        round(time.monotonic() - t0, 1), rewritten, dropped, added, timed, error)


def retime(project: Path, progress: ProgressFn | None = None, cancel: threading.Event | None = None) -> int:
    """Time the Japanese lines, as heard or as corrected since, syllable by syllable with the karaoke aligner (its
    pack; without it only Whisper's coarse times are made finer). Pasted lyrics were timed when they were pasted.
    Returns the lines the aligner timed.

    ``formatting["timed_text"]`` keeps what was timed, so a line is done again only when its words change. All lines go
    to the aligner even then: a line's sounds must not be looked for in its neighbours' singing."""
    from . import karaoke_timing
    from .lyric_align import _refine, _song_runs, char_times, heard_sounds
    progress = progress or (lambda f, s: None)
    fine = karaoke_timing.enabled("ja")
    with Project.open(project) as proj:
        runs = _song_runs(proj, None)
        if not runs:
            return 0  # imported lyrics: never listened to
        source_id = runs[-1]["source_id"]
        runs = [r for r in runs if r["source_id"] == source_id]
        segs = [s for s in proj.segments(source_id) if s.text_ja.strip()]
        stale = {s.id for s in segs if not _is_timed(s)}
        first = ([r for r in runs if not json.loads(r["settings_json"]).get("candidate_only")] or runs)[-1]
        coarse = first["engine"] == "faster-whisper"
        if not stale or not (fine or coarse):
            return 0
        # Whisper stamps the first word of a line up to seconds early; the other recognisers time every character. The
        # length leaves out "Try harder", which hears a few seconds
        size = lambda r: int(json.loads(r["audio_json"] or "{}").get("num_samples") or 0)  # noqa: E731
        by = next((r for r in reversed(runs) if r["engine"] != "faster-whisper" and size(r) >= 0.9 * size(first)), first)
        heard = heard_sounds(proj, by["id"])
        texts = [s.text_ja.strip() for s in segs]
        timed: list = []
        for s, text in zip(segs, texts):
            a, b = float(s.start), float(s.end)
            known = len(s.formatting.get("char_times") or []) == len(text)
            times = sung_times(proj, s) if known or not coarse else None
            if times is None and (times := char_times(text, heard, a, b)):
                a = times[0]
            times = times or sung_times(proj, s) or [a + (b - a) * i / len(text) for i in range(len(text))]
            timed.append((a, b, times, any(f.get("code") == "lyric_timing_guess" for f in s.flags)))
        old = list(timed)
        if fine:
            _refine(proj, runs, source_id, texts, timed, progress, cancel)
        n = 0
        with proj.edit("Time the lyrics") as g:
            for i, (s, (start, end, times, _guess)) in enumerate(zip(segs, timed)):
                if s.id not in stale:
                    continue
                seg = proj.get_segment(s.id)
                before = seg.snapshot()
                n += timed[i] is not old[i]
                if "timing" not in seg.locks and (start, end) != (float(s.start), float(s.end)):
                    after = timed[i + 1][0] if i + 1 < len(timed) else None
                    if after is not None and end > after:
                        end = max(start + 0.3, after - 0.05)
                    a, b = (seg.tb.from_seconds_round(Fraction(t).limit_denominator(100000)) for t in (start, end))
                    seg.start_ticks, seg.end_ticks = a, max(b, a + 1)
                seg.formatting = dict(seg.formatting, char_times=[round(t, 3) for t in times],
                                      **({"timed_text": texts[i]} if fine else {}))
                g.update(seg, before)
    return n


def _is_timed(seg) -> bool:
    text, times = seg.text_ja.strip(), seg.formatting.get("char_times") or []
    return len(times) == len(text) and (seg.formatting.get("timed_text") == text
                                        or bool(seg.formatting.get("lyrics_pasted")))


def _is_filler(text: str) -> bool:
    return text.strip("、。！？!?ー〜…・ ") in _FILLERS


# --- karaoke ------------------------------------------------------------------------------------

def sung_times(proj: Project, seg) -> list[float] | None:
    """When each character of the line is sung (seconds): pasted or aligned lyrics carry their own times, a line as
    recognised has the recogniser's. None when the line was edited since and matches neither."""
    text = seg.text_ja.strip()
    pasted = seg.formatting.get("char_times")  # timed by services/lyric_align.py or english_song.py
    if pasted and len(pasted) == len(text):
        return [float(t) for t in pasted]
    raw = proj.raw_segment(seg.raw_segment_id) if seg.raw_segment_id else None
    run = next((r for r in proj.runs() if r["id"] == raw["run_id"]), None) if raw else None
    if not run:
        return None
    words = json.loads(raw["words_json"] or "[]")
    origin = float(Fraction(json.loads(run["audio_json"])["origin"]))
    chars = [(origin + float(w["start"]), ch) for w in words if w.get("start") is not None
             for ch in (w.get("text") or "")]
    rt = raw["text"].strip()
    span = seg.formatting.get("raw_span") or [0, len(rt)]
    piece = rt[span[0]:span[1]].strip()
    joined = "".join(c for _t, c in chars)
    at = joined.find(piece) if piece == text else -1
    times = [t for t, _c in chars[at:at + len(text)]] if at >= 0 else []
    return times if len(times) == len(text) else None


def karaoke_body(text: str, times: list[float] | None, start: float, end: float, english: bool = False,
                 tag: str = "k") -> str:
    """ASS karaoke tags for a line shown from ``start`` to ``end``: one per character, or per syllable for English
    (letters lit one by one would lose their spacing). Without times, spread evenly."""
    from ..formats.ass import AssRaw, escape_text
    dur_cs = max(1, round((end - start) * 100))
    if not times or len(times) != len(text):
        step = dur_cs / len(text)
        ks = [round(step * (i + 1)) - round(step * i) for i in range(len(text))]
    else:
        marks = [max(0, round((t - start) * 100)) for t in times] + [dur_cs]
        marks[0] = 0
        ks = [b - a for a, b in zip(marks, marks[1:])]
        if not english:
            ks = [max(1, k) for k in ks]
    if english:
        from ..english.song_text import groups
        cuts = groups(text)
        parts = [(text[a:b], max(0, sum(ks[a:b]))) for a, b in zip(cuts, cuts[1:] + [len(text)])]
    else:
        parts = list(zip(text, ks))
    out = []
    for chars, k in parts:
        piece = " " if chars.isspace() else escape_text(chars)  # escape_text strips a lone space to nothing
        out.append(f"{{\\{tag}{k}}}{piece}" if piece else "")
    return AssRaw("".join(out))


def karaoke_text(proj: Project, seg) -> str:
    """ASS karaoke ({\\kNN} per character or English syllable) from the times the line carries; even spread when
    it was edited and no longer matches them."""
    text = seg.text_ja.strip()
    if not text:
        return ""
    return karaoke_body(text, sung_times(proj, seg), float(seg.start), float(seg.end),
                        seg.formatting.get("lang") == "en")
