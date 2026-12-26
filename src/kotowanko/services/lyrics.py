"""Lyrics mode follow-up: a second hearing of the separated vocals, uncertainty marks, phonetic
guesses, repeated passages, and karaoke timing.

Nothing is decided for you. A line the two recognisers heard differently is flagged
``uncertain_lyric`` (heuristic) and keeps its text; the other hearing and a kana-only phonetic guess
become alternatives (keys 1–9). Repeated passages (choruses) are linked so you can make them
consistent; agreement between recognisers is shown, never taken as proof.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable

from ..project.store import Project, ProjectError
from . import transcribe as tsvc
from .escalate import _map_span, _run_text

ProgressFn = Callable[[float, str], None]
SWAP_FROM = 0.3  # hearings this alike are the same line heard twice: take the second hearing's words
UNSURE_BELOW = 0.6  # reading similarity under which two hearings count as different words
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
    import difflib
    if not a and not b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def _phonetic(text: str) -> str:
    """Kana-only rendering: what was heard, without committing to kanji (a guess, said as one)."""
    from ..japanese.romaji import to_hiragana
    return to_hiragana(_reading(text))


def analyze(project: Path, second_preset: str | None = "accurate", progress: ProgressFn | None = None,
            cancel: threading.Event | None = None, text_from_second: bool = True) -> LyricsResult:
    """``text_from_second``: the second hearing (Whisper on the vocals) writes the words of each line where
    the two hearings roughly agree; the first (ReazonSpeech) keeps the line boundaries and the timing.
    Measured on a song against its lyric sheet: Whisper 12% kana error, ReazonSpeech 20%; ReazonSpeech's
    per-character times were the reliable ones."""
    progress = progress or (lambda f, s: None)
    t0 = time.monotonic()
    with Project.open(project) as proj:
        runs = [r for r in proj.runs() if r["status"] == "done" and json.loads(r["settings_json"]).get("lyrics")]
        if not runs:
            raise ProjectError("no lyrics-mode recognition in this project (use the Lyrics preset first)")
        run = runs[-1]
        tb = Fraction(run["tb_num"], run["tb_den"])
        ws = float(run["range_start_ticks"] * tb)
        we = float(run["range_end_ticks"] * tb) if run["range_end_ticks"] is not None else None
        media = Path(proj.source(run["source_id"])["path"])
        segs = [s for s in proj.segments(run["source_id"]) if s.text_ja.strip()
                and float(s.end) > ws and (we is None or float(s.start) < we)]
    second = None
    hearings: dict[str, str] = {}
    if second_preset:
        r = tsvc.transcribe(tsvc.TranscribeRequest(
            media=media, project=Path(project), start=Fraction(ws).limit_denominator(1000),
            end=Fraction(we).limit_denominator(1000) if we is not None else None, preset=second_preset,
            candidate_only=True, audio_variant="vocals", vad_clip=False),
            lambda f, s: progress(0.85 * f, f"second hearing: {s}"), cancel)
        second = r.run_id
        with Project.open(project) as proj:
            heard = _run_text(proj, second)
        original = "".join(s.text_ja for s in segs)
        pos = 0
        for s in segs:
            hearings[s.id] = _map_span(original, pos, pos + len(s.text_ja), heard)
            pos += len(s.text_ja)
    progress(0.9, "comparing hearings and finding repeats")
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
    uncertain = dropped = rewritten = 0
    sounds = None
    if second_preset is not None and text_from_second:
        from .lyric_align import heard_sounds
        with Project.open(project) as proj:
            sounds = heard_sounds(proj, run["id"])
    with Project.open(project) as proj:
        with proj.edit("Lyrics analysis") as g:
            for s in segs:
                seg = proj.get_segment(s.id)
                before = seg.snapshot()
                if second_preset is not None and not hearings.get(seg.id) and _is_filler(seg.text_ja) \
                        and seg.review_state in ("new", "flagged") and not seg.locks:
                    # a lone はい/うん over music, heard by one recogniser only: instruments, not lyrics
                    seg.deleted = True
                    g.update(seg, before)
                    dropped += 1
                    continue
                flags = [f for f in seg.flags if f.get("code") not in ("uncertain_lyric", "repeat")]
                cands = [c for c in seg.formatting.get("candidates", []) if not c.get("lyrics")]
                heard = hearings.get(seg.id)
                if second_preset is not None:
                    sim = _similar(readings[seg.id], _reading(heard or ""))
                    if sounds is not None and heard and SWAP_FROM <= sim < 1.0 and not _is_filler(heard) \
                            and seg.review_state in ("new", "flagged") and not seg.locks:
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
                            cands.append({"text": heard, "engine": "second hearing (vocals)", "run": second,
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
                g.update(seg, before)
    progress(1.0, "done")
    return LyricsResult(Path(project), len(segs) - dropped, uncertain, n_groups, second,
                        round(time.monotonic() - t0, 1), rewritten, dropped)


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
