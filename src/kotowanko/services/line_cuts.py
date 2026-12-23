"""Cut lines too long for one subtitle, after everything that rewrites lines has run.

Recognition cuts its own lines to size, but lines written later (second listen, the consensus recheck) stayed whole:
one 16 s subtitle held seven captions. Each unedited line that is too long is heard again by ReazonSpeech for the
time of each character, the line's own words are laid along those times, and it is cut where a sentence ends or the
voice pauses. The words never change; Ctrl+Z undoes it.

Measured and left out (BENCHMARKS.md): cutting every line at its sentence ends scored lower, and joining lines cut
at a breath helped on the episodes it was tuned on but not on others.
"""

from __future__ import annotations

import difflib
import threading
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable

from .. import segmentation
from ..asr import engines
from ..project.store import Project, Segment, _mark_derived_stale, new_id
from .second_listen import _pcm, _protected, _recognitions, listening_audio

ProgressFn = Callable[[float, str], None]
PAD = 0.3
CHUNK = 7.0  # ReazonSpeech drops most of a long clip: it hears long lines in parts, divided where it is quietest
CHAR = 0.25  # seconds one character may last before the rest of the time to the next counts as a pause


@dataclass
class Rules:
    grammar_gap: float = 0.1  # pause needed at a sentence end known by grammar only
    weak_gap: float = 0.3  # … at a comma, a space or beside an interjection
    any_gap: float = 0.6  # … between any two phrases
    max_dur: float = 6.0
    max_chars: int = 28
    min_dur: float = 0.7


@dataclass
class CutResult:
    project: Path
    cut: int = 0  # lines cut
    lines: int = 0  # lines they became
    details: list = field(default_factory=list)

    def to_json(self) -> dict:
        return dict(self.__dict__, project=str(self.project))


def candidates(segs: list[Segment], rules: Rules) -> list[Segment]:
    """Unedited lines too long for one subtitle."""
    return [s for s in segs if not s.formatting.get("untimed") and not s.formatting.get("theme_song")
            and not s.formatting.get("ass_kind") and not _protected(s) and len(s.text_ja.strip()) >= 4
            and (float(s.duration) > rules.max_dur or len(s.text_ja) > rules.max_chars)]


def char_times(text: str, heard: list[tuple[str, float]], start: float, end: float) -> list[tuple[float, float]] | None:
    """(start, end) of each character of ``text``, from the characters another decode of the same audio heard and
    when; characters it did not hear lie evenly between those it did. None if the two have too little in common."""
    from ..japanese.romaji import to_katakana
    ours, theirs = to_katakana(text), to_katakana("".join(c for c, _ in heard))
    if len(ours) != len(text) or len(theirs) != len(heard):
        return None
    known = {b.a + i: heard[b.b + i][1]
             for b in difflib.SequenceMatcher(None, ours, theirs, autojunk=False).get_matching_blocks()
             for i in range(b.size)}
    if len(known) < max(2, 0.4 * sum(c.isalnum() for c in text)):
        return None
    at, starts = sorted(known), []
    for i in range(len(text)):
        if i in known:
            starts.append(known[i])
            continue
        left = max((k for k in at if k < i), default=None)
        right = min((k for k in at if k > i), default=None)
        a, ka = (known[left], left) if left is not None else (start, -1)
        b, kb = (known[right], right) if right is not None else (end, len(text))
        starts.append(a + (b - a) * (i - ka) / (kb - ka))
    starts = [min(max(t, start), end) for t in starts]
    for i in range(1, len(starts)):
        starts[i] = max(starts[i], starts[i - 1])
    return [(a, min(b, a + CHAR)) for a, b in zip(starts, [*starts[1:], end])]


def spread(text: str, pcm, sr: int, origin: float, start: float, end: float) -> list[tuple[float, float]] | None:
    """Character times when no other decode helps: the characters laid evenly over the voiced parts of the line."""
    import numpy as np
    frame = int(0.05 * sr)
    x = pcm[max(0, int((start - origin) * sr)):int((end - origin) * sr)]
    n = len(x) // frame
    if n < 4:
        return None
    level = 10 * np.log10(1e-12 + (x[:n * frame].reshape(n, frame) ** 2).mean(axis=1))
    voiced = np.flatnonzero(level > np.percentile(level, 95) - 25)  # the vocals between two sentences are far quieter
    at = [start + 0.05 * float(voiced[int(i * len(voiced) / len(text))]) for i in range(len(text))]
    return [(a, min(b, a + CHAR)) for a, b in zip(at, [*at[1:], end])]


def pieces(text: str, times: list[tuple[float, float]], rules: Rules) -> list[segmentation.Piece]:
    need = {3: 0.0, 2: rules.grammar_gap, 1: rules.weak_gap}

    def gap(i: int) -> float:
        return max(0.0, times[i][0] - times[i - 1][1])
    cuts = {i for i, sure in segmentation.sentence_ends(text).items() if gap(i) >= need[sure]}
    cuts |= {i for i in segmentation.safe_boundaries(text) if gap(i) >= rules.any_gap}
    st = segmentation.Settings(max_dur=rules.max_dur, max_chars=rules.max_chars, min_dur=rules.min_dur,
                               hard_gap=rules.any_gap)
    return segmentation.segment(text, [], times[0][0], times[-1][1], st, times=times, cuts=sorted(cuts))


def hear(audio, spans: list[tuple[float, float]], cancel=None, progress=None) -> list[list[tuple[str, float]]]:
    """Characters ReazonSpeech hears in each span (seconds in the source) and when each starts."""
    from ..asr.runner import run_worker
    from .transcribe import _cpu_threads
    out: list[list[tuple[str, float]]] = [[] for _ in spans]
    rz = engines.engine("reazonspeech-k2")
    try:
        model = engines.find_model("reazon:k2-v2")
    except Exception:
        model = None
    if not rz.available or model is None:
        return out  # ``spread`` places the characters by the voice level alone
    sr, o = audio.sample_rate, float(audio.origin)

    def on(ev):
        k = ev.get("span")
        if ev.get("event") == "segment" and k is not None:
            for w in ev.get("words") or []:
                for c in (w.get("text") or "").strip():
                    out[k].append((c, o + w["start"]))
        elif ev.get("event") == "progress" and progress:
            progress(ev.get("fraction", 0), "finding where sentences end")
    threads = _cpu_threads(None)
    run_worker(rz.python, rz.worker, {"audio": str(audio.path), "model": model.files, "threads": threads, "max_chunk_s": CHUNK,
                                      "spans": [[int(max(0.0, a - o) * sr), int((b - o) * sr)] for a, b in spans]},
               on, cancel, threads=threads)
    return out


def pending(project: Path) -> bool:
    """True when the latest recognition's lines have not been through here."""
    with Project.open(project) as proj:
        runs = _recognitions(proj)
        return bool(runs) and proj.get_meta("line_cuts_run") != runs[-1]["id"]


def _mark_done(project: Path) -> None:
    with Project.open(project) as proj:
        runs = _recognitions(proj)
        if runs:
            proj.set_meta("line_cuts_run", runs[-1]["id"])


def run(project: Path, progress: ProgressFn | None = None, cancel: threading.Event | None = None,
        rules: Rules | None = None, hearing=hear) -> CutResult:
    rules = rules or Rules()
    res = CutResult(Path(project))
    with Project.open(project) as proj:
        src, audio, _vocals = listening_audio(proj, cancel=cancel)
        lines = candidates(proj.segments(src["id"]), rules)
    if not lines:
        _mark_done(project)
        return res
    pcm, sr = _pcm(audio.path)
    heard = hearing(audio, [(float(s.start) - PAD, float(s.end) + PAD) for s in lines], cancel, progress)
    with Project.open(project) as proj, proj.edit("Cut lines at sentence ends") as g:
        for old, chars in zip(lines, heard):
            seg = proj.get_segment(old.id)
            text = seg.text_ja.strip()
            if seg.deleted or _protected(seg) or seg.text_ja != old.text_ja:
                continue  # changed while we listened
            a, b = float(seg.start), float(seg.end)
            times = char_times(text, chars, a, b) or spread(text, pcm, sr, float(audio.origin), a, b)
            parts = pieces(text, times, rules) if times else []
            if len(parts) < 2:
                continue
            before, tb = seg.snapshot(), seg.tb
            at = [seg.start_ticks, *(tb.from_seconds_round(Fraction(p.start).limit_denominator(100000)) for p in parts[1:]),
                  seg.end_ticks]
            if any(b <= a for a, b in zip(at, at[1:])):
                continue
            seg.deleted = True
            g.update(seg, before)
            for k, p in enumerate(parts):
                end = at[k + 1]
                if k + 1 < len(parts):  # stop with the voice, not with the next sentence
                    end = max(at[k] + 1, min(end, tb.from_seconds_round(Fraction(p.end).limit_denominator(100000))))
                # no raw_span: each piece is a sentence to translate by itself, unless it ends mid-sentence. The
                # alternatives were for the whole line, so they stay with it (undo)
                child = Segment(id=new_id(), source_id=seg.source_id, stream_index=seg.stream_index, start_ticks=at[k],
                                end_ticks=end, tb_num=tb.num, tb_den=tb.den, text_ja=p.text.strip("、, 　"),
                                speaker=seg.speaker, run_id=seg.run_id, raw_segment_id=seg.raw_segment_id,
                                parent_ids=[seg.id], flags=list(seg.flags), review_state=seg.review_state, seq=seg.seq,
                                formatting={a: b for a, b in seg.formatting.items() if a not in ("raw_span", "candidates")})
                _mark_derived_stale(child)
                g.insert(child)
            res.cut += 1
            res.lines += len(parts)
            res.details.append({"at": round(float(seg.start), 2), "text": [p.text for p in parts]})
    _mark_done(project)
    return res
