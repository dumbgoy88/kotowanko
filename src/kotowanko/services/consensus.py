"""Consensus recognition (slow): lines heard by three recognisers, the agreed version kept.

Runs on its own after a ReazonSpeech recognition and its second listen when the anime-whisper pack is installed
(``pending``): accuracy over speed. "Recheck all" in the editor and ``kotowanko consensus`` run it by hand.

No recogniser beat ReazonSpeech alone on anime, but they err differently: per line, the version whose kana
are closest to the other two (the medoid; ties keep ReazonSpeech) misheard fewer sounds. Measured with
caption cues as the lines on eight anime episodes: 17.6% → 14.7% kana CER (ReazonSpeech + anime-whisper +
Whisper large-v3). Each line is heard on the audio the recognition heard (the separated vocals for anime),
0.3 s either side. Lines you edited, approved or locked, spoken English and opening/ending songs are left
alone. A changed line keeps the other versions as alternatives and is flagged ``consensus`` for review.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..asr import engines
from ..asr.runner import run_worker
from ..project.store import Project, _mark_derived_stale
from .lyrics import _reading
from .second_listen import _protected, listening_audio

ProgressFn = Callable[[float, str], None]
PAD = 0.3  # seconds of audio either side of a line, as measured
MIN_LINE = 0.3
MAX_LINE = 29.0  # Whisper hears 30 s at most: a longer line would be judged on its first part only


@dataclass
class ConsensusResult:
    project: Path
    lines: int
    changed: int
    elapsed_s: float
    recognisers: list = field(default_factory=list)
    skipped_agreed: int = 0  # lines the first two recognisers agreed on: not heard a third time
    details: list = field(default_factory=list)

    def to_json(self) -> dict:
        d = dict(self.__dict__)
        d["project"] = str(self.project)
        return d


def _lev(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def medoid(texts: list[str]) -> int:
    """Index of the text whose kana reading is closest to all the others (the first wins a tie)."""
    kana = [_reading(t) if t else "" for t in texts]
    return min(range(len(texts)), key=lambda i: (sum(_lev(kana[i], kana[j]) for j in range(len(texts)) if j != i), i))


def available() -> tuple[bool, str]:
    from . import speech_models
    if not speech_models.installed("anime-whisper"):
        return False, "the anime-whisper pack is not installed (`kotowanko models install anime-whisper`)"
    fw = engines.engine("faster-whisper")
    if not fw.available:
        return False, "Whisper (faster-whisper) is not available: " + fw.reason
    try:
        engines.find_model("fw:large-v3")
    except Exception as exc:
        return False, f"Whisper large-v3 is not installed: {exc}"
    return True, ""


def advisable(project: Path) -> tuple[bool, str]:
    """False after Haas: heard one at a time, lines lose the context Haas had, and on eight episodes every vote with
    other hearings raised the misheard sounds from 13.7 to 14.4-17.2%."""
    from .second_listen import _recognitions
    with Project.open(project) as proj:
        runs = _recognitions(proj)
    if runs and runs[-1]["engine"] == "haas":
        return False, "these lines were recognised with Haas, and the recheck made Haas's lines worse in every test"
    return True, ""


def pending(project: Path) -> bool:
    """True when the latest recognition was ReazonSpeech (the first hearing this was measured with) and the
    automatic recheck has not run on it yet. Whisper-first recognition (the editor's "accurate") would be
    judged by the same Whisper twice."""
    from .second_listen import _recognitions
    with Project.open(project) as proj:
        runs = _recognitions(proj)
        return bool(runs) and runs[-1]["engine"] == "reazonspeech-k2" and proj.get_meta("consensus_run") != runs[-1]["id"]


def _mark_done(project: Path) -> None:
    from .second_listen import _recognitions
    with Project.open(project) as proj:
        runs = _recognitions(proj)
        if runs:
            proj.set_meta("consensus_run", runs[-1]["id"])


def slow_half(lines: list) -> list:
    """The lines with the fewest kana per second (at or below the median): where ReazonSpeech dropped or
    misheard sounds. On eight caption-referenced episodes, rechecking only these lowered kana CER more than
    rechecking every line (20.1% vs 20.5%; changes to fast, well-heard lines were mostly noise), at half the cost."""
    rate = {s.id: len(_reading(s.text_ja)) / max(0.3, float(s.end - s.start)) for s in lines}
    if not rate:
        return []
    median = sorted(rate.values())[len(rate) // 2]
    return [s for s in lines if rate[s.id] <= median]


def run(project: Path, progress: ProgressFn | None = None, cancel: threading.Event | None = None,
        all_lines: bool = False, fast: bool = False) -> ConsensusResult:
    """``fast``: Whisper large-v3 hears several lines per 30 s window (about 3× faster overall). Measured on three
    caption episodes it kept about 85% of the gain (kana CER 24.0 / 6.7 / 20.5% against 23.6 / 7.2 / 18.7%)."""
    from . import speech_models
    progress = progress or (lambda f, s: None)
    ok, why = available()
    if not ok:
        raise RuntimeError(why)
    t0 = time.monotonic()
    with Project.open(project) as proj:
        src, audio, _vocals = listening_audio(proj, cancel=cancel)
        lines = [s for s in proj.segments(src["id"])
                 if not s.formatting.get("untimed") and not _protected(s) and not s.formatting.get("theme_song")
                 and s.text_ja.strip() and MIN_LINE <= float(s.end - s.start) <= MAX_LINE]
        if not all_lines:
            lines = slow_half(lines)
    o, sr = float(audio.origin), audio.sample_rate
    clips = [[int(max(0.0, float(s.start) - o - PAD) * sr), int((float(s.end) - o + PAD) * sr)] for s in lines]
    res = ConsensusResult(Path(project), len(lines), 0, 0.0, ["ReazonSpeech (first recognition)",
                                                             "anime-whisper", "Whisper large-v3"])
    if not lines:
        _mark_done(project)
        res.elapsed_s = round(time.monotonic() - t0, 1)
        return res
    fw = engines.engine("faster-whisper")
    from .transcribe import _cpu_threads
    threads = _cpu_threads(None)
    heard: list[list[str]] = []
    plan = [(str(speech_models.pack_dir("anime-whisper")), 5, "anime-whisper"),
            (engines.find_model("fw:large-v3").path, 0, "Whisper large-v3")]
    todo = list(range(len(lines)))
    for n, (model, ngram, label) in enumerate(plan):
        texts = [""] * len(lines)
        if n == 1:
            # where ReazonSpeech and anime-whisper already agree, that version wins whatever a third says: on the
            # caption benchmark they agreed on 35% of the lines, the slow recogniser's share saved
            todo = [k for k in todo if _reading(lines[k].text_ja) != _reading(heard[0][k])]
            res.skipped_agreed = len(lines) - len(todo)
        if not todo:
            heard.append(texts)
            continue

        def on(ev, texts=texts, n=n, label=label, todo=todo):
            if ev.get("event") == "clip" and 0 <= ev["index"] < len(todo):
                texts[todo[ev["index"]]] = ev.get("text") or ""
            elif ev.get("event") == "progress":
                progress((n + ev.get("fraction", 0)) / len(plan) * 0.95, f"hearing every line ({label})")
        # fast: Whisper large-v3, the tie-breaker, hears several lines per 30 s window; anime-whisper's timestamps
        # are unreliable, so it always hears one line per window
        run_worker(fw.python, fw.worker, {"mode": "clips", "audio": str(audio.path), "model": model, "language": "ja",
                                          "clips": [clips[k] for k in todo], "beam_size": 5, "pack": fast and n == 1,
                                          "no_repeat_ngram_size": ngram, "threads": threads}, on, cancel,
                   threads=threads)
        heard.append(texts)
    progress(0.96, "choosing the agreed version")
    with Project.open(project) as proj:
        with proj.edit("Consensus recognition") as g:
            for k, seg in enumerate(lines):
                try:
                    seg = proj.get_segment(seg.id)
                except Exception:
                    continue
                if seg.deleted or _protected(seg) or seg.text_ja != lines[k].text_ja:
                    continue  # changed while we listened
                if _reading(seg.text_ja) == _reading(heard[0][k]):
                    continue  # the first two agree
                options = [seg.text_ja, heard[0][k], heard[1][k]]
                best = medoid(options)
                if best == 0 or not options[best].strip() or options[best] == seg.text_ja:
                    continue
                before = seg.snapshot()
                cands = list(seg.formatting.get("candidates", []))
                cands += [{"text": t, "engine": e} for t, e in zip(options, res.recognisers)
                          if t and t != options[best] and all(c.get("text") != t for c in cands)]
                seg.text_ja = options[best]
                seg.formatting = dict(seg.formatting, candidates=cands)
                seg.flags = [f for f in seg.flags if f.get("code") != "consensus"] + [{
                    "code": "consensus", "heuristic": True,
                    "detail": f"{res.recognisers[best]} agreed best with the others; was {before['text_ja']!r}"}]
                seg.review_state = "flagged"
                _mark_derived_stale(seg)  # romaji and translations follow the new Japanese
                g.update(seg, before)
                res.changed += 1
                res.details.append({"at": round(float(seg.start), 2), "text": seg.text_ja, "was": before["text_ja"]})
    _mark_done(project)
    res.elapsed_s = round(time.monotonic() - t0, 1)
    progress(1.0, "done")
    return res
