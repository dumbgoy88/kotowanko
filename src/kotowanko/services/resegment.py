"""Rebuild editable lines from a run's immutable raw recognition.

Lets segmentation/timing settings change without re-running recognition.
Edited, approved, deferred or locked lines are kept; untouched machine lines
are replaced (undoable, one history group).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .. import segmentation
from ..asr import flags
from ..media.extract import ExtractedAudio
from ..project.store import Project, ProjectError, Segment, new_id
from ..timebase import TimeBase
from .transcribe import CLIP_VAD, GAP_OVERLAP, run_vad


@dataclass
class ResegmentResult:
    run_id: str
    replaced: int
    created: int
    kept_manual: int
    flagged: int

    def to_json(self) -> dict:
        return dict(self.__dict__)


def _audio_for(run) -> ExtractedAudio | None:
    a = json.loads(run["audio_json"] or "{}")
    p = Path(a.get("path", ""))
    if not p.is_file():
        return None
    return ExtractedAudio(path=p, sample_rate=int(a["sample_rate"]), origin=Fraction(a["origin"]),
                          num_samples=int(a["num_samples"]), stream_index=int(a["stream_index"]),
                          channel_mode=a.get("channel_mode", "mix"), cache_key=a.get("cache_key", ""))


def resegment(project_path: Path, run_id: str | None = None, split: bool = True, vad_clip: bool = True,
              seg_settings: dict | None = None) -> ResegmentResult:
    with Project.open(project_path) as proj:
        runs = [r for r in proj.runs() if r["status"] == "done"]
        if run_id:
            runs = [r for r in runs if r["id"] == run_id]
        if not runs:
            raise ProjectError("no finished recognition run to resegment")
        run = runs[-1]
        tb = TimeBase(run["tb_num"], run["tb_den"])
        audio = _audio_for(run)
        if audio is None:
            raise ProjectError("the run's extracted audio is no longer cached; re-run recognition for this range")
        sr = audio.sample_rate
        speech = None
        if vad_clip:
            speech = [(a / sr, b / sr) for a, b in run_vad(audio, CLIP_VAD)]
        st = segmentation.Settings(**(seg_settings or {}))
        replaced = created = kept = flagged = 0

        def to_ticks(t: float) -> int:
            sample = min(max(0, round(t * sr)), audio.num_samples)
            return tb.from_seconds_exact(audio.sample_to_seconds(sample))

        with proj.edit("Re-segment lines") as g:
            manual = []
            for old in proj.segments():
                if old.run_id != run["id"]:
                    continue
                if old.review_state in ("new", "flagged") and not old.locks and not any(
                        isinstance(t, dict) and t.get("state") in ("approved", "manual")
                        for t in old.translations.values()):
                    before = old.snapshot()
                    old.deleted = True
                    g.update(old, before)
                    replaced += 1
                else:
                    manual.append(old)
                    kept += 1
            taken: list[tuple[float, float]] = []
            for raw in proj.raw_segments(run["id"], every_pass=True):
                words = json.loads(raw["words_json"] or "[]")
                metrics = json.loads(raw["metrics_json"] or "{}")
                r_start = float(tb.to_seconds(raw["start_ticks"]) - audio.origin)
                r_end = float(tb.to_seconds(raw["end_ticks"]) - audio.origin)
                if split:
                    pieces = segmentation.segment(raw["text"], words, r_start, r_end, st)
                else:
                    pieces = [segmentation.Piece(r_start, r_end, raw["text"], 0, len(raw["text"]))]
                for pc in pieces:
                    s, e, has_speech = pc.start, pc.end, True
                    if speech is not None:
                        s, e, has_speech = segmentation.clip_to_speech(pc.start, pc.end, speech)
                    if metrics.get("pass") and sum(max(0.0, min(e, y) - max(s, x)) for x, y in taken) > GAP_OVERLAP * (e - s):
                        continue  # a later pass of Haas only fills gaps, as when the lines were first made
                    ps, pe = to_ticks(s), to_ticks(e)
                    if pe <= ps:
                        continue
                    taken.append((s, e))
                    s_sec, e_sec = tb.to_seconds(ps), tb.to_seconds(pe)
                    if any(m.start < e_sec and m.end > s_sec for m in manual):
                        continue  # a kept manual line already covers this span
                    pw = [w for w in words if w.get("start") is not None and pc.start - 1e-6 <= w["start"] < pc.end]
                    fl = flags.review_flags(pc.text, s, e, metrics, pw)
                    if not has_speech:
                        fl.append({"code": "no_speech", "heuristic": True,
                                   "detail": "voice detection found no speech here: possible hallucination"})
                    g.insert(Segment(id=new_id(), source_id=run["source_id"], stream_index=run["stream_index"],
                                     start_ticks=ps, end_ticks=pe, tb_num=tb.num, tb_den=tb.den,
                                     text_ja=pc.text.strip(), run_id=run["id"], raw_segment_id=raw["id"],
                                     flags=fl, review_state="flagged" if fl else "new", seq=created,
                                     formatting={"raw_span": [pc.char_start, pc.char_end]}))
                    created += 1
                    flagged += bool(fl)
        proj.set_meta("segmentation", {"split": split, "vad_clip": vad_clip, **(seg_settings or {})})
        return ResegmentResult(run["id"], replaced, created, kept, flagged)
