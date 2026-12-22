"""Speaker diarization for a project (who speaks when), as speaker labels on lines.

Heuristic: on Trillion Game ep01, against the speaker names in the official English track,
threshold 0.9 gave 79% purity (lines in a cluster share one real speaker) and 74% consistency
(lines of one speaker land in one cluster). Labels are hints for review and for the translator,
not facts. A speaker you set yourself is never replaced.
"""

from __future__ import annotations

import json

import threading
import time
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable

from ..asr import engines
from ..asr.runner import run_worker
from ..media.extract import extract_audio
from ..media.probe import probe
from ..project.store import Project, ProjectError
from . import speech_models

ProgressFn = Callable[[float, str], None]
DEFAULT_THRESHOLD = 0.9
WORKER = Path(__file__).resolve().parent.parent / "workers" / "sherpa_tools_worker.py"


@dataclass
class DiarizeResult:
    project: Path
    speakers: int
    labelled: int
    kept_manual: int
    elapsed_s: float

    def to_json(self) -> dict:
        d = dict(self.__dict__)
        d["project"] = str(self.project)
        return d


def tools_python() -> str:
    eng = engines.engine("reazonspeech-k2")
    if not eng.available:
        raise RuntimeError(f"the speech tools need the ReazonSpeech environment (sherpa-onnx): {eng.reason}")
    return eng.python


def source_audio(proj: Project, source_id: str | None = None, progress: ProgressFn | None = None,
                 cancel: threading.Event | None = None):
    """16 kHz mono audio of the project's source (cached), using the stream its recognition used."""
    sources = proj.sources()
    if not sources:
        raise ProjectError("this project has no media")
    src = proj.source(source_id) if source_id else sources[0]
    info = probe(Path(src["path"]))
    runs = [r for r in proj.runs() if r["status"] == "done" and r["source_id"] == src["id"]]
    stream = info.stream(runs[-1]["stream_index"]) if runs else info.default_audio()
    # the channel it heard too (the centre of 5.1 audio)
    channel = (json.loads(runs[-1]["audio_json"] or "{}").get("channel_mode") if runs else None) or "mix"
    return src, extract_audio(info, stream, Fraction(0), None, channel_mode=channel, progress=progress, cancel=cancel)


def assign(segments: list[tuple[float, float]], clusters: list[tuple[float, float, int]]) -> list[int | None]:
    """Cluster with the most overlap for each segment (None when nothing overlaps)."""
    out = []
    for a, b in segments:
        ov: Counter = Counter()
        for s, e, k in clusters:
            o = min(b, e) - max(a, s)
            if o > 0:
                ov[k] += o
        out.append(ov.most_common(1)[0][0] if ov else None)
    return out


def diarize_project(project: Path, threshold: float = DEFAULT_THRESHOLD, num_speakers: int | None = None,
                    source_id: str | None = None, progress: ProgressFn | None = None,
                    cancel: threading.Event | None = None) -> DiarizeResult:
    progress = progress or (lambda f, s: None)
    t0 = time.monotonic()
    models = speech_models.model_paths("diarization")
    with Project.open(project) as proj:
        src, audio = source_audio(proj, source_id, lambda f, s: progress(0.1 * f, s), cancel)
        done = run_worker(tools_python(), str(WORKER), {
            "mode": "diarize", "audio": str(audio.path), "segmentation": str(models["segmentation"]),
            "embedding": str(models["embedding"]), "threshold": float(threshold),
            "num_speakers": int(num_speakers or -1)},
            lambda ev: ev.get("event") == "progress" and progress(0.1 + 0.85 * ev["fraction"], ev["stage"]), cancel)
        origin = float(audio.origin)
        clusters = [(s + origin, e + origin, k) for s, e, k in done["segments"]]
        segs = proj.segments(src["id"])
        picks = assign([(float(s.start), float(s.end)) for s in segs], clusters)
        order: dict[int, int] = {}
        for k in picks:  # number speakers by first appearance
            if k is not None and k not in order:
                order[k] = len(order) + 1
        labelled = kept = 0
        with proj.edit("Label speakers") as g:
            for seg, k in zip(segs, picks):
                if seg.speaker and not seg.formatting.get("speaker_auto"):
                    kept += 1
                    continue
                label = f"Speaker {order[k]}" if k is not None else None
                if label == seg.speaker:
                    continue
                before = seg.snapshot()
                seg.speaker = label
                seg.formatting = dict(seg.formatting, speaker_auto=True)
                g.update(seg, before)
                labelled += 1
    progress(1.0, "done")
    return DiarizeResult(Path(project), len(order), labelled, kept, round(time.monotonic() - t0, 1))
