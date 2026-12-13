"""One action: media file in → verified subtitle files out.

recognise (CPU workers) → subtitle lines + speech timing → translate whole
sentences (GPU) → export SRT next to the media (player auto-load names) →
read back and verify.  Re-running on the same file reuses the project: lines
you corrected or approved are kept, and only missing/stale translations run.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..asr import presets
from ..project.store import Project
from . import export as export_svc
from . import transcribe as tsvc
from . import translate as trsvc

ProgressFn = Callable[[float, str], None]


@dataclass
class SubtitleJob:
    media: Path
    target: str = "en"
    languages: tuple[str, ...] = ("en",)  # what to export; any of en, ja, romaji, hiragana
    preset: str = presets.SUBTITLE_PRESET
    output_dir: Path | None = None
    overwrite: bool = False
    stream_index: int | None = None
    project: Path | None = None
    recognise: str = "if-needed"  # "if-needed" | "always"
    context_lines: int = 20
    names: str = "auto"  # series name glossary: auto | use | off


@dataclass
class SubtitleResult:
    media: Path
    project: Path
    files: list[dict] = field(default_factory=list)
    recognised: bool = False
    lines: int = 0
    translated: int = 0
    flagged_translation: int = 0
    timings: dict = field(default_factory=dict)
    backend: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        d = dict(self.__dict__)
        d["media"], d["project"] = str(self.media), str(self.project)
        return d


def subtitle_path(media: Path, language: str, output_dir: Path | None = None, fmt: str = "srt") -> Path:
    """``Episode 01.mkv`` → ``Episode 01.en.srt`` (auto-loaded by mpv, VLC, Plex, Jellyfin)."""
    return (output_dir or media.parent) / f"{media.stem}.{language}.{fmt}"


def _has_recognition(project: Path) -> bool:
    if not project.exists():
        return False
    with Project.open(project) as p:
        return any(r["status"] == "done" for r in p.runs()) and bool(p.segments())


def preflight(job: SubtitleJob) -> None:
    """Fail before minutes of work if a requested output cannot be produced."""
    if any(l in ("romaji", "hiragana", "katakana") for l in job.languages):
        from ..japanese import morph
        ok, why = morph.available()
        if not ok:
            raise RuntimeError(f"romaji/kana need the UniDic dictionary: {why} (kotowanko models get-unidic)")
    if any(l not in ("ja", "romaji", "hiragana", "katakana") for l in job.languages):
        from ..translate.runtime import runtime_root
        from ..translate.server import get_model
        m = get_model(None)
        if m.kind == "gguf":
            if not Path(m.gguf or "").is_file():
                raise RuntimeError(f"translation model weights missing: {m.gguf} (is the drive mounted?)")
            if not (runtime_root() / m.runtime / "llama-server").is_file():
                raise RuntimeError(f"llama.cpp runtime '{m.runtime}' not imported")


def recognise(job: SubtitleJob, progress: ProgressFn | None = None,
              cancel: threading.Event | None = None) -> dict | None:
    """Recognition step alone (skipped when the project already has it). Returns the backend or None.

    Batches run this for every episode first, so the series name glossary sees all episodes
    before the first one is translated.
    """
    progress = progress or (lambda f, s: None)
    media = Path(job.media).resolve()
    project = Path(job.project) if job.project else tsvc.default_project_path(media)
    if job.recognise != "always" and _has_recognition(project):
        return None
    r = tsvc.transcribe(tsvc.TranscribeRequest(media=media, project=project, preset=job.preset,
                                               stream_index=job.stream_index),
                        lambda f, s: progress(f, f"recognising: {s}"), cancel)
    return r.backend


def make_subtitles(job: SubtitleJob, progress: ProgressFn | None = None,
                   cancel: threading.Event | None = None,
                   session: trsvc.TranslationSession | None = None) -> SubtitleResult:
    progress = progress or (lambda f, s: None)
    media = Path(job.media).resolve()
    project = Path(job.project) if job.project else tsvc.default_project_path(media)
    res = SubtitleResult(media=media, project=project)
    dests = {lang: subtitle_path(media, lang, job.output_dir) for lang in job.languages}
    if not job.overwrite:
        existing = [str(d) for d in dests.values() if d.exists()]
        if existing:
            raise FileExistsError("subtitle file already exists (choose overwrite): " + ", ".join(existing))
    for d in dests.values():
        if d.resolve() == media:
            raise FileExistsError("refusing to overwrite the source media")
    preflight(job)
    t0 = time.monotonic()
    rb = recognise(job, lambda f, s: progress(0.70 * f, s), cancel)
    if rb is not None:
        res.recognised = True
        res.backend["recognition"] = rb
        res.timings["recognise_s"] = round(time.monotonic() - t0, 1)
    needs_translation = any(l not in ("ja", "romaji", "hiragana", "katakana") for l in job.languages)
    if needs_translation:
        t1 = time.monotonic()
        tr = trsvc.translate_project(trsvc.TranslateRequest(project=project, target=job.target,
                                                            context_lines=job.context_lines, names=job.names),
                                     lambda f, s: progress(0.70 + 0.27 * f, f"translating: {s}"), cancel,
                                     session)
        res.translated = tr.translated
        res.flagged_translation = len(tr.flagged)
        res.backend["translation"] = tr.backend
        res.timings["translate_s"] = round(time.monotonic() - t1, 1)
    progress(0.98, "writing subtitles")
    with Project.open(project) as p:
        sources = p.sources()
        sid = next((s["id"] for s in sources if Path(s["path"]) == media), sources[0]["id"] if sources else None)
        res.lines = len(p.segments(sid))
        for lang, dest in dests.items():
            out = export_svc.export(p, "srt", dest, lang, sid, overwrite=job.overwrite)
            res.files.append(out.to_json())
    res.timings["total_s"] = round(time.monotonic() - t0, 1)
    progress(1.0, "done")
    return res
