"""One action: media file in → verified subtitle files out.

recognise (CPU workers) → subtitle lines + speech timing → translate whole
sentences (GPU) → export SRT next to the media (player auto-load names) →
read back and verify.  Re-running on the same file reuses the project: lines
you corrected or approved are kept, and only missing/stale translations run.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

from ..asr import presets
from ..media.extract import Cancelled
from ..media.probe import MediaError
from ..project.store import Project, ProjectError
from . import export as export_svc
from . import glossary
from . import transcribe as tsvc
from . import translate as trsvc

ProgressFn = Callable[[float, str], None]


@dataclass
class SubtitleJob:
    media: Path
    target: str = "en"
    languages: tuple[str, ...] = ("en",)  # what to export; any of en, ja, romaji, hiragana
    preset: str = field(default_factory=presets.default_preset)
    output_dir: Path | None = None
    overwrite: bool = False
    stream_index: int | None = None
    project: Path | None = None
    recognise: str = "if-needed"  # "if-needed" | "always"
    retranslate: bool = False  # also lines that have a machine translation (never approved or hand-edited ones)
    context_lines: int = 20
    names: str = "auto"  # series name glossary: auto | use | off
    second_listen: bool = True  # catch missed speech and English after recognition
    # recheck the slower half of the lines with anime-whisper and Whisper large-v3 (services/consensus.py) when
    # that pack is installed: about a quarter of an hour an episode on the CPU, fewer misheard sounds
    consensus: bool = True
    theme_songs: bool = True  # opening/ending (audio shared with sibling episodes): ♪, not translated
    # polish the translation with a second-pass reviewer (services/review.py): "" off, "claude", "codex"
    # (both send lines to a hosted service: only ever set from an explicit user choice) or "local:<model id>"
    review: str = ""
    review_model: str | None = None


@dataclass
class SubtitleResult:
    media: Path
    project: Path
    files: list[dict] = field(default_factory=list)
    recognised: bool = False
    lines: int = 0
    translated: int = 0
    flagged_translation: int = 0
    polished: int = 0  # lines the reviewer changed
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


def preflight(job: SubtitleJob, model: str | None = None) -> None:
    """Fail before minutes of work if a requested output cannot be produced. ``model``: translator id."""
    if any(l in ("romaji", "hiragana", "katakana", "furigana") for l in job.languages):
        from ..japanese import morph
        ok, why = morph.available()
        if not ok:
            raise RuntimeError(f"romaji/kana need the UniDic dictionary: {why} (kotowanko models get-unidic)")
    if any(l not in ("ja", "romaji", "hiragana", "katakana", "furigana") for l in job.languages):
        from ..translate.runtime import runtime_root
        from ..translate.server import get_model
        m = get_model(model)
        if m.kind == "vote":
            from .vote import MIN_VOTERS, voters
            ready, missing = voters(m)
            if len(ready) < MIN_VOTERS:
                raise RuntimeError(f"{m.label or m.id} needs at least {MIN_VOTERS} translators, {len(ready)} are "
                                   "ready. " + "; ".join(missing))
        if m.kind == "gguf":
            if not Path(m.gguf or "").is_file():
                raise RuntimeError(f"translation model weights missing: {m.gguf} (is the drive mounted?)")
            if not (runtime_root() / m.runtime / "llama-server").is_file():
                raise RuntimeError(f"llama.cpp runtime '{m.runtime}' not imported")


def _project_path(job: SubtitleJob) -> Path:
    return Path(job.project) if job.project else tsvc.default_project_path(Path(job.media).resolve())


def series_of(job: SubtitleJob) -> str:
    project = _project_path(job)
    if project.exists():
        with Project.open(project) as p:
            s = glossary.series_of_project(p)
            if s:
                return s
    return glossary.series_from_filename(Path(job.media))


def _takes_names(preset: str) -> bool:
    """Speech presets whose engine takes names as guarded hints (Whisper would write them where nobody said them)."""
    try:
        return not presets.is_song(preset) and presets.get(preset).engine in ("reazonspeech-k2", "haas")
    except KeyError:
        return False


def _uses_hotwords(job: SubtitleJob) -> bool:
    return job.names != "off" and _takes_names(job.preset)


def series_hotwords(job: SubtitleJob) -> list[str]:
    return name_hints(series_of(job), job.preset) if _uses_hotwords(job) else []


def with_name_hints(typed: str | None, series: str, preset: str) -> str | None:
    """Hints for one recognition (editor, `kotowanko transcribe`): what you typed, then the series' names."""
    return " ".join(dict.fromkeys([*tsvc.split_hotwords(typed), *name_hints(series, preset)])) or None


def series_to_ask(jobs: list[SubtitleJob]) -> list[str]:
    """Series about to be recognised whose cast was never looked up or declined (cast_lookup.should_ask)."""
    from . import cast_lookup
    out: dict[str, None] = {}
    for job in jobs:
        if job.names == "off" or presets.is_song(job.preset):
            continue
        try:
            series = series_of(job)
            if series not in out and cast_lookup.should_ask(series) and (
                    job.recognise == "always" or not _has_recognition(_project_path(job))):
                out[series] = None
        except (OSError, sqlite3.Error, ProjectError):  # an unreadable file or project: the run itself reports it
            continue
    return list(out)


def name_hints(series: str, preset: str) -> list[str]:
    """Enabled series names worth biasing recognition towards (2+ characters, written in Japanese)."""
    if not _takes_names(preset):
        return []
    g = glossary.load(series)
    # biasing recognition is riskier than a translation hint: yours, the looked-up cast, or a name heard with
    # high confidence in 2+ distinct episodes. Misheard names (黒金くん for Kurogane) were "high" and became
    # hotwords from a single episode; only 41% of high automatic entries were right (eight episodes, judged).
    return sorted({e.source for e in g.enabled()
                   if len(e.source) >= 2 and not e.source.isascii() and e.kind in ("person", "other")
                   and not e.alias_of
                   and (e.origin == "user" or (e.origin == "online" and e.role in ("MAIN", "SUPPORTING"))
                        or (e.origin == "auto" and e.confidence == "high" and e.episodes >= 2))})


def _last_hotwords(project: Path) -> set[str]:
    with Project.open(project) as p:
        runs = [r for r in p.runs() if r["status"] == "done"]
    if not runs:
        return set()
    settings = json.loads(runs[-1]["settings_json"] or "{}")
    return set(tsvc.split_hotwords(settings.get("hotwords")))


def _has_user_work(project: Path) -> bool:
    """Any line you edited, approved, locked or translated by hand (never re-recognised automatically)."""
    with Project.open(project) as p:
        for s in p.segments():
            if s.review_state not in ("new", "flagged") or s.locks:
                return True
            if any(isinstance(t, dict) and t.get("state") in ("approved", "manual") for t in s.translations.values()):
                return True
    return False


def recognise(job: SubtitleJob, progress: ProgressFn | None = None,
              cancel: threading.Event | None = None, hotwords: list[str] | None = None) -> dict | None:
    """Recognition step alone (skipped when the project already has it). Returns the backend or None.

    Batches run this for every episode first, so the series name glossary sees all episodes
    before the first one is translated. Known series names are passed as hotwords.
    """
    progress = progress or (lambda f, s: None)
    media = Path(job.media).resolve()
    project = _project_path(job)
    if job.recognise != "always" and _has_recognition(project):
        return None
    hw = hotwords if hotwords is not None else series_hotwords(job)
    r = tsvc.transcribe(tsvc.TranscribeRequest(media=media, project=project, preset=job.preset,
                                               stream_index=job.stream_index, hotwords=" ".join(hw) or None),
                        lambda f, s: progress(f, f"recognising: {s}"), cancel)
    return r.backend


def refine_names(job: SubtitleJob, progress: ProgressFn | None = None,
                 cancel: threading.Event | None = None) -> bool:
    """Recognise again when the series glossary now knows names this episode was not recognised with.

    Lines you edited or approved are kept (see transcribe). Returns True when it re-recognised.
    """
    if job.names != "auto" or not _uses_hotwords(job):
        return False
    project = _project_path(job)
    if not _has_recognition(project) or _has_user_work(project):
        return False
    glossary.build(series_of(job), [project])
    hw = series_hotwords(job)
    if not hw or set(hw) <= _last_hotwords(project):
        return False
    recognise(replace(job, recognise="always"), lambda f, s: (progress or (lambda *a: None))(f, s + " (with series names)"),
              cancel, hotwords=hw)
    return True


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
    preflight(job, session.model.id if session else None)
    t0 = time.monotonic()
    rb = recognise(job, lambda f, s: progress(0.45 * f, s), cancel)
    if rb is not None:
        res.recognised = True
        res.backend["recognition"] = rb
    needs_translation = any(l not in ("ja", "romaji", "hiragana", "katakana", "furigana") for l in job.languages)
    if needs_translation and refine_names(job, lambda f, s: progress(0.45 + 0.25 * f, s), cancel):
        res.recognised = True
        res.timings["names_rerecognised"] = True
    if res.recognised:
        res.timings["recognise_s"] = round(time.monotonic() - t0, 1)
    if job.second_listen:
        from . import second_listen
        project = _project_path(job)
        if project.exists() and second_listen.pending(project):
            t2 = time.monotonic()
            sl = second_listen.run(project, progress=lambda f, s: progress(0.66 + 0.04 * f,
                                                                          f"second listen: {s}"), cancel=cancel)
            res.timings["second_listen_s"] = round(time.monotonic() - t2, 1)
            res.backend["second_listen"] = {k: getattr(sl, k) for k in ("added", "replaced", "english", "skipped_noise",
                                                                        "sweep_added")}
    if job.consensus:
        from . import consensus
        project = _project_path(job)
        ok, why = consensus.available()
        if not ok:
            res.backend["consensus"] = {"skipped": why}
        elif project.exists() and consensus.pending(project):
            t3 = time.monotonic()
            try:
                cr = consensus.run(project, progress=lambda f, s: progress(0.68 + 0.02 * f, f"recheck: {s}"),
                                   cancel=cancel)
                res.backend["consensus"] = {"lines": cr.lines, "changed": cr.changed,
                                            "skipped_agreed": cr.skipped_agreed}
            except Cancelled:
                raise
            except Exception as exc:  # an optional recheck never costs the subtitles (lines stay as heard)
                res.backend["consensus"] = {"error": str(exc)[:200]}
            res.timings["consensus_s"] = round(time.monotonic() - t3, 1)
    if job.second_listen or job.consensus:  # both write whole lines, some far too long for one subtitle
        from . import line_cuts
        project = _project_path(job)
        if project.exists() and line_cuts.pending(project):
            try:
                lc = line_cuts.run(project, progress=lambda f, s: progress(0.70, s), cancel=cancel)
                res.backend["line_cuts"] = {"cut": lc.cut, "into": lc.lines}
            except Cancelled:
                raise
            except Exception as exc:  # long lines are still subtitles
                res.backend["line_cuts"] = {"error": str(exc)[:200]}
    if needs_translation and job.theme_songs:
        from . import theme_songs
        t4 = time.monotonic()
        progress(0.70, "finding the opening and ending")
        try:
            th = theme_songs.mark(_project_path(job), media)
            res.backend["theme_songs"] = {"spans": th.spans, "lines": th.marked, "compared": len(th.compared),
                                          **({"skipped": th.reason} if th.reason else {})}
        except (OSError, subprocess.CalledProcessError, MediaError) as exc:  # subtitles still work without it
            res.backend["theme_songs"] = {"error": str(exc)[:200]}
        res.timings["theme_songs_s"] = round(time.monotonic() - t4, 1)
    if needs_translation:
        from . import wordplay
        if wordplay.available()[0]:  # dictionary only, about a second: notes for you and the review pass
            try:
                res.backend["wordplay"] = len(wordplay.mark(project).notes)
            except Exception as exc:  # a note is never worth failing the subtitles for
                res.backend["wordplay"] = {"error": str(exc)[:200]}
    if needs_translation:
        t1 = time.monotonic()
        tr = trsvc.translate_project(trsvc.TranslateRequest(project=project, target=job.target,
                                                            context_lines=job.context_lines, names=job.names,
                                                            force=job.retranslate),
                                     lambda f, s: progress(0.70 + 0.27 * f, f"translating: {s}"), cancel,
                                     session)
        res.translated = tr.translated
        res.flagged_translation = len(tr.flagged)
        res.backend["translation"] = tr.backend
        res.timings["translate_s"] = round(time.monotonic() - t1, 1)
        if job.review and job.target == "en":
            from . import review as rv
            t3 = time.monotonic()
            if job.review.startswith("local:") and session is not None:
                session.close()  # one model on the GPU at a time; reloads for the next episode
            try:
                rr = rv.review_project(rv.ReviewRequest(project=project, reviewer=job.review, model=job.review_model,
                                                        target=job.target),
                                       lambda f, s: progress(0.97 + 0.01 * f, f"polishing: {s}"), cancel)
                res.polished = rr.changed
                res.backend["review"] = {"reviewer": rr.reviewer, "changed": rr.changed, "misheard": rr.misheard,
                                         "reviewed": rr.reviewed}
            except rv.ReviewError as exc:  # the draft subtitles are still good: export them, report the error
                res.backend["review"] = {"reviewer": job.review, "error": str(exc)}
            res.timings["review_s"] = round(time.monotonic() - t3, 1)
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
