"""Transcription service shared by the GUI and the CLI."""

from __future__ import annotations

import json
import re
import os
import threading
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable

from .. import paths, segmentation
from ..asr import engines, flags, presets
from ..asr.runner import run_worker
from ..media.extract import Cancelled, ExtractedAudio, extract_audio
from ..media.probe import MediaError, MediaInfo, fingerprint, probe
from ..project.store import Project, Segment, new_id
from ..timebase import ASR_SAMPLE_RATE, TimeBase, segment_timebase
from . import heard_names

ProgressFn = Callable[[float, str], None]
# Silero VAD settings used to snap subtitle start/end to actual speech
CLIP_VAD = {"threshold": 0.35, "min_silence_duration_ms": 250, "speech_pad_ms": 150}


@dataclass
class TranscribeRequest:
    media: Path
    project: Path | None = None
    stream_index: int | None = None
    start: Fraction = Fraction(0)
    end: Fraction | None = None
    preset: str = field(default_factory=presets.default_preset)
    model: str | None = None
    language: str | None = None  # default: the preset's
    channel_mode: str = "auto"  # media/extract.resolve_channel_mode: the centre channel of 5.1 audio
    initial_prompt: str | None = None
    hotwords: str | None = None
    threads: int | None = None
    subtitle_split: bool = True
    vad_clip: bool = True
    candidate_only: bool = False  # store raw evidence only; never create or replace lines
    # A re-run that hears far fewer lines than the ones it would replace (a speech preset on a song, a wrong
    # audio track) keeps the current lines unless this is set; the result says so (``held_back``).
    allow_fewer: bool = False
    # services/variants.py: voice-band, denoise-gtcrn, denoise-dpdfnet, vocals; "plain" = none, even where the
    # preset would separate the voices first (prefer_vocals)
    audio_variant: str | None = None
    settings: dict | None = None  # over the preset's own, for this run only


@dataclass
class TranscribeResult:
    project: Path
    source_id: str
    run_id: str
    stream_index: int
    segments: int
    flagged: int
    backend: dict
    timings: dict
    replaced: int = 0
    kept_manual: int = 0
    warnings: list[str] = field(default_factory=list)
    held_back: dict | None = None  # {"new": n, "current": m}: the new run was kept as evidence only

    def to_json(self) -> dict:
        d = dict(self.__dict__)
        d["project"] = str(self.project)
        return d


def default_project_path(media: Path) -> Path:
    return paths.projects_dir() / f"{media.stem}.koto"


def probe_json(info: MediaInfo) -> dict:
    return {"format": info.raw.get("format", {}), "streams": info.raw.get("streams", []),
            "chapters": info.raw.get("chapters", [])}


def open_or_create_project(path: Path, title: str | None = None) -> Project:
    if path.exists():
        return Project.open(path)
    return Project.create(path, title)


def _cpu_threads(req_threads: int | None) -> int:
    if req_threads:
        return req_threads
    cfg = paths.load_config().get("cpu_threads") or 0
    if cfg:
        return int(cfg)
    n = os.cpu_count() or 4
    return max(1, n // 2)  # physical cores on SMT machines; leaves the desktop responsive


def transcribe(req: TranscribeRequest, progress: ProgressFn | None = None,
               cancel: threading.Event | None = None) -> TranscribeResult:
    progress = progress or (lambda f, s: None)
    t_start = time.monotonic()
    preset = presets.get(req.preset)
    if not preset.available:
        raise RuntimeError(f"preset {preset.label} is not implemented yet: {preset.missing}")
    own = {**preset.settings, **(req.settings or {})}
    cfg = paths.load_config()
    model_id = req.model or preset.model
    model = engines.find_model(model_id, cfg)
    eng = engines.engine(model.engine, cfg)
    if not eng.available:
        raise RuntimeError(f"engine {eng.label} unavailable: {eng.reason}")

    media = Path(req.media).resolve()
    info = probe(media)
    stream = info.stream(req.stream_index) if req.stream_index is not None else info.default_audio()
    if stream.kind != "audio":
        raise MediaError(f"stream #{stream.index} is not audio")
    stb = stream.time_base
    seg_tb = segment_timebase(stb, ASR_SAMPLE_RATE)
    # quantise the requested range to the stream's own ticks (user input precision)
    start_ticks = stb.from_seconds_round(req.start)
    start = stb.to_seconds(start_ticks)
    end_ticks = stb.from_seconds_round(req.end) if req.end is not None else None
    end = stb.to_seconds(end_ticks) if end_ticks is not None else None

    progress(0.0, "extracting audio")
    from ..media.extract import resolve_channel_mode
    channel_mode = resolve_channel_mode(req.channel_mode, stream)
    variant = req.audio_variant or own.get("audio_variant")
    music_removed = False
    if variant is None and own.get("prefer_vocals"):
        from . import speech_models
        # Spleeter only (~1 min an episode): RoFormer, if chosen for lyrics, takes ~9 min
        music_removed = speech_models.installed("separation")  # without the pack: plain audio, as before
        variant = "vocals" if music_removed else None
    if variant == "plain":
        variant = None
    if variant:
        from .variants import extract_variant, separator
        audio = extract_variant(info, stream, start, end, variant, channel_mode=channel_mode,
                                progress=lambda f, s: progress(0.05 * f, s), cancel=cancel,
                                separator_kind="spleeter" if music_removed
                                else separator(own.get("separator")))
        plain = extract_audio(info, stream, start, end, channel_mode=channel_mode, cancel=cancel) \
            if music_removed and own.get("hear") == "mix" else None
    else:
        plain = None
        audio = extract_audio(info, stream, start, end, channel_mode=channel_mode,
                              progress=lambda f, s: progress(0.05 * f, s), cancel=cancel)
    timings = {"extract_s": round(time.monotonic() - t_start, 2)}

    project_path = Path(req.project) if req.project else default_project_path(media)
    proj = open_or_create_project(project_path, media.stem)
    try:
        with proj.tx():
            source_id = proj.add_source(media, fingerprint(media), probe_json(info))
        settings = dict(own)
        vocals_vad = settings.pop("vocals_vad_parameters", None)
        settings.pop("prefer_vocals", None)
        if music_removed:
            settings["audio_variant"] = "vocals"
            settings["vad_parameters"] = vocals_vad or settings.get("vad_parameters", {})
        settings["language"] = req.language or settings.get("language") or "ja"
        if req.candidate_only:  # second listen, the recheck and diagnose must not take it for the recognition
            settings["candidate_only"] = True
        if req.candidate_only and settings.get("passes"):
            settings["passes"] = settings["passes"][:1]  # one hearing to compare; later passes only fill gaps
        if req.initial_prompt:
            settings["initial_prompt"] = req.initial_prompt
        if req.hotwords:
            settings["hotwords"] = req.hotwords
        if req.audio_variant and req.audio_variant != "plain":
            settings["audio_variant"] = req.audio_variant  # the preset's own variant is already in settings
        elif req.audio_variant == "plain":
            settings.pop("audio_variant", None)
        settings["subtitle_split"] = req.subtitle_split
        settings["vad_clip"] = req.vad_clip and settings.get("vad_clip", True)
        run_id = proj.start_run(
            source_id=source_id, stream_index=stream.index,
            range_start_ticks=seg_tb.from_seconds_exact(start),
            range_end_ticks=seg_tb.from_seconds_exact(audio.origin + audio.duration),
            tb=seg_tb, engine=eng.id, model=model.id, preset=preset.id,
            settings=settings, audio=audio.to_json())

        threads = _cpu_threads(req.threads)
        raw_events: list[dict] = []
        backend: dict = {}

        def on_event(ev: dict) -> None:
            kind = ev.get("event")
            if kind == "progress":
                progress(0.10 + 0.88 * float(ev.get("fraction", 0)), ev.get("stage", "recognising"))
            elif kind == "segment":
                if ev["text"]:
                    raw_events.append(ev)
            elif kind == "info" and "backend" in ev:
                backend.update(ev["backend"])

        try:
            request = _build_request(eng.id, model, audio, settings, threads, cfg, cancel, progress, plain)
            t_asr = time.monotonic()
            done = run_worker(eng.python, eng.worker, request, on_event, cancel, threads=threads)
            timings["asr_s"] = round(time.monotonic() - t_asr, 2)
        except Cancelled:
            proj.finish_run(run_id, "cancelled")
            raise
        except Exception as exc:
            proj.finish_run(run_id, "failed", backend, error=str(exc)[:2000])
            raise

        backend.update(done.get("backend") or {})
        if eng.id == "haas" and request["hotwords"]:
            backend["names_put"] = heard_names.put_names(raw_events, request["hotwords"])
        backend["usage"] = done.get("usage")
        backend["rtf"] = done.get("rtf")
        backend["threads"] = threads
        speech_spans = None
        if settings.get("vad_clip", True) and not req.candidate_only:
            progress(0.985, "checking speech timing")
            try:
                speech_spans = run_vad(audio, CLIP_VAD, cfg, cancel, threads)
            except Cancelled:
                raise
            except Exception as exc:  # timing refinement is optional; recognition result stands
                backend["vad_clip_error"] = str(exc)[:300]
        result = _store_results(proj, run_id, source_id, stream.index, seg_tb, audio, raw_events,
                                settings, start, audio.origin + audio.duration, speech_spans,
                                store_segments=not req.candidate_only, allow_fewer=req.allow_fewer,
                                backend_engine=eng.id)
        proj.finish_run(run_id, "done", backend, model_version=done.get("model_version"))
        proj.checkpoint()
        progress(1.0, "done")
        timings["total_s"] = round(time.monotonic() - t_start, 2)
        return TranscribeResult(project=project_path, source_id=source_id, run_id=run_id,
                                stream_index=stream.index, segments=result[0], flagged=result[1],
                                backend=backend, timings=timings, replaced=result[2],
                                kept_manual=result[3], held_back=result[4])
    finally:
        proj.close()


HOTWORDS_SCORE = 1.5  # sherpa-onnx default; 2.5 already changed unrelated spelling in tests (ねェ→ねえ)


def split_hotwords(value) -> list[str]:
    """Hotwords as a list: accepts a list or a string separated by spaces, commas, slashes or newlines."""
    if not value:
        return []
    items = value if isinstance(value, (list, tuple)) else re.split(r"[\s,/、]+", str(value))
    out = []
    for w in items:
        w = str(w).strip()
        if w and w not in out:
            out.append(w)
    return out


def _build_request(engine_id: str, model: engines.ModelEntry, audio: ExtractedAudio, settings: dict,
                   threads: int, cfg: dict, cancel, progress, plain: ExtractedAudio | None = None) -> dict:
    """``plain``: the audio to hear where that is not the audio speech was found in (same start and rate)."""
    if engine_id == "faster-whisper":
        req = {k: v for k, v in settings.items()
               if k not in {"flag_review", "subtitle_split", "vad_clip", "segmentation", "candidate_only",
                            "loud_regions"}}
        if settings.get("loud_regions") and settings.get("audio_variant") == "vocals":
            spans = loud_regions(audio, **settings["loud_regions"])
            if spans:
                req.update(vad=False, clip_timestamps=[t for span in spans for t in span])
        req.update({"mode": "transcribe", "audio": str(audio.path), "model": model.path, "threads": threads})
        return req
    if engine_id == "reazonspeech-k2":
        spans = run_vad(audio, settings.get("vad_parameters", {}), cfg, cancel, threads)
        progress(0.10, "speech regions found")
        return {"audio": str(audio.path), "model": model.files, "threads": threads, "spans": spans,
                "decoding_method": settings.get("decoding_method", "modified_beam_search"),
                "max_active_paths": settings.get("max_active_paths", 8),
                "hotwords": split_hotwords(settings.get("hotwords")),
                "hotwords_score": float(settings.get("hotwords_score", HOTWORDS_SCORE))}
    if engine_id == "haas":
        # no voice detector: Haas stays silent where nobody speaks, and every detector hid speech from it
        return {"audio": str((plain or audio).path), "model": model.path,
                "runtime": model.files.get("runtime"), "threads": threads,
                "passes": settings.get("passes"), "silence_cost": settings.get("silence_cost"),
                "hotwords": split_hotwords(settings.get("hotwords")), "hint_strength": heard_names.STRENGTH}
    raise RuntimeError(f"no request builder for {engine_id}")


def loud_regions(audio: ExtractedAudio | Path, below: float = 30, gap: float = 3.0,
                 pad: float = 0.3) -> list[tuple[float, float]]:
    """Where separated vocals are louder than ``below`` dB under their loud parts (seconds), joined over pauses up to
    ``gap``. For singing: a voice detector is made for speech and passes over whole verses."""
    import wave

    import numpy as np
    with wave.open(str(getattr(audio, "path", audio)), "rb") as w:
        rate, pcm = w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), np.int16)
    step = rate // 50
    if len(pcm) < step:
        return []
    frames = pcm[:len(pcm) // step * step].reshape(-1, step).astype(np.float32) / 32768
    level = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-6)
    out: list[list[float]] = []
    for i in np.flatnonzero(level > max(float(np.percentile(level, 95)) - below, -60.0)):
        t = float(i) / 50
        if out and t - out[-1][1] <= gap:
            out[-1][1] = t + 0.02
        else:
            out.append([t, t + 0.02])
    end = len(pcm) / rate
    return [(round(max(0.0, a - pad), 2), round(min(end, b + pad), 2)) for a, b in out if b - a > 0.2]


def run_vad(audio: ExtractedAudio, vad_parameters: dict, cfg: dict | None = None,
            cancel: threading.Event | None = None, threads: int | None = None) -> list[list[int]]:
    """Speech spans in samples, cached: Silero VAD (bundled with faster-whisper), or TEN VAD (optional pack, run
    by sherpa-onnx) when ``vad_parameters["detector"] == "ten"``; Silero's parameter names are used for both."""
    key = json.dumps(vad_parameters, sort_keys=True)
    import hashlib
    cache = audio.path.with_suffix(f".vad-{hashlib.sha256(key.encode()).hexdigest()[:10]}.json")
    if cache.is_file():
        data = json.loads(cache.read_text())
        if data.get("key") == key:
            return data["spans"]
    if vad_parameters.get("detector") == "ten":
        spans = _ten_vad(audio, vad_parameters, cancel)
        cache.write_text(json.dumps({"key": key, "spans": spans}))
        return spans
    fw = engines.engine("faster-whisper", cfg)
    if not fw.available:
        raise RuntimeError("Silero VAD needs the faster-whisper worker environment")
    spans: list = []

    def on_event(ev):
        if ev.get("event") == "vad":
            spans.extend(ev["spans"])

    run_worker(fw.python, fw.worker, {"mode": "vad", "audio": str(audio.path),
                                      "vad_parameters": vad_parameters}, on_event, cancel, threads=threads)
    cache.write_text(json.dumps({"key": key, "spans": spans}))
    return spans


def _ten_vad(audio: ExtractedAudio, p: dict, cancel=None) -> list[list[int]]:
    from . import speech_models
    from .diarize import WORKER, tools_python
    spans: list = []

    def on_event(ev):
        if ev.get("event") == "vad":
            spans.extend(ev["spans"])
    run_worker(tools_python(), str(WORKER), {
        "mode": "ten_vad", "audio": str(audio.path), "model": str(speech_models.model_paths("ten-vad")["model"]),
        "threshold": p.get("threshold", 0.5), "min_silence_ms": p.get("min_silence_duration_ms", 400),
        "min_speech_ms": p.get("min_speech_duration_ms", 250), "speech_pad_ms": p.get("speech_pad_ms", 200),
        "max_speech_s": p.get("max_speech_duration_s", 20)}, on_event, cancel, threads=1)
    return spans


GAP_OVERLAP = 0.2  # a line of a later pass is kept if at most this share of it lies under earlier lines
HOLD_MIN_LINES = 6  # below this, any re-run may replace (short clips legitimately change a lot)
HOLD_RATIO = 0.4  # a re-run hearing under 40 % as many lines as it would replace is held back


def _store_results(proj: Project, run_id: str, source_id: str, stream_index: int, seg_tb: TimeBase,
                   audio: ExtractedAudio, raw_events: list[dict], settings: dict,
                   range_start: Fraction, range_end: Fraction,
                   speech_spans: list | None = None, store_segments: bool = True,
                   allow_fewer: bool = True, backend_engine: str = "") -> tuple[int, int, int, int, dict | None]:
    from . import lyrics
    sr = audio.sample_rate
    max_sample = audio.num_samples

    def to_ticks(t: float) -> int:
        sample = min(max(0, round(t * sr)), max_sample)
        return seg_tb.from_seconds_exact(audio.sample_to_seconds(sample))

    seg_settings = segmentation.Settings(**(settings.get("segmentation") or {}))
    speech = None
    if speech_spans is not None:
        speech = [(a / sr, b / sr) for a, b in speech_spans]
    n = flagged = replaced = kept = 0
    held = None
    split = settings.get("subtitle_split", True)
    language = settings.get("language") or "ja"

    def pieces_of(ev):
        if split:
            return segmentation.segment(ev.get("text") or "", ev.get("words") or [],
                                        float(ev["start"]), float(ev["end"]), seg_settings)
        text = (ev.get("text") or "").strip()
        return [segmentation.Piece(float(ev["start"]), float(ev["end"]), text, 0, len(text))]
    if store_segments and not allow_fewer:
        lo, hi = range_start, range_end
        current = sum(1 for o in proj.segments(source_id) if o.stream_index == stream_index and o.end > lo
                      and o.start < hi and o.text_ja.strip() and o.review_state in ("new", "flagged") and not o.locks)
        new = sum(1 for ev in raw_events if not ev.get("pass") for pc in pieces_of(ev) if pc.text.strip())
        if current >= HOLD_MIN_LINES and new < HOLD_RATIO * current:
            held, store_segments = {"new": new, "current": current}, False
    with proj.edit("Recognition run") as g:
        # replace untouched machine segments in the range; keep edited/approved ones
        lo, hi = range_start, range_end
        manual = []
        for old in (proj.segments(source_id) if store_segments else []):
            if old.stream_index != stream_index or old.end <= lo or old.start >= hi:
                continue
            if old.review_state in ("new", "flagged") and not old.locks:
                before = old.snapshot()
                old.deleted = True
                g.update(old, before)
                replaced += 1
            else:
                manual.append(old)
                kept += 1
        taken: list[tuple[float, float]] = []  # lines stored so far, for passes that only fill the gaps
        for seq, ev in enumerate(raw_events):
            s_ticks = to_ticks(ev["start"])
            e_ticks = to_ticks(ev["end"])
            if e_ticks <= s_ticks:  # keep >= 1 sample, never past the extracted audio
                one = seg_tb.from_seconds_exact(Fraction(1, sr))
                end_limit = to_ticks(max_sample / sr)
                if s_ticks + one <= end_limit:
                    e_ticks = s_ticks + one
                else:
                    s_ticks, e_ticks = end_limit - one, end_limit
            words = []
            for w in ev.get("words") or []:
                wd = dict(w)
                wd["start_ticks"] = to_ticks(w["start"]) if w.get("start") is not None else None
                wd["end_ticks"] = to_ticks(w["end"]) if w.get("end") is not None else None
                words.append(wd)
            metrics = {k: ev.get(k) for k in ("avg_logprob", "no_speech_prob", "compression_ratio",
                                              "temperature", "tokens")}
            if ev.get("pass"):
                metrics["pass"] = ev["pass"]
            text = (ev.get("text") or "").strip()
            raw_id = proj.add_raw_segment(run_id, seq, s_ticks, e_ticks, seg_tb, text, words, metrics)
            if not store_segments:
                n += 1
                continue
            for pc in pieces_of(ev):
                p_start, p_end, has_speech = pc.start, pc.end, True
                if speech is not None:
                    p_start, p_end, has_speech = segmentation.clip_to_speech(pc.start, pc.end, speech)
                if ev.get("pass"):
                    if sum(max(0.0, min(p_end, b) - max(p_start, a)) for a, b in taken) > GAP_OVERLAP * (p_end - p_start):
                        continue  # an earlier pass heard this stretch
                    if len(lyrics._reading(pc.text)) < (1 if has_speech else 2):
                        continue  # a single sound where no voice was detected: a beep, a squeak
                ps, pe = to_ticks(p_start), to_ticks(p_end)
                if pe <= ps:
                    pe = min(ps + seg_tb.from_seconds_exact(Fraction(1, sr)), to_ticks(max_sample / sr))
                    if pe <= ps:
                        continue
                pwords = [w for w in (ev.get("words") or [])
                          if w.get("start") is not None and pc.start - 1e-6 <= float(w["start"]) < pc.end]
                fl = flags.review_flags(pc.text, p_start, p_end, metrics, pwords, language)
                # Haas's first pass: 90% of its lines without detected speech were right, so the mark meant nothing
                if not has_speech and (backend_engine != "haas" or ev.get("pass")):
                    fl.append({"code": "no_speech", "heuristic": True,
                               "detail": "voice detection found no speech here: possible hallucination"})
                if ev.get("pass"):
                    fl.append({"code": "second_pass", "heuristic": True,
                               "detail": "heard only when listening again in shorter pieces"})
                taken.append((p_start, p_end))
                s_sec, e_sec = seg_tb.to_seconds(ps), seg_tb.to_seconds(pe)
                if any(m.start < e_sec and m.end > s_sec for m in manual):
                    fl.append({"code": "overlaps_manual", "heuristic": False,
                               "detail": "overlaps a line you edited or approved; compare before replacing"})
                seg = Segment(id=new_id(), source_id=source_id, stream_index=stream_index,
                              start_ticks=ps, end_ticks=pe, tb_num=seg_tb.num, tb_den=seg_tb.den,
                              text_ja=pc.text.strip(), run_id=run_id, raw_segment_id=raw_id, flags=fl,
                              review_state="flagged" if fl else "new", seq=n,
                              formatting={"raw_span": [pc.char_start, pc.char_end],
                                          **({"lang": "en"} if language == "en" else {})})
                g.insert(seg)
                n += 1
                flagged += bool(fl)
    return n, flagged, replaced, kept, held
