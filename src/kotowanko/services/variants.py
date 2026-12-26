"""Audio variants for hard passages: same timeline, different clean-up, each one recognised separately.

- ``voice-band``: FFmpeg only (high-pass, low-pass, dynamic loudness) — no model.
- ``denoise-gtcrn`` / ``denoise-dpdfnet``: sherpa-onnx speech enhancement.
- ``vocals``: Spleeter vocal separation (music, songs, loud backgrounds).

Every variant keeps the extracted audio's origin and sample rate (16 kHz mono), so recognised
times line up with the original. Results are cached next to the normal audio cache.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import threading
import wave
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

from ..asr.runner import run_worker
from ..media.extract import ASR_SAMPLE_RATE, ExtractedAudio, extract_audio
from ..media.probe import MediaInfo, StreamInfo, require_tool

VARIANTS = ("voice-band", "denoise-gtcrn", "denoise-dpdfnet", "vocals")
MODEL_PACK = {"denoise-gtcrn": "enhancement", "denoise-dpdfnet": "enhancement", "vocals": "separation"}
VOICE_BAND = ["highpass=f=100", "lowpass=f=7500", "dynaudnorm=f=150:g=15"]


def available(variant: str) -> bool:
    from . import speech_models
    if variant == "vocals" and separator() == "roformer":
        return True
    pack = MODEL_PACK.get(variant)
    return pack is None or speech_models.installed(pack)


def separator(prefer: str | None = None) -> str:
    """The vocal separator "vocals" uses: Spleeter, or Mel-Band RoFormer when its pack is installed and it is
    chosen, in the config (``"lyrics": {"separator": "roformer"}``) or by the preset (``prefer``: English songs).

    Not the default for Japanese: on a 5-minute song RoFormer lowered ReazonSpeech's kana error (19.8% → 15.8%) but
    not Whisper's (12.1% both), which now writes the lyric lines, and took 9½ minutes on the CPU against ~1."""
    from .. import paths
    from . import speech_models
    want = (paths.load_config().get("lyrics") or {}).get("separator") or prefer or "spleeter"
    return "roformer" if want == "roformer" and speech_models.installed("separation-hq") else "spleeter"


ROFORMER_WORKER = Path(__file__).resolve().parent.parent / "workers" / "roformer_worker.py"


def _samples(path) -> int:
    with wave.open(str(path), "rb") as w:
        return w.getnframes()


def extract_variant(info: MediaInfo, stream: StreamInfo, start: Fraction, end: Fraction | None, variant: str,
                    channel_mode: str = "mix", progress=None, cancel: threading.Event | None = None,
                    separator_kind: str | None = None) -> ExtractedAudio:
    """``separator_kind`` forces "spleeter" or "roformer" for "vocals" (default: ``separator()``)."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown audio variant {variant!r} (choose from {', '.join(VARIANTS)})")
    if variant == "voice-band":
        return extract_audio(info, stream, start, end, channel_mode=channel_mode, extra_filters=VOICE_BAND,
                             progress=progress, cancel=cancel)
    from . import speech_models
    from .diarize import WORKER, tools_python
    sep_kind = (separator_kind or separator()) if variant == "vocals" else ""
    models = speech_models.model_paths("separation-hq" if sep_kind == "roformer" else MODEL_PACK[variant])
    base = extract_audio(info, stream, start, end, channel_mode=channel_mode, progress=progress, cancel=cancel)
    tag = f"{variant}|{sep_kind}|v1" if sep_kind == "roformer" else f"{variant}|v1"  # Spleeter keys unchanged
    key = hashlib.sha256(f"{base.cache_key}|{tag}".encode()).hexdigest()[:32]
    out = base.path.with_name(f"{key}.{variant}.wav")
    if not out.exists():
        tmp = out.with_suffix(".tmp.wav")
        if variant.startswith("denoise-"):
            kind = variant.split("-", 1)[1]
            run_worker(tools_python(), str(WORKER), {"mode": "denoise", "kind": kind, "model": str(models[kind]),
                                                     "audio": str(base.path), "out": str(tmp)}, cancel=cancel)
        elif sep_kind == "roformer":  # stereo at 44.1 kHz in, vocals out, then 16 kHz mono
            wide = extract_audio(info, stream, start, end, channel_mode=channel_mode, sample_rate=44100,
                                 channels=1 if channel_mode != "mix" else 2, progress=progress, cancel=cancel)
            _to_mono16k(_wide_vocals(wide, "roformer", progress, cancel), tmp)
        else:  # vocals: separation works best at the source rate, then back to 16 kHz mono
            wide = extract_audio(info, stream, start, end, channel_mode=channel_mode, sample_rate=44100,
                                 progress=progress, cancel=cancel)
            sep = out.with_suffix(".sep.wav")
            run_worker(tools_python(), str(WORKER), {"mode": "separate", "audio": str(wide.path),
                                                     "vocals": str(models["vocals"]),
                                                     "accompaniment": str(models["accompaniment"]),
                                                     "out_vocals": str(sep), "out_accompaniment": None}, cancel=cancel)
            _to_mono16k(sep, tmp)
            sep.unlink(missing_ok=True)
        tmp.replace(out)
    return replace(base, path=out, num_samples=_samples(out), cache_key=key)


def _to_mono16k(wav: Path, out: Path) -> None:
    subprocess.run([require_tool("ffmpeg"), "-nostdin", "-v", "error", "-i", str(wav), "-ac", "1",
                    "-ar", str(ASR_SAMPLE_RATE), "-c:a", "pcm_s16le", "-y", str(out)], check=True)


def _wide_vocals(wide: ExtractedAudio, kind: str, progress=None, cancel: threading.Event | None = None) -> Path:
    """The voices of ``wide`` (44.1 kHz) as a stereo WAV of the same length. Kept: recognising a song and making its
    backing track both need it, and it can take minutes."""
    from . import speech_models
    out = wide.path.with_name(f"{wide.cache_key}.{kind}-voices.wav")
    if out.exists():
        return out
    tmp = out.with_suffix(".tmp.wav")
    if kind == "roformer":
        from ..asr import engines as _engines
        from . import karaoke_timing
        python = karaoke_timing.gpu_python()  # half a minute a song there, about 9 on the CPU
        if python is None:
            fw = _engines.engine("faster-whisper")
            if not fw.available:
                raise RuntimeError("RoFormer separation runs in the faster-whisper environment: " + fw.reason)
            python = fw.python
        run_worker(str(python), str(ROFORMER_WORKER), {
            "audio": str(wide.path), "model": str(speech_models.model_paths("separation-hq")["model"]), "out": str(tmp),
            "threads": os.cpu_count() or 4},
            on_event=(lambda ev: progress(float(ev.get("fraction", 0)), ev.get("stage", ""))
                      if progress and ev.get("event") == "progress" else None), cancel=cancel)
    else:
        from .diarize import WORKER, tools_python
        models = speech_models.model_paths("separation")
        run_worker(tools_python(), str(WORKER), {
            "mode": "separate", "audio": str(wide.path), "vocals": str(models["vocals"]),
            "accompaniment": str(models["accompaniment"]), "out_vocals": str(tmp), "out_accompaniment": None},
            cancel=cancel)
    tmp.replace(out)
    return out


def backing_separator() -> str | None:
    """What takes the singer out of a song: RoFormer when it is installed (Spleeter leaves traces), or None."""
    from . import speech_models
    return next((kind for kind, pack in (("roformer", "separation-hq"), ("spleeter", "separation"))
                 if speech_models.installed(pack)), None)


def backing_track(info: MediaInfo, stream: StreamInfo, out: Path, progress=None,
                  cancel: threading.Event | None = None) -> Path:
    """The song without its singer, as a stereo 44.1 kHz WAV: what is left when the separated voices are subtracted,
    so nothing else in the music changes. Backing vocals go too: the separation does not tell singers apart."""
    kind = backing_separator()
    if kind is None:
        raise RuntimeError("removing the singer needs a vocal separation pack (Models page → Data packs)")
    wide = extract_audio(info, stream, Fraction(0), None, channel_mode="mix", sample_rate=44100, channels=2,
                         progress=progress, cancel=cancel)
    voices = _wide_vocals(wide, kind, progress, cancel)
    subprocess.run([require_tool("ffmpeg"), "-nostdin", "-v", "error", "-i", str(wide.path), "-i", str(voices),
                    "-filter_complex", "[1:a]aeval=-val(0)|-val(1):c=same[v];[0:a][v]amix=inputs=2:normalize=0",
                    "-c:a", "pcm_s16le", "-y", str(out)], check=True)
    return out
