"""Audio variants for hard passages: same timeline, different clean-up, each one recognised separately.

- ``voice-band``: FFmpeg only (high-pass, low-pass, dynamic loudness) — no model.
- ``denoise-gtcrn`` / ``denoise-dpdfnet``: sherpa-onnx speech enhancement.
- ``vocals``: Spleeter vocal separation (music, songs, loud backgrounds).

Every variant keeps the extracted audio's origin and sample rate (16 kHz mono), so recognised
times line up with the original. Results are cached next to the normal audio cache.
"""

from __future__ import annotations

import hashlib
import subprocess
import threading
import wave
from dataclasses import replace
from fractions import Fraction

from ..asr.runner import run_worker
from ..media.extract import ASR_SAMPLE_RATE, ExtractedAudio, extract_audio
from ..media.probe import MediaInfo, StreamInfo, require_tool

VARIANTS = ("voice-band", "denoise-gtcrn", "denoise-dpdfnet", "vocals")
MODEL_PACK = {"denoise-gtcrn": "enhancement", "denoise-dpdfnet": "enhancement", "vocals": "separation"}
VOICE_BAND = ["highpass=f=100", "lowpass=f=7500", "dynaudnorm=f=150:g=15"]


def available(variant: str) -> bool:
    from . import speech_models
    pack = MODEL_PACK.get(variant)
    return pack is None or speech_models.installed(pack)


def _samples(path) -> int:
    with wave.open(str(path), "rb") as w:
        return w.getnframes()


def extract_variant(info: MediaInfo, stream: StreamInfo, start: Fraction, end: Fraction | None, variant: str,
                    channel_mode: str = "mix", progress=None, cancel: threading.Event | None = None) -> ExtractedAudio:
    if variant not in VARIANTS:
        raise ValueError(f"unknown audio variant {variant!r} (choose from {', '.join(VARIANTS)})")
    if variant == "voice-band":
        return extract_audio(info, stream, start, end, channel_mode=channel_mode, extra_filters=VOICE_BAND,
                             progress=progress, cancel=cancel)
    from . import speech_models
    from .diarize import WORKER, tools_python
    models = speech_models.model_paths(MODEL_PACK[variant])
    base = extract_audio(info, stream, start, end, channel_mode=channel_mode, progress=progress, cancel=cancel)
    key = hashlib.sha256(f"{base.cache_key}|{variant}|v1".encode()).hexdigest()[:32]
    out = base.path.with_name(f"{key}.{variant}.wav")
    if not out.exists():
        tmp = out.with_suffix(".tmp.wav")
        if variant.startswith("denoise-"):
            kind = variant.split("-", 1)[1]
            run_worker(tools_python(), str(WORKER), {"mode": "denoise", "kind": kind, "model": str(models[kind]),
                                                     "audio": str(base.path), "out": str(tmp)}, cancel=cancel)
        else:  # vocals: separation works best at the source rate, then back to 16 kHz mono
            wide = extract_audio(info, stream, start, end, channel_mode=channel_mode, sample_rate=44100,
                                 progress=progress, cancel=cancel)
            sep = out.with_suffix(".sep.wav")
            run_worker(tools_python(), str(WORKER), {"mode": "separate", "audio": str(wide.path),
                                                     "vocals": str(models["vocals"]),
                                                     "accompaniment": str(models["accompaniment"]),
                                                     "out_vocals": str(sep), "out_accompaniment": None}, cancel=cancel)
            subprocess.run([require_tool("ffmpeg"), "-nostdin", "-v", "error", "-i", str(sep), "-ac", "1",
                            "-ar", str(ASR_SAMPLE_RATE), "-c:a", "pcm_s16le", "-y", str(tmp)], check=True)
            sep.unlink(missing_ok=True)
        tmp.replace(out)
    return replace(base, path=out, num_samples=_samples(out), cache_key=key)
