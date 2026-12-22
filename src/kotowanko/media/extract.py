"""Audio extraction for recognition with an exact mapping back to the source.

The extracted WAV's sample ``n`` corresponds to presentation time
``origin + n / sample_rate`` where ``origin`` is the requested range start.
Gaps before a stream's first packet (nonzero stream offsets) are padded with
silence so the mapping stays linear.  Source media is only ever read.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import wave
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable

from .. import paths
from ..timebase import ASR_SAMPLE_RATE
from .probe import MediaError, MediaInfo, StreamInfo, fingerprint, require_tool

CHANNEL_MODES = {
    "mix": None,  # FFmpeg standard downmix
    "left": "pan=mono|c0=FL",
    "right": "pan=mono|c0=FR",
    "center": "pan=mono|c0=FC",  # true centre channel (5.1 dialogue)
    "mid": "pan=mono|c0=0.5*FL+0.5*FR",
    "side": "pan=mono|c0=0.5*FL-0.5*FR",
}


_CENTRE_LAYOUTS = ("3.0", "3.0(back)", "4.0", "5.0", "5.0(side)", "5.1", "5.1(side)", "6.0", "6.0(front)", "6.1",
                   "6.1(back)", "6.1(front)", "7.0", "7.0(front)", "7.1", "7.1(wide)", "7.1(wide-side)", "hexagonal",
                   "octagonal")


def has_centre(stream: StreamInfo) -> bool:
    """The stream carries a front-centre channel (5.1 and the like), where films and anime put the dialogue."""
    layout = (getattr(stream, "channel_layout", None) or "").strip().lower()
    if layout:
        return layout in _CENTRE_LAYOUTS
    return (getattr(stream, "channels", None) or 0) >= 6  # unnamed 6+ channels: 5.1 order puts FC third


def resolve_channel_mode(mode: str, stream: StreamInfo) -> str:
    """"auto": the centre channel when there is one (less music and effects under the voices: on two 5.1 anime
    episodes, missed lines 71 → 56 of 435 against Japanese captions; 65 → 59 on a film), else FFmpeg's downmix."""
    if mode != "auto":
        return mode
    return "center" if has_centre(stream) else "mix"


class Cancelled(Exception):
    pass


@dataclass
class ExtractedAudio:
    path: Path
    sample_rate: int
    origin: Fraction  # presentation seconds of sample 0
    num_samples: int
    stream_index: int
    channel_mode: str
    cache_key: str

    @property
    def duration(self) -> Fraction:
        return Fraction(self.num_samples, self.sample_rate)

    def sample_to_seconds(self, sample: int) -> Fraction:
        return self.origin + Fraction(sample, self.sample_rate)

    def to_json(self) -> dict:
        return {
            "path": str(self.path), "sample_rate": self.sample_rate,
            "origin": str(self.origin), "num_samples": self.num_samples,
            "stream_index": self.stream_index, "channel_mode": self.channel_mode,
            "cache_key": self.cache_key,
        }


ProgressFn = Callable[[float, str], None]


def ffmpeg_version() -> str:
    out = subprocess.run([require_tool("ffmpeg"), "-hide_banner", "-version"],
                         capture_output=True, text=True).stdout
    return out.splitlines()[0] if out else "unknown"


def run_ffmpeg(args: list[str], expected_seconds: float | None,
               progress: ProgressFn | None = None,
               cancel: threading.Event | None = None, stage: str = "extracting audio") -> None:
    """Run FFmpeg with machine-readable progress and cooperative cancellation."""
    cmd = [require_tool("ffmpeg"), "-nostdin", "-hide_banner", "-v", "error",
           "-progress", "pipe:1", "-nostats", *args]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", errors="replace")
    stderr_chunks: list[str] = []
    t = threading.Thread(target=lambda: stderr_chunks.append(proc.stderr.read()), daemon=True)
    t.start()
    try:
        for line in proc.stdout:
            if cancel is not None and cancel.is_set():
                proc.kill()
                proc.wait()
                raise Cancelled()
            key, _, value = line.strip().partition("=")
            if key == "out_time_us" and progress and expected_seconds:
                try:
                    done = int(value) / 1e6
                except ValueError:
                    continue
                progress(min(1.0, done / expected_seconds), stage)
        proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    t.join(timeout=5)
    if cancel is not None and cancel.is_set():
        raise Cancelled()
    if proc.returncode != 0:
        raise MediaError("ffmpeg failed: " + "".join(stderr_chunks).strip()[-800:])


def _decimal(value: Fraction) -> str:
    """Exact-enough decimal for FFmpeg's time parser (microsecond precision)."""
    us = (value * 1_000_000)
    us_int = int((us + Fraction(1, 2)) // 1)
    return f"{us_int // 1_000_000}.{us_int % 1_000_000:06d}"


def extract_audio(info: MediaInfo, stream: StreamInfo, start: Fraction = Fraction(0),
                  end: Fraction | None = None, channel_mode: str = "mix",
                  extra_filters: list[str] | None = None,
                  sample_rate: int = ASR_SAMPLE_RATE,
                  out_dir: Path | None = None,
                  channels: int = 1,
                  progress: ProgressFn | None = None,
                  cancel: threading.Event | None = None) -> ExtractedAudio:
    if stream.kind != "audio":
        raise MediaError(f"stream #{stream.index} is {stream.kind}, not audio")
    if channel_mode not in CHANNEL_MODES:
        raise MediaError(f"unknown channel mode {channel_mode}")
    start = Fraction(start)
    if start < 0:
        raise MediaError("range start is negative")
    if info.duration is not None:
        if start >= info.duration:
            raise MediaError("range start is beyond the end of the media")
        if end is None or end > info.duration:
            end = info.duration
    if end is not None and end <= start:
        raise MediaError("range end must be after range start")

    # Keep source timestamps (-copyts) and rebase explicitly to the range start.
    # Without this, FFmpeg normalises to the first *mapped* packet for some
    # containers (MPEG-TS), silently losing nonzero audio stream offsets.
    # first_pts=0 then pads/trims so sample 0 is exactly ``start``.
    filters: list[str] = [
        f"asetpts=PTS-{_decimal(info.start_time + start)}/TB",
        "aresample=async=1:min_hard_comp=0.01:first_pts=0",
    ]
    if end is not None:
        filters.append(f"atrim=end={_decimal(end - start)}")
    if CHANNEL_MODES[channel_mode]:
        filters.append(CHANNEL_MODES[channel_mode])
    filters += list(extra_filters or [])
    filters.append(f"aresample={sample_rate}:resampler=soxr" if _has_soxr() else f"aresample={sample_rate}")
    filter_chain = ",".join(filters)

    key_src = json.dumps({
        "fp": fingerprint(info.path), "stream": stream.index, "start": str(start),
        "end": str(end), "filters": filter_chain, "sr": sample_rate, "v": 3,
        **({"channels": channels} if channels != 1 else {}),  # mono keys stay as they were (cache)
    }, sort_keys=True)
    key = hashlib.sha256(key_src.encode()).hexdigest()[:32]
    out_dir = out_dir or paths.audio_cache_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{key}.wav"
    meta = out.with_suffix(".json")

    if not (out.is_file() and meta.is_file()):
        tmp = out.with_suffix(f".{os.getpid()}.part.wav")
        args = ["-copyts", "-ss", _decimal(start), "-i", str(info.path), "-map", f"0:{stream.index}", "-vn", "-sn", "-dn",
                 "-af", filter_chain, "-ac", str(channels), "-c:a", "pcm_s16le",
                 "-f", "wav", "-y", str(tmp)]
        expected = float(end - start) if end is not None else None
        try:
            run_ffmpeg(args, expected, progress, cancel)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        tmp.replace(out)
        meta.write_text(key_src, encoding="utf-8")

    with wave.open(str(out), "rb") as w:
        n = w.getnframes()
        sr = w.getframerate()
    if sr != sample_rate:
        raise MediaError(f"extracted audio has {sr} Hz, expected {sample_rate}")
    if n == 0:
        raise MediaError("no audio decoded in the selected range")
    return ExtractedAudio(path=out, sample_rate=sr, origin=start, num_samples=n,
                          stream_index=stream.index, channel_mode=channel_mode, cache_key=key)


_SOXR: bool | None = None


def _has_soxr() -> bool:
    global _SOXR
    if _SOXR is None:
        try:
            out = subprocess.run([require_tool("ffmpeg"), "-hide_banner", "-buildconf"],
                                 capture_output=True, text=True).stdout
            _SOXR = "--enable-libsoxr" in out
        except (OSError, MediaError):
            _SOXR = False
    return _SOXR


def export_excerpt(info: MediaInfo, stream: StreamInfo, start: Fraction, end: Fraction,
                   dest: Path, context: Fraction = Fraction(0)) -> Path:
    """Write an exact excerpt (with optional surrounding context) as FLAC."""
    s = max(Fraction(0), start - context)
    e = end + context
    if info.duration is not None:
        e = min(e, info.duration)
    dest = Path(dest)
    if dest.exists():
        raise MediaError(f"refusing to overwrite {dest}")
    tmp = dest.with_name(dest.name + ".part.flac")
    chain = (f"asetpts=PTS-{_decimal(info.start_time + s)}/TB,"
             f"aresample=async=1:min_hard_comp=0.01:first_pts=0,atrim=end={_decimal(e - s)}")
    run_ffmpeg(["-copyts", "-ss", _decimal(s), "-i", str(info.path),
                "-map", f"0:{stream.index}", "-vn", "-sn", "-dn",
                "-af", chain, "-c:a", "flac", "-y", str(tmp)],
               float(e - s))
    tmp.replace(dest)
    return dest
