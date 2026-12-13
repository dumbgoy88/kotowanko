"""FFprobe wrapper producing typed stream descriptions.

Metadata is untrusted: tags are displayed as plain text and never interpreted.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from ..timebase import TimeBase, parse_rational


class MediaError(RuntimeError):
    pass


@dataclass
class StreamInfo:
    index: int  # absolute stream index in the container
    kind: str  # audio / video / subtitle / attachment / data
    codec: str
    time_base: TimeBase
    start_time: Fraction | None
    duration: Fraction | None
    language: str | None = None
    title: str | None = None
    channels: int | None = None
    channel_layout: str | None = None
    sample_rate: int | None = None
    default: bool = False
    type_index: int = 0  # index among streams of the same kind (ffmpeg 0:a:N)

    def label(self) -> str:
        bits = [f"#{self.index}", self.codec]
        if self.language:
            bits.append(self.language)
        if self.channels:
            bits.append(self.channel_layout or f"{self.channels}ch")
        if self.sample_rate:
            bits.append(f"{self.sample_rate} Hz")
        if self.title:
            bits.append(f"“{self.title}”")
        if self.default:
            bits.append("default")
        return " · ".join(bits)


@dataclass
class Chapter:
    start: Fraction
    end: Fraction
    title: str | None


@dataclass
class MediaInfo:
    path: Path
    format_name: str
    start_time: Fraction
    duration: Fraction | None
    streams: list[StreamInfo] = field(default_factory=list)
    chapters: list[Chapter] = field(default_factory=list)
    raw: dict = field(default_factory=dict)

    def audio_streams(self) -> list[StreamInfo]:
        return [s for s in self.streams if s.kind == "audio"]

    def subtitle_streams(self) -> list[StreamInfo]:
        return [s for s in self.streams if s.kind == "subtitle"]

    def stream(self, index: int) -> StreamInfo:
        for s in self.streams:
            if s.index == index:
                return s
        raise MediaError(f"no stream #{index} in {self.path.name}")

    def default_audio(self, prefer_language: str | None = "jpn") -> StreamInfo:
        audio = self.audio_streams()
        if not audio:
            raise MediaError(f"{self.path.name} has no audio stream")
        if prefer_language:
            for s in audio:
                if (s.language or "").lower() in {prefer_language, prefer_language[:2]}:
                    return s
        for s in audio:
            if s.default:
                return s
        return audio[0]

    def stream_offset(self, stream: StreamInfo) -> Fraction:
        """Stream start relative to the presentation timeline origin."""
        if stream.start_time is None:
            return Fraction(0)
        return stream.start_time - self.start_time


def require_tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise MediaError(f"{name} not found on PATH; install ffmpeg")
    return path


def probe(path: str | os.PathLike) -> MediaInfo:
    p = Path(path)
    if not p.is_file():
        raise MediaError(f"not a file: {p}")
    cmd = [
        require_tool("ffprobe"), "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", "-show_chapters", "--", str(p),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise MediaError(f"ffprobe failed for {p.name}: {proc.stderr.strip()[:500]}")
    data = json.loads(proc.stdout or "{}")
    fmt = data.get("format") or {}
    if not data.get("streams"):
        raise MediaError(f"no decodable streams in {p.name}")
    counters: dict[str, int] = {}
    streams = []
    for s in data["streams"]:
        kind = s.get("codec_type", "data")
        tb = parse_rational(s.get("time_base"), Fraction(1, 1000))
        tags = {k.lower(): v for k, v in (s.get("tags") or {}).items()}
        start = parse_rational(s.get("start_time"))
        dur = parse_rational(s.get("duration"))
        type_index = counters.get(kind, 0)
        counters[kind] = type_index + 1
        streams.append(StreamInfo(
            index=int(s["index"]), kind=kind, codec=s.get("codec_name", "?"),
            time_base=TimeBase.of(tb), start_time=start, duration=dur,
            language=tags.get("language"), title=tags.get("title"),
            channels=s.get("channels"), channel_layout=s.get("channel_layout"),
            sample_rate=int(s["sample_rate"]) if s.get("sample_rate") else None,
            default=bool((s.get("disposition") or {}).get("default")),
            type_index=type_index,
        ))
    chapters = [
        Chapter(parse_rational(c.get("start_time"), Fraction(0)),
                parse_rational(c.get("end_time"), Fraction(0)),
                (c.get("tags") or {}).get("title"))
        for c in data.get("chapters") or []
    ]
    return MediaInfo(
        path=p.resolve(), format_name=fmt.get("format_name", "?"),
        start_time=parse_rational(fmt.get("start_time"), Fraction(0)) or Fraction(0),
        duration=parse_rational(fmt.get("duration")), streams=streams,
        chapters=chapters, raw=data,
    )


def fingerprint(path: str | os.PathLike, chunk: int = 1 << 20) -> str:
    """Fast content fingerprint: size plus SHA-256 of head, middle and tail."""
    p = Path(path)
    size = p.stat().st_size
    h = hashlib.sha256()
    h.update(str(size).encode())
    with p.open("rb") as f:
        for offset in sorted({0, max(0, size // 2 - chunk // 2), max(0, size - chunk)}):
            f.seek(offset)
            h.update(f.read(chunk))
    return f"q1:{h.hexdigest()}"
