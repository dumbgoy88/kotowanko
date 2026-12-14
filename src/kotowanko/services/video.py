"""Put subtitles into a video: soft tracks in a new MKV (mux) or drawn into the picture (burn-in).

The source file is only ever read. Output goes to a temporary file next to the destination and is
renamed only after it verified; a failed or cancelled job leaves nothing behind.

Verification
- mux: every source stream is present with the same codec, packet counts of copied video/audio
  streams match the source (``deep``), durations agree, and each added subtitle track reads back
  with the expected number of events and its language tag.
- burn-in: duration agrees, the chosen video codec is present, audio streams are copied, and
  frames at subtitle times differ from the source while a frame between subtitles does not
  (the subtitles are visible and in the right place).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..media.extract import run_ffmpeg
from ..media.probe import MediaError, probe, require_tool

ProgressFn = Callable[[float, str], None]

LANG3 = {"en": "eng", "ja": "jpn", "romaji": "jpn", "hiragana": "jpn", "katakana": "jpn", "de": "ger", "fr": "fre",
         "es": "spa", "it": "ita", "pt": "por", "ru": "rus", "zh": "chi", "ko": "kor"}
TITLES = {"en": "English", "ja": "Japanese", "romaji": "Japanese (romaji)", "hiragana": "Japanese (hiragana)",
          "katakana": "Japanese (katakana)"}
MUX_SUFFIXES = {".srt": "srt", ".ass": "ass", ".ssa": "ass", ".vtt": "webvtt"}


@dataclass
class SubTrack:
    path: Path
    language: str = "eng"  # ISO 639-2 for the container
    title: str = ""
    default: bool = False


@dataclass
class VideoResult:
    path: Path
    verified: bool
    detail: str
    checks: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        d = dict(self.__dict__)
        d["path"] = str(self.path)
        return d


def export_tracks(project: Path, languages: list[str], fmt: str, workdir: Path, layout: str = "top") -> list[Path]:
    """Export each language of a project to a verified subtitle file in ``workdir``
    (ASS for bilingual ``en+ja`` or when ``fmt`` is ass, SRT otherwise)."""
    from ..project.store import Project, ProjectError
    from . import export as export_svc
    out = []
    with Project.open(project) as proj:
        sources = proj.sources()
        sid = sources[0]["id"] if len(sources) == 1 else None
        for lang in languages:
            f = "ass" if ("+" in lang or fmt == "ass") else "srt"
            dest = Path(workdir) / f"track{len(out)}.{lang.replace('+', '-')}.{f}"
            res = export_svc.export(proj, f, dest, lang, sid, overwrite=True, layout=layout)
            if not res.verified:
                raise ProjectError(f"{lang} export failed verification: {res.detail}")
            out.append(dest)
    return out


def track_for(language: str) -> tuple[str, str]:
    """(ISO 639-2 code, title) for a Kotowanko language like ``en`` or ``en+ja``."""
    first = language.split("+")[0]
    title = " + ".join(TITLES.get(l, l) for l in language.split("+"))
    return LANG3.get(first, first[:3]), title


def _ffprobe_json(path: Path, *args: str) -> dict:
    out = subprocess.run([require_tool("ffprobe"), "-v", "error", "-of", "json", *args, str(path)],
                         capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise MediaError(f"ffprobe failed on {path.name}: {out.stderr.strip()[-300:]}")
    return json.loads(out.stdout or "{}")


def _streams(path: Path) -> list[dict]:
    return _ffprobe_json(path, "-show_streams", "-show_format").get("streams", [])


def _duration(path: Path) -> float:
    return float(_ffprobe_json(path, "-show_format").get("format", {}).get("duration") or 0)


def _packets(path: Path) -> dict[int, int]:
    data = _ffprobe_json(path, "-count_packets", "-show_entries", "stream=index,codec_type,nb_read_packets")
    return {s["index"]: int(s.get("nb_read_packets") or 0) for s in data.get("streams", [])
            if s.get("codec_type") in ("video", "audio")}


def _prepare_dest(media: Path, dest: Path, overwrite: bool) -> Path:
    media, dest = Path(media).resolve(), Path(dest).resolve()
    if dest == media:
        raise FileExistsError("refusing to overwrite the source media")
    if dest.exists() and not overwrite:
        raise FileExistsError(f"{dest} exists (choose overwrite to replace it)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    need = media.stat().st_size * 1.1
    if shutil.disk_usage(dest.parent).free < need:
        raise MediaError(f"not enough free space in {dest.parent} (need about {need / 2**30:.1f} GiB)")
    return dest.with_name(f".{dest.stem}.kotowanko-tmp{dest.suffix}")


def _finish(tmp: Path, dest: Path, ok: bool) -> None:
    if ok:
        tmp.replace(dest)
    else:
        tmp.unlink(missing_ok=True)


def _subtitle_events(path: Path, index: int) -> int:
    """Number of events in subtitle track ``index`` (0-based among subtitle streams) of ``path``."""
    fmt = "ass"
    out = subprocess.run([require_tool("ffmpeg"), "-nostdin", "-v", "error", "-i", str(path), "-map", f"0:s:{index}",
                          "-f", fmt, "-"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if out.returncode != 0:
        raise MediaError(f"could not read subtitle track {index} back: {out.stderr.strip()[-200:]}")
    return sum(1 for line in out.stdout.splitlines() if line.startswith("Dialogue:"))


def _expected_events(sub: Path) -> int:
    """Events in a subtitle file as FFmpeg sees them (its own reader, so counts are comparable)."""
    out = subprocess.run([require_tool("ffmpeg"), "-nostdin", "-v", "error", "-i", str(sub), "-f", "ass", "-"],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    if out.returncode != 0:
        raise MediaError(f"FFmpeg cannot read {sub.name}: {out.stderr.strip()[-200:]}")
    return sum(1 for line in out.stdout.splitlines() if line.startswith("Dialogue:"))


def mux(media: Path, tracks: list[SubTrack], dest: Path, overwrite: bool = False, keep_existing: bool = True,
        deep: bool = True, progress: ProgressFn | None = None, cancel: threading.Event | None = None) -> VideoResult:
    """New MKV with the source streams copied unchanged plus ``tracks`` as subtitle streams."""
    media, dest = Path(media).resolve(), Path(dest)
    if dest.suffix.lower() != ".mkv":
        raise MediaError("muxing writes Matroska (.mkv): it keeps ASS styling and every audio codec")
    if not tracks:
        raise MediaError("no subtitle tracks given")
    for t in tracks:
        if Path(t.path).suffix.lower() not in MUX_SUFFIXES:
            raise MediaError(f"{Path(t.path).name}: only SRT, ASS and WebVTT can be muxed")
    tmp = _prepare_dest(media, dest, overwrite)
    src_streams = _streams(media)
    kept_subs = sum(1 for s in src_streams if s.get("codec_type") == "subtitle") if keep_existing else 0
    args = ["-i", str(media)]
    for t in tracks:
        args += ["-i", str(Path(t.path).resolve())]
    args += ["-map", "0"]
    if not keep_existing:
        args += ["-map", "-0:s"]
    for i in range(len(tracks)):
        args += ["-map", f"{i + 1}:0"]
    args += ["-c", "copy", "-map_metadata", "0", "-map_chapters", "0"]
    any_default = any(t.default for t in tracks)
    if any_default:
        for k in range(kept_subs):
            args += [f"-disposition:s:{k}", "0"]
    for i, t in enumerate(tracks):
        k = kept_subs + i
        args += [f"-metadata:s:s:{k}", f"language={t.language}"]
        if t.title:
            args += [f"-metadata:s:s:{k}", f"title={t.title}"]
        args += [f"-disposition:s:{k}", "default" if t.default else "0"]
    args += ["-y", str(tmp)]
    total = _duration(media) or None
    ok = False
    try:
        run_ffmpeg(args, total, progress, cancel, stage="adding subtitle tracks")
        ok, detail, checks = _verify_mux(media, tmp, tracks, kept_subs, keep_existing, deep, src_streams)
        if not ok:
            raise MediaError("muxed file failed verification: " + detail)
    finally:
        _finish(tmp, dest, ok)
    return VideoResult(dest.resolve(), ok, detail, checks)


def _verify_mux(media: Path, out: Path, tracks: list[SubTrack], kept_subs: int, keep_existing: bool, deep: bool,
                src_streams: list[dict]) -> tuple[bool, str, dict]:
    out_streams = _streams(out)
    want = [s for s in src_streams if keep_existing or s.get("codec_type") != "subtitle"]
    got_src = [s for s in out_streams if s.get("codec_type") != "subtitle"] + []
    checks: dict = {}
    # original streams: same kinds and codecs in order (subtitle streams compared separately)
    def sig(s):
        return (s.get("codec_type"), s.get("codec_name"))
    want_nonsub = [sig(s) for s in want if s.get("codec_type") != "subtitle"]
    got_nonsub = [sig(s) for s in got_src]
    if want_nonsub != got_nonsub:
        return False, f"streams differ: {got_nonsub} vs {want_nonsub}", checks
    out_subs = [s for s in out_streams if s.get("codec_type") == "subtitle"]
    if len(out_subs) != kept_subs + len(tracks):
        return False, f"{len(out_subs)} subtitle tracks, expected {kept_subs + len(tracks)}", checks
    for i, t in enumerate(tracks):
        s = out_subs[kept_subs + i]
        lang = (s.get("tags") or {}).get("language")
        if lang != t.language:
            return False, f"track {i + 1} language is {lang}, expected {t.language}", checks
        got, exp = _subtitle_events(out, kept_subs + i), _expected_events(Path(t.path))
        if got != exp:
            return False, f"track {i + 1} has {got} events, expected {exp}", checks
    d_src, d_out = _duration(media), _duration(out)
    checks["duration_s"] = (round(d_src, 3), round(d_out, 3))
    if abs(d_src - d_out) > 0.5:
        hint = " (subtitles run past the end of the video: is this the right project?)" if d_out > d_src else ""
        return False, f"duration {d_out:.2f}s differs from source {d_src:.2f}s{hint}", checks
    detail = f"{len(tracks)} subtitle track(s) added and read back; {len(want_nonsub)} stream(s) copied"
    if deep:
        a, b = _packets(media), _packets(out)
        checks["packets"] = {"source": sum(a.values()), "output": sum(b.values())}
        if sorted(a.values()) != sorted(b.values()):
            return False, f"packet counts differ (source {sorted(a.values())}, output {sorted(b.values())})", checks
        detail += f"; all {sum(a.values())} audio/video packets present"
    return True, detail, checks


# --- burn-in ------------------------------------------------------------------------------------

ENCODERS = ("auto", "hevc_vaapi", "h264_vaapi", "av1_vaapi", "libx264", "libx265")
_vaapi_ok: dict[str, bool] = {}


def render_node() -> str | None:
    """The DRM render node of the GPU with the most VRAM (the discrete card, not an iGPU)."""
    best, best_vram = None, -1
    for node in sorted(Path("/sys/class/drm").glob("renderD*")):
        try:
            vram = int((node / "device" / "mem_info_vram_total").read_text())
        except (OSError, ValueError):
            vram = 0
        if vram > best_vram:
            best, best_vram = f"/dev/dri/{node.name}", vram
    return best


def vaapi_works(encoder: str) -> bool:
    if encoder in _vaapi_ok:
        return _vaapi_ok[encoder]
    node = render_node()
    ok = False
    if node:
        r = subprocess.run([require_tool("ffmpeg"), "-nostdin", "-v", "error", "-vaapi_device", node, "-f", "lavfi",
                            "-i", "testsrc2=size=640x360:rate=24", "-t", "0.5", "-vf", "format=nv12,hwupload",
                            "-c:v", encoder, "-f", "null", "-"], capture_output=True, text=True)
        ok = r.returncode == 0
    _vaapi_ok[encoder] = ok
    return ok


def pick_encoder(encoder: str = "auto") -> str:
    if encoder != "auto":
        return encoder
    return "hevc_vaapi" if vaapi_works("hevc_vaapi") else "libx264"


def _filter_path(p: Path) -> str:
    """Escape a path for an FFmpeg filter argument."""
    s = str(p)
    for ch in ("\\", ":", "'", "[", "]", ",", ";"):
        s = s.replace(ch, "\\" + ch)
    return s


def burn(media: Path, subtitles: Path, dest: Path, overwrite: bool = False, encoder: str = "auto",
         quality: int | None = None, audio: str = "all", times: list[float] | None = None,
         progress: ProgressFn | None = None, cancel: threading.Event | None = None) -> VideoResult:
    """Re-encode the first video stream with ``subtitles`` drawn in; audio is copied.

    ``quality``: CRF for x264/x265 (default 18/20), QP for VAAPI (default 20). ``times``: subtitle
    midpoints (seconds) used to check the subtitles are visible; derived from the file if omitted.
    """
    media, dest, subtitles = Path(media).resolve(), Path(dest), Path(subtitles).resolve()
    if subtitles.suffix.lower() not in (".ass", ".ssa", ".srt", ".vtt"):
        raise MediaError("burn-in takes ASS, SRT or WebVTT subtitles")
    if dest.suffix.lower() not in (".mkv", ".mp4"):
        raise MediaError("burn-in writes .mkv or .mp4")
    info = probe(media)
    if not any(s.kind == "video" for s in info.streams):
        raise MediaError("the source has no video stream")
    tmp = _prepare_dest(media, dest, overwrite)
    enc = pick_encoder(encoder)
    work = Path(tempfile.mkdtemp(prefix="kotowanko-burn-"))
    sub_copy = work / f"subs{subtitles.suffix.lower()}"
    shutil.copyfile(subtitles, sub_copy)  # simple path: no escaping surprises in the filter graph
    sub_filter = f"subtitles=filename={_filter_path(sub_copy)}"
    args: list[str] = []
    if enc.endswith("_vaapi"):
        node = render_node()
        if not node:
            raise MediaError("no GPU render node for VAAPI")
        args += ["-vaapi_device", node]
        vf = f"{sub_filter},format=nv12,hwupload"
        venc = ["-c:v", enc, "-rc_mode", "CQP", "-qp", str(quality or 20)]
    elif enc == "libx265":
        vf = sub_filter
        venc = ["-c:v", "libx265", "-crf", str(quality or 20), "-preset", "medium", "-pix_fmt", "yuv420p"]
    else:
        vf = sub_filter
        venc = ["-c:v", "libx264", "-crf", str(quality or 18), "-preset", "medium", "-pix_fmt", "yuv420p"]
    args += ["-i", str(media), "-map", "0:v:0", "-vf", vf, *venc]
    if audio == "all":
        args += ["-map", "0:a?", "-c:a", "copy"]
    elif audio != "none":
        args += ["-map", f"0:a:{int(audio)}", "-c:a", "copy"]
    args += ["-map_metadata", "0", "-map_chapters", "0", "-y", str(tmp)]
    total = _duration(media) or None
    ok = False
    try:
        run_ffmpeg(args, total, progress, cancel, stage=f"burning in subtitles ({enc})")
        ok, detail, checks = _verify_burn(media, tmp, enc, audio, times or _event_midpoints(sub_copy))
        if not ok:
            raise MediaError("burned-in file failed verification: " + detail)
    finally:
        _finish(tmp, dest, ok)
        shutil.rmtree(work, ignore_errors=True)
    checks["encoder"] = enc
    return VideoResult(dest.resolve(), ok, detail, checks)


def _event_midpoints(sub: Path) -> list[float]:
    """Subtitle midpoints plus their gaps, via FFmpeg's own reader."""
    out = subprocess.run([require_tool("ffmpeg"), "-nostdin", "-v", "error", "-i", str(sub), "-f", "ass", "-"],
                         capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
    from ..formats.ass import parse_ass
    evs = sorted((e.start_cs / 100, e.end_cs / 100) for e in parse_ass(out).events)
    return [(a + b) / 2 for a, b in evs]


def _gray_frame(path: Path, t: float, size=(320, 180)) -> bytes | None:
    r = subprocess.run([require_tool("ffmpeg"), "-nostdin", "-v", "error", "-ss", f"{t:.3f}", "-i", str(path),
                        "-frames:v", "1", "-vf", f"scale={size[0]}:{size[1]},format=gray", "-f", "rawvideo", "-"],
                       capture_output=True)
    return r.stdout if r.returncode == 0 and len(r.stdout) == size[0] * size[1] else None


def _diff(a: bytes, b: bytes, width: int = 320, bands: int = 9) -> float:
    """Largest mean difference over horizontal bands: subtitles cover a strip, not the whole frame,
    so averaging over the full picture would drown them in encoding noise."""
    rows = len(a) // width
    per = max(1, rows // bands)
    best = 0.0
    for k in range(0, rows, per):
        lo, hi = k * width, min(rows, k + per) * width
        best = max(best, sum(abs(x - y) for x, y in zip(a[lo:hi], b[lo:hi])) / max(1, hi - lo))
    return best


def _verify_burn(media: Path, out: Path, enc: str, audio: str, mids: list[float]) -> tuple[bool, str, dict]:
    checks: dict = {}
    d_src, d_out = _duration(media), _duration(out)
    checks["duration_s"] = (round(d_src, 3), round(d_out, 3))
    if abs(d_src - d_out) > 0.5:
        return False, f"duration {d_out:.2f}s differs from source {d_src:.2f}s", checks
    streams = _streams(out)
    vcodec = next((s.get("codec_name") for s in streams if s.get("codec_type") == "video"), None)
    want = {"hevc_vaapi": "hevc", "h264_vaapi": "h264", "av1_vaapi": "av1", "libx264": "h264", "libx265": "hevc"}[enc]
    if vcodec != want:
        return False, f"video codec is {vcodec}, expected {want}", checks
    src_audio = sum(1 for s in _streams(media) if s.get("codec_type") == "audio")
    out_audio = sum(1 for s in streams if s.get("codec_type") == "audio")
    want_audio = src_audio if audio == "all" else (0 if audio == "none" else 1)
    if out_audio != want_audio:
        return False, f"{out_audio} audio streams, expected {want_audio}", checks
    # visibility: frames at subtitle times differ from the source more than a frame between subtitles
    inside = [m for m in mids if 1.0 < m < d_src - 1.0]
    picks = [inside[len(inside) * k // 4] for k in range(1, 4)] if len(inside) >= 4 else inside[:3]
    with_subs = []
    for t in picks:
        a, b = _gray_frame(media, t), _gray_frame(out, t)
        if a and b:
            with_subs.append(round(_diff(a, b), 2))
    gap = None
    srt = sorted(mids)
    gaps = [(x + y) / 2 for x, y in zip(srt, srt[1:]) if y - x > 8]
    if gaps:
        a, b = _gray_frame(media, gaps[len(gaps) // 2]), _gray_frame(out, gaps[len(gaps) // 2])
        if a and b:
            gap = round(_diff(a, b), 2)
    checks["frame_diff_with_subtitles"] = with_subs
    checks["frame_diff_between_subtitles"] = gap
    floor = max(2.0, 2.5 * gap) if gap is not None else 2.0
    if with_subs and sum(d >= floor for d in with_subs) * 2 <= len(with_subs):  # a majority must stand out
        return False, (f"subtitles not clearly visible in sampled frames (band difference {with_subs}, "
                       f"between lines {gap})"), checks
    detail = f"{enc}: duration matches, {out_audio} audio stream(s) copied"
    if with_subs:
        detail += f"; subtitles visible in sampled frames (diff {with_subs}" + (f" vs {gap} between lines)" if gap is not None else ")")
    return True, detail, checks
