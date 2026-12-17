"""A lyrics video from a song and a picture: karaoke Japanese, romaji and English over the image.

Steps (each reuses what the editor already does):

1. Recognise the song in lyrics mode (vocals separated, second hearing, uncertain lines flagged) into a
   project. If the song's project already has lines, they are used as they are, so lyrics corrected in the
   editor are what the video shows.
2. Translate lines that have no English yet with the local translator (only when English is shown).
3. Write an ASS file: the Japanese line fills syllable by syllable (\\kf) from the recogniser's character
   times, romaji under it, English at the bottom. Lines stack by themselves when one wraps.
4. Render: the picture fitted over a blurred, darkened copy of itself (any aspect ratio), as one PNG, then
   that still with the lyrics drawn in, the song's audio, length of the song.

The song and the picture are only read. The video is written to a temporary file and renamed only after it
checks out: duration equals the song's, one video and one audio stream, and lyrics are visible at their times
(frames then differ from the plain background) but not between lines.
"""

from __future__ import annotations

import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable

from ..formats.ass import AssRaw, AssStyle, escape_text, write_ass
from ..media.extract import Cancelled, run_ffmpeg
from ..media.probe import MediaError, probe
from ..project.store import Project

ProgressFn = Callable[[float, str], None]
LINES = ("karaoke", "romaji", "en")  # what can be shown, top to bottom
LEAD_IN = Fraction(1, 2)  # a line appears up to half a second before it is sung
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".avif", ".jxl"}


@dataclass
class LyricVideoRequest:
    audio: Path
    image: Path
    dest: Path
    project: Path | None = None  # default: the song's project in the projects folder
    lines: tuple[str, ...] = LINES
    size: tuple[int, int] = (1920, 1080)
    fps: int = 30
    second_hearing: bool = True  # lyrics mode: a second recogniser flags lines it heard differently
    translator: str | None = None  # model id for English (default translator when None)
    recognise: str = "if-needed"  # "if-needed" | "always"
    overwrite: bool = False
    stream_index: int | None = None
    lyrics_text: str | None = None  # pasted lyrics: used as the text, only their timing comes from the song


@dataclass
class LyricVideoResult:
    dest: Path
    project: Path
    lines: int
    uncertain: int
    translated: int
    aligned: dict | None  # pasted lyrics: share of their sounds lined up, lines with estimated timing
    recognised: bool
    verified: bool
    detail: str
    checks: dict = field(default_factory=dict)
    elapsed_s: float = 0.0

    def to_json(self) -> dict:
        d = dict(self.__dict__)
        d["dest"], d["project"] = str(self.dest), str(self.project)
        return d


# --- subtitles -----------------------------------------------------------------------------------

def lyric_styles(size: tuple[int, int]) -> dict[str, AssStyle]:
    """Bottom-centred, all with the same margin: libass stacks lines that show together in the order they
    are written (English lowest, then romaji, then the Japanese on top)."""
    s = size[1] / 1080
    common = dict(alignment=2, margin_v=round(70 * s), margin_l=round(90 * s), margin_r=round(90 * s),
                  shadow=2 * s, back="&H96000000")
    return {
        # karaoke: Secondary is the colour before a syllable is sung, Primary after
        "karaoke": AssStyle("Lyric", "Noto Sans CJK JP", round(76 * s), primary="&H0060D8FF",
                            secondary="&H00FFFFFF", outline=4 * s, bold=1, **common),
        "romaji": AssStyle("Romaji", "Noto Sans", round(44 * s), primary="&H00F0F0F0", outline=3 * s,
                           italic=0, **common),
        "en": AssStyle("English", "Noto Sans", round(50 * s), primary="&H00B4F0FF", outline=3 * s, italic=1,
                       **common),
    }


def lyric_ass(proj: Project, lines: tuple[str, ...], size: tuple[int, int]) -> tuple[str, list[tuple[float, float]]]:
    """The ASS text, and (start, end) in seconds of every lyric shown."""
    from . import romanize as rz
    from .lyrics import karaoke_text
    styles = lyric_styles(size)
    segs = [s for s in proj.segments() if s.text_ja.strip()]
    opt = rz.options_from(proj)
    events: list[tuple] = []
    shown: list[tuple[float, float]] = []
    prev_end = Fraction(0)
    starts: dict[str, Fraction] = {}
    for s in segs:  # appear a little early (never over the previous line), the first syllable waits
        start = max(prev_end, s.start - LEAD_IN, Fraction(0))
        starts[s.id] = start
        prev_end = s.end
    # written bottom line first: libass pushes later lines up when they show at the same time
    if "en" in lines:  # a sentence spread over several lines shows from its first line to its last
        en: list[list] = []
        for s in segs:
            tr = s.translations.get("en") or {}
            if s.formatting.get("lang") == "en":
                continue
            if tr.get("cont") and en:
                en[-1][1] = max(en[-1][1], s.end)
            elif (tr.get("text") or "").strip():
                en.append([starts[s.id], s.end, tr["text"], styles["en"].name])
        events += [tuple(e) for e in en]
    if "romaji" in lines:
        for s in segs:
            if s.formatting.get("lang") == "en":
                continue  # sung in English: the lyric line itself is enough
            text = rz.segment_romaji(s, opt)
            if text.strip():
                events.append((starts[s.id], s.end, text, styles["romaji"].name))
    if "karaoke" in lines:
        for s in segs:
            k = karaoke_text(proj, s)
            if not k:
                continue
            lead = round(float(s.start - starts[s.id]) * 100)
            body = (f"{{\\k{lead}}}" if lead > 0 else "") + str(k).replace("{\\k", "{\\kf")
            events.append((starts[s.id], s.end, AssRaw(body), styles["karaoke"].name))
    elif "ja" in lines:
        for s in segs:
            events.append((starts[s.id], s.end, s.text_ja, styles["karaoke"].name))
    for ev in events:
        shown.append((float(ev[0]), float(ev[1])))
    title = proj.get_meta("title") or proj.path.stem
    used = [styles[k] for k in ("en", "romaji", "karaoke") if k in lines or (k == "karaoke" and "ja" in lines)]
    return write_ass(events, used, title=title, play_res=size), shown


# --- picture ------------------------------------------------------------------------------------

def background_filter(size: tuple[int, int]) -> str:
    """Any picture → WxH: fitted over a blurred, darkened fill of itself, darker towards the bottom."""
    w, h = size
    band, steps = round(h * 0.45), 18
    # a soft shade behind the lyrics: thin boxes, each a little darker towards the bottom
    shade = ",".join(f"drawbox=x=0:y={h - band + band * i // steps}:w={w}:"
                     f"h={band * (i + 1) // steps - band * i // steps}:"
                     f"color=black@{0.03 * (i + 1) ** 0.9:.3f}:t=fill" for i in range(steps))
    return (f"[0:v]split=2[a][b];"
            f"[a]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},boxblur=40:3,"
            f"eq=brightness=-0.18:saturation=0.8[bg];"
            f"[b]scale={w}:{h}:force_original_aspect_ratio=decrease[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2:format=rgb,format=gbrp,{shade},format=rgb24")


def _filter_path(p: Path) -> str:
    from .video import _filter_path as fp
    return fp(p)


# --- run ----------------------------------------------------------------------------------------

def make_lyric_video(req: LyricVideoRequest, progress: ProgressFn | None = None,
                     cancel: threading.Event | None = None) -> LyricVideoResult:
    from . import transcribe as tsvc
    from .video import _duration, _finish, _gray_frame, _diff, _streams
    progress = progress or (lambda f, s: None)
    t0 = time.monotonic()
    audio, image, dest = Path(req.audio).resolve(), Path(req.image).resolve(), Path(req.dest)
    if dest.suffix.lower() not in (".mp4", ".mkv"):
        raise MediaError("the lyrics video is written as .mp4 or .mkv")
    if dest.resolve() in (audio, image):
        raise FileExistsError("refusing to overwrite the song or the picture")
    if dest.exists() and not req.overwrite:
        raise FileExistsError(f"{dest} exists (choose overwrite to replace it)")
    if not set(req.lines) <= {*LINES, "ja"} or not req.lines:
        raise ValueError(f"lines must be some of {', '.join(LINES)}")
    info = probe(audio)
    if not info.audio_streams():
        raise MediaError(f"{audio.name} has no audio")
    if image.suffix.lower() not in IMAGE_SUFFIXES and not any(s.kind == "video" for s in probe(image).streams):
        raise MediaError(f"{image.name} is not a picture")
    project = Path(req.project) if req.project else tsvc.default_project_path(audio)

    def stage(lo, hi):
        return lambda f, s: progress(lo + (hi - lo) * f, s)

    # 1. lyrics
    recognised, uncertain = False, 0
    have = False
    if project.exists() and req.recognise != "always":
        with Project.open(project) as p:
            have = any(s.text_ja.strip() for s in p.segments())
    if not have:
        from .lyrics import analyze
        tsvc.transcribe(tsvc.TranscribeRequest(media=audio, project=project, preset="lyrics",
                                               stream_index=req.stream_index), stage(0.0, 0.45), cancel)
        res = analyze(project, "accurate" if req.second_hearing else None, stage(0.45, 0.6), cancel)
        recognised, uncertain = True, res.uncertain
    else:
        with Project.open(project) as p:
            uncertain = sum(1 for s in p.segments() if any(f.get("code") == "uncertain_lyric" for f in s.flags))
    if cancel is not None and cancel.is_set():
        raise Cancelled()
    aligned = None
    if req.lyrics_text and req.lyrics_text.strip():
        from .lyric_align import align_lyrics
        al = align_lyrics(project, req.lyrics_text, stage(0.6, 0.64), cancel)
        aligned = {"matched": al.matched, "estimated_lines": al.guessed, "fine_timed": al.refined,
                   "fine_timing_error": al.fine_timing_error, "unlisted": al.unlisted}
        uncertain = al.guessed
    # 2. English
    translated = 0
    if "en" in req.lines:
        from . import translate as trsvc
        progress(0.6, "translating the lyrics")
        tr = trsvc.translate_project(trsvc.TranslateRequest(project=project, model=req.translator, names="off"),
                                     stage(0.6, 0.7), cancel)
        translated = tr.translated
    # 3. subtitles, 4. picture and video
    work = Path(tempfile.mkdtemp(prefix="kotowanko-lyricvideo-"))
    tmp = dest.with_name(f".{dest.stem}.kotowanko-tmp{dest.suffix}")
    ok = False
    try:
        with Project.open(project) as p:
            text, shown = lyric_ass(p, tuple(req.lines), req.size)
            n_lines = sum(1 for s in p.segments() if s.text_ja.strip())
        if not shown:
            raise MediaError("no lyrics were recognised in this song (is it instrumental?)")
        subs = work / "lyrics.ass"
        subs.write_text(text, encoding="utf-8")
        bg = work / "background.png"
        progress(0.7, "preparing the picture")
        run_ffmpeg(["-i", str(image), "-frames:v", "1", "-filter_complex", background_filter(req.size),
                    "-y", str(bg)], None, None, cancel, stage="preparing the picture")
        if not bg.is_file():
            raise MediaError(f"could not read the picture {image.name}")
        total = float(info.duration or 0) or _duration(audio)
        a_index = f"1:a:{req.stream_index}" if req.stream_index is not None else "1:a:0"
        stream = next((s for s in info.audio_streams() if req.stream_index in (None, s.type_index)), None)
        codec = (stream.codec or "") if stream else ""
        copy = codec in ("aac", "mp3") or (dest.suffix.lower() == ".mkv" and codec not in ("", "pcm_s16le",
                                                                                           "pcm_s24le"))
        acodec = ["-c:a", "copy"] if copy else ["-c:a", "aac", "-b:a", "256k"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        args = ["-loop", "1", "-framerate", str(req.fps), "-i", str(bg), "-i", str(audio),
                "-map", "0:v:0", "-map", a_index, "-t", f"{total:.3f}",
                "-vf", f"subtitles=filename={_filter_path(subs)},format=yuv420p",
                "-c:v", "libx264", "-preset", "medium", "-tune", "stillimage", "-crf", "20", "-r", str(req.fps),
                *acodec, "-map_metadata", "1"]
        if dest.suffix.lower() == ".mp4":
            args += ["-movflags", "+faststart"]
        args += ["-y", str(tmp)]
        run_ffmpeg(args, total, stage(0.72, 0.97), cancel, stage="rendering the video")
        progress(0.97, "checking the video")
        ok, detail, checks = _verify(tmp, bg, total, shown, _duration, _streams, _gray_frame, _diff)
        if not ok:
            raise MediaError("the lyrics video failed its check: " + detail)
    finally:
        _finish(tmp, dest, ok)
        shutil.rmtree(work, ignore_errors=True)
    progress(1.0, "done")
    return LyricVideoResult(dest.resolve(), project, n_lines, uncertain, translated, aligned, recognised, ok, detail,
                            checks, round(time.monotonic() - t0, 1))


def _verify(out: Path, bg: Path, total: float, shown: list[tuple[float, float]], _duration, _streams,
            _gray_frame, _diff) -> tuple[bool, str, dict]:
    checks: dict = {}
    d = _duration(out)
    checks["duration_s"] = (round(total, 3), round(d, 3))
    if abs(d - total) > 0.5:
        return False, f"length {d:.2f}s differs from the song's {total:.2f}s", checks
    kinds = [s.get("codec_type") for s in _streams(out)]
    if kinds.count("video") != 1 or kinds.count("audio") != 1:
        return False, f"streams {kinds}, expected one video and one audio", checks
    import subprocess
    from ..media.probe import require_tool
    r = subprocess.run([require_tool("ffmpeg"), "-nostdin", "-v", "error", "-i", str(bg), "-vf",
                        "scale=320:180,format=gray", "-f", "rawvideo", "-"], capture_output=True)
    plain = r.stdout if r.returncode == 0 and len(r.stdout) == 320 * 180 else None
    spans = sorted(shown)
    mids = sorted({round((a + b) / 2, 2) for a, b in spans if b - a > 0.6 and (a + b) / 2 < d - 0.5})
    picks = [mids[len(mids) * k // 5] for k in range(1, 5)] if len(mids) >= 5 else mids
    gaps = [round((x[1] + y[0]) / 2, 2) for x, y in zip(spans, spans[1:]) if y[0] - x[1] > 1.5]
    if spans and spans[0][0] > 1.5:
        gaps.insert(0, round(spans[0][0] / 2, 2))
    with_lyrics, between = [], None
    if plain:
        for t in picks:
            f = _gray_frame(out, t)
            if f:
                with_lyrics.append(round(_diff(plain, f), 2))
        if gaps:
            f = _gray_frame(out, gaps[len(gaps) // 2])
            if f:
                between = round(_diff(plain, f), 2)
    checks["frame_diff_with_lyrics"] = with_lyrics
    checks["frame_diff_between_lines"] = between
    floor = max(2.0, 2.5 * between) if between is not None else 2.0
    if with_lyrics and sum(x >= floor for x in with_lyrics) * 2 <= len(with_lyrics):
        return False, f"lyrics not clearly visible in sampled frames ({with_lyrics}, between lines {between})", checks
    detail = f"length matches the song ({d:.1f} s), lyrics visible in {sum(x >= floor for x in with_lyrics)}" \
             f" of {len(with_lyrics)} sampled frames"
    if between is not None:
        detail += f", plain background between lines (difference {between})"
    return True, detail, checks
