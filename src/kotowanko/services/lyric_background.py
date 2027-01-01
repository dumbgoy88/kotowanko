"""What is behind the lyrics of a lyrics video: a picture, or a video that plays along with the song.

A video's own sound is never used. When the song can be heard in it (a music video, an episode with the opening), it is
started so that both run together; ``theme_songs`` finds the place by audio fingerprint. Otherwise it starts at its
beginning. One that is too short repeats, or, when only the last bit is missing, its last picture stays.

Both are fitted over a blurred, darkened copy of themselves (any aspect ratio) and get a soft shade behind the lyrics.
The files are only read.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from ..media.probe import MediaError, MediaInfo, probe

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".avif", ".jxl"}
COVERS = 0.9  # a video that plays for this much of the song is not repeated: its first and last pictures stay
FILLS = 0.04  # a video this close to the frame's shape is cropped to fill it: no thin blurred bars
RATES = [Fraction(24000, 1001), Fraction(24), Fraction(25), Fraction(30000, 1001), Fraction(30), Fraction(50),
         Fraction(60000, 1001), Fraction(60)]


@dataclass
class Background:
    path: Path
    info: MediaInfo
    video: dict | None  # the stream that moves; None: a still picture
    start: float = 0.0  # where in the video the song starts; below 0: the song starts first
    repeat: bool = False
    lined_up: bool = False  # the song was found in the video

    @property
    def fps(self) -> Fraction:
        """The video's own frame rate, so that it plays as smoothly as it was made."""
        rate = _fraction(self.video and self.video.get("avg_frame_rate"))
        near = min(RATES, key=lambda r: abs(r - rate))
        return near if abs(near - rate) < near / 100 else Fraction(60 if rate > 30 else 30)

    def describe(self) -> str:
        """What was done with a video, for the user; "" for a picture."""
        if self.video is None:
            return ""
        out = []
        if self.lined_up:
            at = round(self.start)
            out.append("The song was found in the video, so they run together"
                       + (f" (the video from {at // 60}:{at % 60:02d} on)." if at > 0 and not self.repeat else "."))
        if self.repeat:
            out.append("The video is shorter than the song, so it repeats.")
        return " ".join(out)


def _fraction(text) -> Fraction:
    try:
        return Fraction(text or 0)
    except (ValueError, ZeroDivisionError):
        return Fraction(0)


def moving(info: MediaInfo) -> dict | None:
    """The video in a file, or None: a song (its cover is no video) or a still picture."""
    if float(info.duration or 0) < 0.5:
        return None
    return next((s for s in info.raw["streams"] if s.get("codec_type") == "video" and s.get("nb_frames") != "1"
                 and not (s.get("disposition") or {}).get("attached_pic")), None)


def open_background(path: Path) -> Background:
    info = probe(path)
    if not any(s.kind == "video" for s in info.streams):
        raise MediaError(f"{path.name} is not a picture or a video")
    return Background(path, info, moving(info))


def song_picture(song: Path) -> Path | None:
    """What comes with a song: its own video (the song itself, then), a cover beside it, or the one inside the file
    (the song itself again: its picture is read like a video's first frame)."""
    try:
        info = probe(song)
        if moving(info):
            return song
        beside = sorted((f for f in song.parent.iterdir() if f.suffix.lower() in IMAGE_SUFFIXES),
                        key=lambda f: f.name.lower())
        # only pictures named as the album's or the song's: a folder of downloads is full of others
        for stem in (song.stem.lower(), "cover", "folder", "front", "album"):
            if found := next((f for f in beside if f.stem.lower() == stem), None):
                return found
        return song if any((s.get("disposition") or {}).get("attached_pic") for s in info.raw["streams"]) else None
    except (OSError, MediaError):
        return None


def fit_to_song(bg: Background, song: MediaInfo, total: float) -> None:
    """Where the video starts and whether it repeats."""
    if bg.video is None:
        return
    if bg.path != song.path and bg.info.audio_streams():
        from . import theme_songs
        at = theme_songs.find(song.path, bg.path)
        if at is not None:  # fingerprints count from the first sound, a file from its first stream
            bg.start = at + float(bg.info.stream_offset(bg.info.audio_streams()[0])
                                  - song.stream_offset(song.audio_streams()[0]))
            bg.lined_up = True
    length = float(bg.info.duration)
    plays = min(total, length - bg.start) - max(0.0, -bg.start)
    bg.repeat = bg.path != song.path and plays < COVERS * total
    if bg.repeat and bg.start < 0:  # repeating from the song's first moment, and still in step where the two match
        bg.start %= length


# --- filters ------------------------------------------------------------------------------------

def _shaded(size: tuple[int, int], fmt: str) -> str:
    """The end of a filter: a soft shade behind the lyrics, darker towards the bottom. Its input is the frame. The
    shade is a single picture, which ``overlay`` keeps."""
    w, h = size
    band = round(h * 0.45)
    return (f"[bare];color=c=black:s={w}x{band}:r=1:d=1,format=rgba,geq=r=0:g=0:b=0:a='105*pow(Y/H,1.1)'[shade];"
            f"[bare][shade]overlay=0:{h - band}:format={fmt}")


def picture_filter(size: tuple[int, int]) -> str:
    """Any picture → WxH: fitted over a blurred, darkened fill of itself, darker towards the bottom."""
    w, h = size
    return (f"[0:v]split=2[a][b];"
            f"[a]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},boxblur=40:3,"
            f"eq=brightness=-0.18:saturation=0.8[bg];"
            f"[b]scale={w}:{h}:force_original_aspect_ratio=decrease[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2:format=gbrp{_shaded(size, 'gbrp')},format=rgb24")


def _shown_size(video: dict) -> tuple[float, float]:
    """Width and height as displayed: pixels need not be square, and a phone's video is stored on its side."""
    w, h = int(video.get("width") or 16), int(video.get("height") or 9)
    wide = float(_fraction(str(video.get("sample_aspect_ratio") or "1:1").replace(":", "/")) or 1)
    turned = any(round(abs(float(d.get("rotation") or 0))) % 180 == 90 for d in video.get("side_data_list") or [])
    return (h, w * wide) if turned else (w * wide, h)


def video_input(bg: Background) -> list[str]:
    """FFmpeg's input arguments for the video."""
    return [*(["-stream_loop", "-1"] if bg.repeat else []), *(["-ss", f"{bg.start:.3f}"] if bg.start > 0 else []),
            "-i", str(bg.path)]


def video_filter(bg: Background, size: tuple[int, int], fps: Fraction) -> str:
    """The video of input 0 → WxH from the song's first moment on, as a picture is shown. No output label."""
    w, h = size
    sw, sh = _shown_size(bg.video)
    # without a mark FFmpeg takes any video for a DVD's colours
    hd = "setparams=colorspace=bt709," if int(bg.video.get("height") or 0) >= 720 and \
        bg.video.get("color_space") in (None, "unknown") else ""
    out = (f"[0:{bg.video['index']}]bwdif=mode=send_frame:deint=interlaced,{hd}fps={fps}:start_time=0,"
           + (f"tpad=start_duration={-bg.start:.3f}:start_mode=clone," if bg.start < 0 else "")
           + ("" if bg.repeat else "tpad=stop=-1:stop_mode=clone,"))
    to = "out_color_matrix=bt709:out_range=tv"

    def scaled(k: float, by: int = 1) -> str:
        return f"scale={max(2, round(sw * k / by / 2) * 2)}:{max(2, round(sh * k / by / 2) * 2)}:{to},setsar=1"
    fit, fill = sorted((w / sw, h / sh))
    if fill / fit <= 1 + FILLS:
        return out + f"{scaled(fill * 1.0001)},crop='min(iw,{w})':'min(ih,{h})',scale={w}:{h}{_shaded(size, 'yuv420')}"
    small = 8  # blurred at an eighth of the size: it looks the same and costs next to nothing
    sm = f"{w // small // 2 * 2}:{h // small // 2 * 2}"
    return (out + f"split=2[a][b];[a]{scaled(fill * 1.02, small)},crop={sm},boxblur=5:3,"
            f"eq=brightness=-0.18:saturation=0.8,scale={w}:{h},setsar=1[bg];[b]{scaled(fit)}[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2{_shaded(size, 'yuv420')}")
