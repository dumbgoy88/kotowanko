"""A lyrics video from a song and a picture or a video: karaoke Japanese, romaji and English over it, or, for an
English song, sing-along lines that light up syllable by syllable with the next line already in view.

Steps (each reuses what the editor already does):

1. Recognise the song in lyrics mode (vocals separated, second hearing, uncertain lines flagged) into a
   project. If the song's project already has lines, they are used as they are, so lyrics corrected in the
   editor are what the video shows. The subtitles of a YouTube video become the lyrics when they are what is sung
   (``uploaded_lyrics``).
2. Translate lines that have no English yet with the local translator (only when English is shown). With a "vote"
   translator (Best quality) every line one translator wrote is done again.
3. Write an ASS file: the Japanese line fills syllable by syllable (\\kf) from the time each
   character is sung, romaji under it filling the same way, English at the bottom. Lines stack by themselves when
   one wraps. An English song gets two rows that take turns, so the line you read ahead stays where it is when its
   turn comes.
4. Render: the background (``lyric_background``: a picture, drawn once as a PNG, or a video that plays along) with
   the lyrics drawn in, the song's audio (or the song without its singer), length of the song.

The song and the background are files or YouTube links (``youtube`` fetches those first). They are only read. The video is written to a temporary file and renamed only after it
checks out: duration equals the song's, one video and one audio stream, and lyrics are visible at their times
(frames then differ from the same frame of the plain background) but not between lines.
"""

from __future__ import annotations

import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Callable

from ..formats.ass import AssRaw, AssStyle, escape_text, write_ass
from ..media.extract import Cancelled, run_ffmpeg
from ..media.probe import MediaError, probe
from ..project.store import Project
from . import youtube
from .lyric_background import fit_to_song, open_background, picture_filter, song_picture, video_filter, video_input

ProgressFn = Callable[[float, str], None]
LINES = ("karaoke", "romaji", "en")  # what can be shown, top to bottom
ENGLISH_LINES = ("karaoke", "next")  # an English song: the line being sung, and the one after it
LEAD_IN = Fraction(1, 2)  # a line appears up to half a second before it is sung
READ_AHEAD = 2.0  # seconds the first lines after a pause are shown before they are sung
SCREEN_GAP = 5.0  # a pause this long clears the screen
ROW_CHARS = 42  # longer English lines are shown in two parts, each when it is sung
# without these, players take HD video for bt709 while FFmpeg drew it in a DVD's colours
COLOURS = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]


@dataclass
class LyricVideoRequest:
    audio: Path | str  # a file, or a YouTube link (as text)
    background: Path | str | None  # the same: a picture or a video; None: the song's own video or cover (``song_picture``)
    dest: Path | None  # None: ``video_path``, with a number when that is taken
    project: Path | None = None  # default: the song's project in the projects folder
    language: str = "ja"  # what is sung: "ja" or "en"
    lines: tuple[str, ...] | None = None  # default: everything the language can show
    size: tuple[int, int] = (1920, 1080)
    fps: int | None = None  # default: the background video's own; 30 over a picture
    second_hearing: bool = True  # lyrics mode: a second recogniser flags lines it heard differently
    translator: str | None = None  # model id for English (default translator when None)
    singer: bool = True  # False: the sound is the song without its singer, to sing along to
    recognise: str = "if-needed"  # "if-needed" | "always"
    overwrite: bool = False
    stream_index: int | None = None  # as in the file; default: the track the project's lines come from
    lyrics_text: str | None = None  # pasted lyrics: used as the text, only their timing comes from the song
    subtitles: bool = True  # a YouTube video newly heard: its uploader's subtitles are the lyrics, if they are sung


@dataclass
class LyricVideoResult:
    dest: Path
    project: Path
    lines: int
    uncertain: int
    translated: int
    aligned: dict | None  # given lyrics (pasted, or from subtitles): share of their sounds lined up, lines with estimated timing
    recognised: bool
    verified: bool
    detail: str
    checks: dict = field(default_factory=dict)
    elapsed_s: float = 0.0
    language: str = "ja"
    timing_error: str = ""  # why the karaoke aligner could not time the lines (their earlier times are used)
    background: str = ""  # what was done with a background video: lined up with the song, repeated
    song_file: Path | None = None  # what was used: for a link, the file it was fetched to
    background_file: Path | None = None
    lyrics_note: str = ""  # a YouTube video's subtitles: used as the lyrics, or why not

    def to_json(self) -> dict:
        return {k: str(v) if isinstance(v, Path) else v for k, v in self.__dict__.items()}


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
        # nearly as large as the Japanese: many sing from it. 1 of 309 lines wraps at 72, none at 68
        "romaji": AssStyle("Romaji", "Noto Sans", round(68 * s), primary="&H0060D8FF", secondary="&H00FFFFFF",
                           outline=4 * s, bold=1, **common),
        "en": AssStyle("English", "Noto Sans", round(50 * s), primary="&H00B4F0FF", outline=3 * s, italic=1,
                       **common),
    }


def _lead(seg, starts: dict[str, Fraction]) -> str:
    """The wait between a line's appearance and its first syllable, as a tag."""
    lead = round(float(seg.start - starts[seg.id]) * 100)
    return f"{{\\k{lead}}}" if lead > 0 else ""


def lyric_ass(proj: Project, lines: tuple[str, ...], size: tuple[int, int]) -> tuple[str, list[tuple[float, float]]]:
    """The ASS text, and (start, end) in seconds of every lyric shown."""
    from . import romanize as rz
    from .lyrics import karaoke_text, romaji_body, sung_times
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
            if text.strip():  # it fills like the Japanese above it: many sing from the romaji
                body = romaji_body(text.strip(), s.text_ja.strip(), sung_times(proj, s), float(s.start), float(s.end), "kf")
                events.append((starts[s.id], s.end, AssRaw(_lead(s, starts) + body), styles["romaji"].name))
    if "karaoke" in lines:
        for s in segs:
            k = karaoke_text(proj, s)
            if not k:
                continue
            events.append((starts[s.id], s.end, AssRaw(_lead(s, starts) + str(k).replace("{\\k", "{\\kf")),
                           styles["karaoke"].name))
    elif "ja" in lines:
        for s in segs:
            events.append((starts[s.id], s.end, s.text_ja, styles["karaoke"].name))
    for ev in events:
        shown.append((float(ev[0]), float(ev[1])))
    title = proj.get_meta("title") or proj.path.stem
    used = [styles[k] for k in ("en", "romaji", "karaoke") if k in lines or (k == "karaoke" and "ja" in lines)]
    return write_ass(events, used, title=title, play_res=size), shown


# --- English songs ------------------------------------------------------------------------------

@dataclass
class _Row:
    text: str
    times: list[float] | None  # when each character is sung
    start: float
    end: float


def _rows(proj: Project) -> list[_Row]:
    """The song's lines as shown: long ones in parts."""
    from ..english.song_text import breaks
    from .lyrics import sung_times
    out: list[_Row] = []
    for s in proj.segments():
        text = s.text_ja.strip()
        if not text:
            continue
        start, end = float(s.start), float(s.end)
        times = sung_times(proj, s) or [start + (end - start) * i / len(text) for i in range(len(text))]
        cuts, todo = {0, len(text)}, [(0, len(text))]
        while todo:
            a, b = todo.pop()
            if b - a <= ROW_CHARS:
                continue
            good = breaks(text[a:b])
            if not good:
                continue
            at = a + max(good, key=lambda i: min(good[i], 3.0) - 6.0 * abs(i / (b - a) - 0.5))
            cuts.add(at)
            todo += [(a, at), (at, b)]
        marks = sorted(cuts)
        for a, b in zip(marks, marks[1:]):
            part = text[a:b].rstrip()
            stop = times[a + len(part)] if a + len(part) < len(text) else end
            out.append(_Row(part, times[a:a + len(part)], times[a] if a else start, max(stop, times[a] + 0.1)))
    return out


def _on_screen(rows: list[_Row], read_ahead: bool, total: float | None = None) -> list[tuple[float, float, int]]:
    """(appears, goes, place) for every row; place 0 is the upper one, 1 the lower. Two rows take turns: a line
    comes in where the line before last was, while the line in between is sung."""
    out: list[tuple[float, float, int]] = []
    if not read_ahead:
        before = 0.0
        for r in rows:
            out.append((min(max(before, r.start - float(LEAD_IN)), r.start), r.end, 1))
            before = r.end
        return out
    screens: list[list[int]] = []
    for i, r in enumerate(rows):
        if not i or r.start - rows[i - 1].end >= SCREEN_GAP:
            screens.append([])
        screens[-1].append(i)
    cleared = 0.0
    for screen in screens:
        gone: list[float] = []
        first = min(max(cleared, rows[screen[0]].start - READ_AHEAD), rows[screen[0]].start)
        for k, i in enumerate(screen):
            appears = first if k < 2 else min(gone[k - 2], rows[i].start)
            last = k == len(screen) - 1
            goes = max(rows[i].end + (0.6 if last else 0.15), appears + 0.1)
            if k + 2 < len(screen):  # never still there when the next line in its place is due
                goes = max(min(goes, rows[screen[k + 2]].start), rows[i].start + 0.1)
            gone.append(goes)
            out.append((appears, min(goes, total) if total else goes, k % 2))
        cleared = max(gone) + 0.1
    return out


_NARROW, _BROAD = set("iljtfrI.,'’!:;|()[]\"“”- "), set("mwMW@—")


def _width(text: str) -> float:
    """Roughly how wide a line is in Noto Sans Bold, in ems."""
    return sum(0.33 if c in _NARROW else 0.95 if c in _BROAD else 0.69 if c.isupper() else 0.61 for c in text)


def english_ass(proj: Project, lines: tuple[str, ...], size: tuple[int, int],
                total: float | None = None) -> tuple[str, list[tuple[float, float]]]:
    """The ASS text for an English song, and (start, end) in seconds of every line shown."""
    from .lyrics import karaoke_body
    s = size[1] / 1080
    font, margin = round(100 * s), round(90 * s)
    look = dict(primary="&H0060D8FF", secondary="&H00FFFFFF", outline=4 * s, shadow=2 * s, back="&H96000000", bold=1,
                alignment=2, margin_l=margin, margin_r=margin)
    styles = [AssStyle("Upper", "Noto Sans", font, margin_v=round(200 * s), **look),
              AssStyle("Lower", "Noto Sans", font, margin_v=round(80 * s), **look)]
    rows = _rows(proj)
    events, shown = [], []
    for r, (appears, goes, place) in zip(rows, _on_screen(rows, "next" in lines, total)):
        lead = round((r.start - appears) * 100)
        em = font * 0.734  # an ASS font size counts the whole line height; Noto Sans letters are this much of it
        fit = min(1.0, (size[0] - 2 * margin) / (_width(r.text) * em))
        body = (f"{{\\fad({150 if lead >= 15 else 0},100)}}" + (f"{{\\fs{round(font * fit)}}}" if fit < 1 else "")
                + (f"{{\\k{lead}}}" if lead > 0 else "")
                + karaoke_body(r.text, r.times, r.start, r.end, english=True, tag="kf"))
        events.append((Fraction(appears).limit_denominator(1000), Fraction(goes).limit_denominator(1000),
                       AssRaw(body), styles[place].name, place))
        shown.append((appears, goes))
    return write_ass(events, styles, title=proj.get_meta("title") or proj.path.stem, play_res=size), shown


def _filter_path(p: Path) -> str:
    from .video import _filter_path as fp
    return fp(p)


# --- run ----------------------------------------------------------------------------------------

def video_path(song: Path, singer: bool = True) -> Path:
    """The name offered for a song's video, beside the song. One with and one without the singer do not replace each
    other."""
    return song.with_name(f"{youtube.title(song)} ({'lyrics' if singer else 'sing along'}).mp4")


def _fetch_links(req: LyricVideoRequest, progress: ProgressFn, cancel) -> tuple[LyricVideoRequest, ProgressFn]:
    """The request with files in place of YouTube links, and the progress for the rest of the work."""
    links = {k: str(getattr(req, k)) for k in ("audio", "background") if youtube.is_link(getattr(req, k))}
    files = {}
    share = 0.1
    for i, (k, link) in enumerate(links.items()):
        files[k] = youtube.fetch(link, lambda f, s, i=i: progress(share * (i + f), s), cancel)
    done = share * len(links)
    return replace(req, **files), lambda f, s: progress(done + (1 - done) * f, s)


def make_lyric_video(req: LyricVideoRequest, progress: ProgressFn | None = None,
                     cancel: threading.Event | None = None) -> LyricVideoResult:
    from . import transcribe as tsvc, variants
    from .video import _duration, _finish
    progress = progress or (lambda f, s: None)
    t0 = time.monotonic()
    # everything that can be wrong with the request, before anything is fetched
    dest = Path(req.dest) if req.dest else None
    if dest and dest.suffix.lower() not in (".mp4", ".mkv"):
        raise MediaError("the lyrics video is written as .mp4 or .mkv")
    if dest and dest.exists() and not req.overwrite:
        raise FileExistsError(f"{dest} exists (choose overwrite to replace it)")
    english = req.language == "en"
    lines = tuple(req.lines if req.lines is not None else ENGLISH_LINES if english else LINES)
    if not lines or not set(lines) <= (set(ENGLISH_LINES) if english else {*LINES, "ja"}) \
            or (english and "karaoke" not in lines):
        raise ValueError(f"lines must be some of {', '.join(ENGLISH_LINES if english else LINES)}")
    if not req.singer and variants.backing_separator() is None:
        raise RuntimeError("removing the singer needs a vocal separation pack (Models page → Data packs)")
    req, progress = _fetch_links(req, progress, cancel)
    audio = Path(req.audio).resolve()
    behind = Path(req.background).resolve() if req.background else song_picture(audio)
    if behind is None:
        raise MediaError(f"{audio.name} has no cover, in the file or beside it: choose a picture or a video")
    if dest is None:
        dest = offered = video_path(audio, req.singer)
        n = 1
        while dest.exists() and not req.overwrite:
            n += 1
            dest = offered.with_stem(f"{offered.stem} {n}")
    if dest.resolve() in (audio, behind):
        raise FileExistsError("refusing to overwrite the song or its background")
    info = probe(audio)
    if not info.audio_streams():
        raise MediaError(f"{audio.name} has no audio")
    bg = open_background(behind)
    project = Path(req.project) if req.project else tsvc.default_project_path(audio)

    def stage(lo, hi):
        return lambda f, s: progress(lo + (hi - lo) * f, s)

    # 1. lyrics
    recognised, uncertain, timing_error = False, 0, ""
    have = other = False
    if project.exists() and req.recognise != "always":
        with Project.open(project) as p:
            segs = [s for s in p.segments() if s.text_ja.strip()]
            # a song heard in the other language before (the wrong one was chosen) is heard again
            other = bool(segs) and req.language != language_of_lines(segs)
            have = bool(segs) and not other
    given, lyrics_note = req.lyrics_text if req.lyrics_text and req.lyrics_text.strip() else None, ""
    if not have:
        from .lyrics import analyze
        tsvc.transcribe(tsvc.TranscribeRequest(media=audio, project=project,
                                               preset="lyrics-en" if english else "lyrics",
                                               stream_index=req.stream_index, allow_fewer=other),
                        stage(0.0, 0.45), cancel)
        recognised = True
        if not given and req.subtitles:
            from .uploaded_lyrics import pick
            if found := pick(project, youtube.subtitles(audio, req.language), req.language):
                given, lyrics_note = found.lines, found.note
        if not english:
            heard = analyze(project, req.second_hearing, stage(0.45, 0.6), cancel,
                            fine_timing=not given)
            uncertain, timing_error = heard.uncertain, heard.fine_timing_error
        elif not given:
            from . import english_song
            heard = english_song.analyze(project, stage(0.45, 0.6), cancel)
            uncertain, timing_error = heard.uncertain, heard.fine_timing_error
    else:
        with Project.open(project) as p:
            uncertain = sum(1 for s in p.segments() if any(f.get("code") == "uncertain_lyric" for f in s.flags))
        if english and not given:  # lines corrected in the editor are timed again
            from . import english_song
            again = english_song.retime(project, stage(0.3, 0.6), cancel)
            timing_error = again.fine_timing_error if again else ""
        elif not given:
            from .lyrics import retime
            try:
                retime(project, stage(0.3, 0.6), cancel)
            except (RuntimeError, OSError, ValueError) as e:  # a video with the times there are beats none
                timing_error = (str(e).splitlines() or [type(e).__name__])[0][:300]
    if cancel is not None and cancel.is_set():
        raise Cancelled()
    aligned = None
    if given:
        from .lyric_align import align_lyrics
        al = align_lyrics(project, given, stage(0.6, 0.64), cancel, req.language)
        aligned = {"matched": al.matched, "estimated_lines": al.guessed, "fine_timed": al.refined,
                   "fine_timing_error": al.fine_timing_error, "unlisted": al.unlisted}
        uncertain = al.guessed
    # 2. English
    translated = 0
    if "en" in lines and not english:
        progress(0.6, "translating the lyrics")
        translated = _translate(project, req.translator, stage(0.6, 0.7), cancel)
    # 3. subtitles, 4. picture and video
    work = Path(tempfile.mkdtemp(prefix="kotowanko-lyricvideo-"))
    tmp = dest.with_name(f".{dest.stem}.kotowanko-tmp{dest.suffix}")
    ok = False
    try:
        with Project.open(project) as p:
            text, shown = english_ass(p, lines, req.size, float(info.duration or 0) or None) if english else \
                lyric_ass(p, lines, req.size)
            n_lines = sum(1 for s in p.segments() if s.text_ja.strip())
            heard = next((s.stream_index for s in p.segments() if s.text_ja.strip()), None)
        if not shown:
            raise MediaError("no lyrics were recognised in this song (is it instrumental?)")
        subs = work / "lyrics.ass"
        subs.write_text(text, encoding="utf-8")
        total = float(info.duration or 0) or _duration(audio)
        stream = next((s for i in (req.stream_index, heard) for s in info.audio_streams() if s.index == i),
                      None) or info.default_audio()
        sound, a_index, codec = audio, f"1:{stream.index}", stream.codec or ""
        if not req.singer:
            progress(0.7, "taking the singer out")
            sound = variants.backing_track(info, stream, work / "backing.wav", stage(0.7, 0.75), cancel)
            a_index, codec = "1:a:0", ""
        copy = codec in ("aac", "mp3") or (dest.suffix.lower() == ".mkv" and codec not in ("", "pcm_s16le",
                                                                                           "pcm_s24le"))
        acodec = ["-c:a", "copy"] if copy else ["-c:a", "aac", "-b:a", "256k"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        fps = Fraction(req.fps) if req.fps else bg.fps if bg.video else Fraction(30)
        if bg.video:
            progress(0.75, "looking for the song in the video")
            fit_to_song(bg, info, total)
            source, plain = video_input(bg), video_filter(bg, req.size, fps)
        else:
            still = work / "background.png"
            run_ffmpeg(["-i", str(bg.path), "-frames:v", "1", "-filter_complex", picture_filter(req.size), "-y",
                        str(still)], None, None, cancel, stage="preparing the picture")
            if not still.is_file():
                raise MediaError(f"could not read the picture {bg.path.name}")
            source, plain = ["-loop", "1", "-framerate", str(fps), "-i", str(still)], \
                "[0:v]scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"
        # the same run writes small copies of a few frames without the lyrics, to check the video against ("trim": the
        # background is endless, and after the last of those frames nothing else would stop it)
        frames, between = _frames_to_check(shown, total, fps)
        small = work / "plain.gray"
        pick = "+".join(f"eq(n\\,{n})" for n in [*frames, *between])
        args = [*source, "-i", str(sound), "-filter_complex",
                f"{plain},trim=end={total:.3f},split=2[p][q];"
                f"[p]subtitles=filename={_filter_path(subs)},format=yuv420p[v];"
                f"[q]select='{pick}',scale=320:180,format=gray[c]",
                "-map", "[c]", "-fps_mode", "passthrough", "-f", "rawvideo", "-y", str(small),
                "-map", "[v]", "-map", a_index, "-t", f"{total:.3f}",
                "-c:v", "libx264", "-preset", "medium", *([] if bg.video else ["-tune", "stillimage"]), "-crf", "20",
                "-r", str(fps), *COLOURS, *acodec, "-map_metadata", "1", "-map_chapters", "-1"]
        if dest.suffix.lower() == ".mp4":
            args += ["-movflags", "+faststart"]
        args += ["-y", str(tmp)]
        run_ffmpeg(args, total, stage(0.75, 0.97), cancel, stage="rendering the video")
        progress(0.97, "checking the video")
        ok, detail, checks = _verify(tmp, small, total, fps, frames, between)
        if not ok:
            raise MediaError("the lyrics video failed its check: " + detail)
    finally:
        _finish(tmp, dest, ok)
        shutil.rmtree(work, ignore_errors=True)
    progress(1.0, "done")
    return LyricVideoResult(dest.resolve(), project, n_lines, uncertain, translated, aligned, recognised, ok, detail,
                            checks, round(time.monotonic() - t0, 1), req.language, timing_error, bg.describe(), audio, behind, lyrics_note)


def _translate(project: Path, model: str | None, progress: ProgressFn, cancel) -> int:
    """English for the lines that have none. A vote (Best quality) also does again what a single translator wrote;
    lines you wrote or approved stay, and so does what the vote wrote before."""
    from ..translate.server import get_model
    from . import translate as trsvc
    vote = None
    if model:
        found = get_model(model)
        vote = found.id if found.kind == "vote" else None
    todo = []
    with Project.open(project) as p:
        for s in p.segments():
            tr = s.translations.get("en") or {}
            if not ((tr.get("text") or "").strip() or tr.get("cont")) or tr.get("stale") or (
                    vote and tr.get("state") == "machine" and tr.get("model") != vote):
                todo.append(s.id)
    if not todo:
        return 0
    return trsvc.translate_project(trsvc.TranslateRequest(
        project=project, model=model, names="off", segment_ids=todo, force=bool(vote)), progress, cancel).translated


def language_of_lines(segs: list) -> str:
    """What a song's lines are sung in. Most lines decide: a Japanese song has English ones, and a line added by hand
    carries no language."""
    return "en" if sum(s.formatting.get("lang") == "en" for s in segs) * 2 > len(segs) else "ja"


def _frames_to_check(shown: list[tuple[float, float]], total: float, fps: Fraction) -> tuple[list[int], list[int]]:
    """Numbers of a few frames with lyrics on them, and of one between lines when there is a pause."""
    spans = sorted(shown)
    mids = sorted({round((a + b) / 2, 2) for a, b in spans if b - a > 0.6 and (a + b) / 2 < total - 0.5})
    picks = [mids[len(mids) * k // 5] for k in range(1, 5)] if len(mids) >= 5 else mids
    busy: list[list[float]] = []  # stretches with any lyric on screen (rows overlap)
    for a, b in spans:
        if busy and a <= busy[-1][1]:
            busy[-1][1] = max(busy[-1][1], b)
        else:
            busy.append([a, b])
    gaps = [round((x[1] + y[0]) / 2, 2) for x, y in zip(busy, busy[1:]) if y[0] - x[1] > 1.5]
    if spans and spans[0][0] > 1.5:
        gaps.insert(0, round(spans[0][0] / 2, 2))
    return sorted({int(t * fps) for t in picks}), [int(t * fps) for t in gaps[len(gaps) // 2:][:1]]


def _verify(out: Path, plain: Path, total: float, fps: Fraction, frames: list[int],
            between: list[int]) -> tuple[bool, str, dict]:
    """``plain``: the background of those frames alone, small and grey, in the order they are played."""
    from .video import _diff, _duration, _gray_frame, _streams
    checks: dict = {}
    d = _duration(out)
    checks["duration_s"] = (round(total, 3), round(d, 3))
    if abs(d - total) > 0.5:
        return False, f"length {d:.2f}s differs from the song's {total:.2f}s", checks
    kinds = [s.get("codec_type") for s in _streams(out)]
    if kinds.count("video") != 1 or kinds.count("audio") != 1:
        return False, f"streams {kinds}, expected one video and one audio", checks
    size, raw = 320 * 180, plain.read_bytes() if plain.is_file() else b""
    differs = {}
    for k, n in enumerate(sorted({*frames, *between})):
        alone, seen = raw[k * size:(k + 1) * size], _gray_frame(out, max(0.0, (n - 0.5) / float(fps)))
        if len(alone) == size and seen:
            differs[n] = round(_diff(alone, seen), 2)
    with_lyrics = [differs[n] for n in frames if n in differs]
    gap = next((differs[n] for n in between if n in differs), None)
    checks["frame_diff_with_lyrics"] = with_lyrics
    checks["frame_diff_between_lines"] = gap
    floor = max(2.0, 2.5 * gap) if gap is not None else 2.0
    if with_lyrics and sum(x >= floor for x in with_lyrics) * 2 <= len(with_lyrics):
        return False, f"lyrics not clearly visible in sampled frames ({with_lyrics}, between lines {gap})", checks
    detail = f"length matches the song ({d:.1f} s), lyrics visible in {sum(x >= floor for x in with_lyrics)}" \
             f" of {len(with_lyrics)} sampled frames"
    if gap is not None:
        detail += f", plain background between lines (difference {gap})"
    return True, detail, checks
