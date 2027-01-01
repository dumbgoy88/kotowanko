"""Commands: lyrics, lyric-video."""

from __future__ import annotations

import signal
import sys
from fractions import Fraction
from pathlib import Path

from ..media.extract import Cancelled
from ..services import transcribe as tsvc
from ..timebase import parse_clock
from .common import EXIT_CANCEL, EXIT_MISSING, EXIT_OK, EXIT_USAGE, _cancel_on_sigint, _print, _progress_printer


def cmd_lyrics(args) -> int:
    from ..services.lyrics import analyze
    target = Path(args.target)
    cancel, previous = _cancel_on_sigint()
    try:
        if target.suffix != ".koto":
            media = target.resolve()
            project = Path(args.project) if args.project else tsvc.default_project_path(media)
            tsvc.transcribe(tsvc.TranscribeRequest(
                media=media, project=project, preset="lyrics-en" if args.language == "en" else "lyrics",
                start=parse_clock(args.start) if args.start else Fraction(0),
                end=parse_clock(args.end) if args.end else None, stream_index=args.stream),
                _progress_printer(args), cancel)
        else:
            project = target
        if args.language == "en":
            from ..services import english_song
            res = english_song.analyze(project, _progress_printer(args), cancel)
        else:
            res = analyze(project, not args.no_second, _progress_printer(args), cancel)
    except Cancelled:
        return EXIT_CANCEL
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_MISSING
    finally:
        signal.signal(signal.SIGINT, previous)
    _print(args, res.to_json(), f"{res.lines} lyric line(s): {res.uncertain} uncertain (left unresolved, with "
                                f"alternatives), {res.repeats} repeated passage(s) · {res.elapsed_s} s\n"
                                f"Karaoke: kotowanko export {project} --format ass --languages karaoke")
    return EXIT_OK


def cmd_lyric_video(args) -> int:
    from ..english.song_text import language_of
    from ..services.lyric_video import ENGLISH_LINES, LINES, LyricVideoRequest, make_lyric_video, video_path
    from ..services.youtube import is_link
    lyrics = Path(args.lyrics).read_text(encoding="utf-8") if args.lyrics else None
    language = args.language or language_of(lyrics or "") or "ja"
    known = ENGLISH_LINES if language == "en" else LINES
    lines = known if args.lines is None else tuple(x.strip() for x in args.lines.split(",") if x.strip())
    if not lines or not set(lines) <= {*known, *(() if language == "en" else ("ja",))} or \
            (language == "en" and "karaoke" not in lines):
        print("kotowanko: --lines takes karaoke, or karaoke,next, for an English song" if language == "en" else
              f"kotowanko: --lines takes some of {', '.join(LINES)} (or ja instead of karaoke)", file=sys.stderr)
        return EXIT_USAGE
    try:
        w, h = (int(x) for x in args.size.lower().split("x"))
    except ValueError:
        print("kotowanko: --size looks like 1920x1080", file=sys.stderr)
        return EXIT_USAGE
    from ..translate.hosted import HOSTED, split_id
    if args.model and split_id(args.model):
        print(f"Sending the lyrics to {HOSTED[split_id(args.model)[0]]} for the English.", file=sys.stderr)
    song, background = (x if not x or is_link(x) else Path(x) for x in (args.song, args.background))
    dest = Path(args.output) if args.output else None if is_link(song) else video_path(song, not args.no_singer)
    req = LyricVideoRequest(song, background, dest, singer=not args.no_singer,
                            project=Path(args.project) if args.project else None,
                            language=language, lines=lines, size=(w, h), fps=args.fps, second_hearing=not args.no_second,
                            translator=args.model, recognise="always" if args.again else "if-needed",
                            overwrite=args.overwrite,
                            lyrics_text=lyrics, subtitles=not args.no_subtitles)
    cancel, previous = _cancel_on_sigint()
    try:
        res = make_lyric_video(req, _progress_printer(args), cancel)
    except Cancelled:
        return EXIT_CANCEL
    finally:
        signal.signal(signal.SIGINT, previous)
    for given, used in ((song, res.song_file), (background, res.background_file)):
        if is_link(given):
            print(f"fetched from YouTube: {used}", file=sys.stderr)
    if res.lyrics_note:
        print(res.lyrics_note, file=sys.stderr)
    if res.aligned:
        print(f"{'subtitles' if res.lyrics_note else 'pasted lyrics'}: {res.aligned['matched']:.0%} of their sounds heard, "
              f"{res.aligned['estimated_lines']} line(s) timed by estimate (flagged)"
              + (f", {res.aligned['fine_timed']} timed syllable by syllable" if res.aligned.get("fine_timed") else "")
              + (f"; karaoke aligner failed: {res.aligned['fine_timing_error']}"
                 if res.aligned.get("fine_timing_error") else ""), file=sys.stderr)
        for m in res.aligned.get("unlisted") or []:
            print(f"sung but not in {'the subtitles' if res.lyrics_note else 'your lyrics'}: {_mmss(m['start'])}–{_mmss(m['end'])} (heard: {m['heard']}); "
                  "add the missing lines and run again", file=sys.stderr)
    if res.timing_error:
        print(f"the lines could not be timed more precisely: {res.timing_error}", file=sys.stderr)
    _print(args, res.to_json(), f"{res.dest}\n{res.lines} lyric line(s), {res.uncertain} uncertain "
                                f"(fix them in the editor: {res.project}, then run again) · {res.elapsed_s} s\n"
                                f"checked: {res.detail}" + (f"\n{res.background}" if res.background else ""))
    return EXIT_OK


def _mmss(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"
