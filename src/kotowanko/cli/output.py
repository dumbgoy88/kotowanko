"""Commands: export, mux, burn, romanize."""

from __future__ import annotations

import signal
import sys
from pathlib import Path

from ..media.extract import Cancelled
from ..media.probe import MediaError
from ..project.store import Project, ProjectError
from ..services import export as export_svc
from .common import (
    EXIT_CANCEL,
    EXIT_ERR,
    EXIT_MISSING,
    EXIT_OK,
    EXIT_VERIFY,
    _cancel_on_sigint,
    _print,
    _progress_printer,
)


def cmd_export(args) -> int:
    langs = [l.strip() for l in args.languages.split(",") if l.strip()]
    results = []
    with Project.open(args.project) as proj:
        sources = proj.sources()
        sid = sources[0]["id"] if len(sources) == 1 else None
        for lang in langs:
            if args.output and len(langs) == 1:
                dest = Path(args.output)
            else:
                base = Path(args.output_dir) if args.output_dir else Path(args.project).resolve().parent
                dest = base / export_svc.default_name(proj, sid, lang, args.format)
            results.append(export_svc.export(proj, args.format, dest, lang, sid, overwrite=args.overwrite,
                                             timestamps=args.timestamps,
                                             timing=export_svc.DisplayTiming.off() if args.raw_timing else None,
                                             layout=args.layout).to_json())
    if args.json:
        _print(args, results)
    else:
        for r in results:
            print(f"{r['path']}: {r['events']} events, {'verified' if r['verified'] else 'VERIFY FAILED'} — {r['detail']}")
    return EXIT_OK if all(r["verified"] for r in results) else EXIT_VERIFY


def _media_project(args) -> tuple[Path, Path]:
    from ..services.transcribe import default_project_path
    media = Path(args.media).resolve()
    project = Path(args.project) if args.project else default_project_path(media)
    return media, project


def _export_tracks(project: Path, languages: list[str], fmt: str, workdir: Path, layout: str = "top") -> list[Path]:
    from ..services.video import export_tracks
    return export_tracks(project, languages, fmt, workdir, layout)


def cmd_mux(args) -> int:
    import tempfile

    from ..services import video as V
    media, project = _media_project(args)
    langs = [l.strip() for l in args.languages.split(",") if l.strip()]
    if langs and not project.exists():
        print(f"no project for {media.name} (run `kotowanko subtitle` first, or pass --project)", file=sys.stderr)
        return EXIT_MISSING
    dest = Path(args.output) if args.output else media.with_name(media.stem + ".kotowanko.mkv")
    work = Path(tempfile.mkdtemp(prefix="kotowanko-mux-"))
    cancel, previous = _cancel_on_sigint()
    try:
        tracks = []
        for lang, path in zip(langs, _export_tracks(project, langs, args.format, work) if langs else []):
            code, title = V.track_for(lang)
            tracks.append(V.SubTrack(path, code, title))
        for spec in args.subs:
            parts = spec.split(":")
            tracks.append(V.SubTrack(Path(parts[0]), parts[1] if len(parts) > 1 else "und",
                                     parts[2] if len(parts) > 2 else ""))
        if 1 <= args.default <= len(tracks):
            tracks[args.default - 1].default = True
        res = V.mux(media, tracks, dest, overwrite=args.overwrite, keep_existing=not args.replace_subs,
                    deep=not args.quick, progress=_progress_printer(args), cancel=cancel)
    except Cancelled:
        _print(args, {"ok": False, "cancelled": True}, "cancelled (nothing was written)")
        return EXIT_CANCEL
    except (FileExistsError, MediaError, ProjectError) as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_ERR
    finally:
        signal.signal(signal.SIGINT, previous)
        import shutil
        shutil.rmtree(work, ignore_errors=True)
    _print(args, res.to_json(), f"✓ {res.path}\n  {res.detail}")
    return EXIT_OK if res.verified else EXIT_VERIFY


def cmd_burn(args) -> int:
    import tempfile

    from ..services import video as V
    media, project = _media_project(args)
    dest = Path(args.output) if args.output else media.with_name(
        f"{media.stem}.burned-{args.language.replace('+', '-')}.mkv")
    work = Path(tempfile.mkdtemp(prefix="kotowanko-burn-subs-"))
    cancel, previous = _cancel_on_sigint()
    try:
        if args.subs:
            subs = Path(args.subs)
        else:
            if not project.exists():
                print(f"no project for {media.name} (run `kotowanko subtitle` first, or pass --project)",
                      file=sys.stderr)
                return EXIT_MISSING
            subs = _export_tracks(project, [args.language], "ass", work, args.layout)[0]
        res = V.burn(media, subs, dest, overwrite=args.overwrite, encoder=args.encoder, quality=args.quality,
                     audio=args.audio, progress=_progress_printer(args), cancel=cancel)
    except Cancelled:
        _print(args, {"ok": False, "cancelled": True}, "cancelled (nothing was written)")
        return EXIT_CANCEL
    except (FileExistsError, MediaError, ProjectError) as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_ERR
    finally:
        signal.signal(signal.SIGINT, previous)
        import shutil
        shutil.rmtree(work, ignore_errors=True)
    _print(args, res.to_json(), f"✓ {res.path}\n  {res.detail}")
    return EXIT_OK if res.verified else EXIT_VERIFY


def cmd_romanize(args) -> int:
    from ..japanese import morph
    from ..japanese.romaji import Options
    from ..services import importer
    from ..services import romanize as rz
    ok, where = morph.available()
    if not ok:
        print(f"kotowanko: error: morphology unavailable: {where}", file=sys.stderr)
        return EXIT_MISSING
    opt = Options(system=args.system, long_vowels=args.long_vowels, capitalize=not args.no_capitalize,
                  hyphenate_honorifics=not args.no_hyphen)
    lang = args.kana or "romaji"
    src = args.input
    if src == "-" or args.text:
        text = args.text if args.text else sys.stdin.read()
        out = rz.kana_text(text, lang) if args.kana else rz.romanize_text(text, opt)
        _print(args, {"text": text, lang: out, "options": opt.__dict__}, out)
        return EXIT_OK
    if src.endswith(".koto"):
        project = Path(src)
        if not project.is_file():
            raise FileNotFoundError(f"project not found: {project}")
        base_dir = project.resolve().parent
    else:
        path = Path(src)
        if not path.is_file():
            raise FileNotFoundError(f"not found: {path}")
        project = importer.import_file(path, Path(args.project) if args.project else None, args.encoding).project
        base_dir = path.resolve().parent
    info = rz.romanize_project(project, opt, force=args.force)
    fmt = args.format or ("txt" if src.endswith((".txt", ".text")) else "srt")
    with Project.open(project) as proj:
        sources = proj.sources()
        sid = sources[0]["id"] if len(sources) == 1 else None
        dest = Path(args.output) if args.output else (
            (Path(args.output_dir) if args.output_dir else base_dir) / export_svc.default_name(proj, sid, lang, fmt))
        res = export_svc.export(proj, fmt, dest, lang, sid, overwrite=args.overwrite).to_json()
    out = {"project": str(project), **info, "export": res}
    _print(args, out, f"{info['romanized']} line(s) romanized ({opt.system}, {opt.long_vowels}); "
                      f"{info['locked_kept']} locked kept\nexported  {res['path']}  "
                      f"{'verified' if res['verified'] else 'VERIFY FAILED'}: {res['detail']}")
    return EXIT_OK if res["verified"] else EXIT_VERIFY
