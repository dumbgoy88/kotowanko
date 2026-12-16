"""Command-line interface.  Uses the same services as the GUI.

Exit codes: 0 ok · 1 error · 2 usage · 3 missing resource · 4 verification
failed · 130 cancelled.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
from pathlib import Path

from . import __version__
from .asr import engines, presets
from .media.extract import Cancelled
from .media.probe import MediaError, probe
from .project.store import Project, ProjectError
from .services import export as export_svc
from .services import transcribe as tsvc
from fractions import Fraction

from .timebase import fmt_clock, parse_clock

EXIT_OK, EXIT_ERR, EXIT_USAGE, EXIT_MISSING, EXIT_VERIFY, EXIT_CANCEL = 0, 1, 2, 3, 4, 130


def _print(args, data, human=None) -> None:
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2, default=str))
    elif human is not None:
        print(human)


def _progress_printer(args):
    if args.json or not sys.stderr.isatty():
        last = [-1]

        def quiet(f, stage):
            pct = int(f * 100)
            if not args.json and pct // 10 != last[0] // 10:
                print(f"{pct:3d}% {stage}", file=sys.stderr)
            last[0] = pct
        return quiet

    def bar(f, stage):
        width = 30
        filled = int(f * width)
        print(f"\r[{'#' * filled}{'.' * (width - filled)}] {f*100:5.1f}% {stage:<24}", end="",
              file=sys.stderr, flush=True)
        if f >= 1:
            print(file=sys.stderr)
    return bar


# -- commands -----------------------------------------------------------------

def cmd_doctor(args) -> int:
    from .doctor import run_doctor
    rep = run_doctor(inference=not args.no_inference, model_ids=args.model or None,
                     sample=Path(args.sample) if args.sample else None)
    if args.json:
        _print(args, rep)
        return EXIT_OK if rep["ok"] else EXIT_MISSING
    print(f"ことわんこ！ Kotowanko {__version__} doctor\n")
    ff = rep["ffmpeg"]
    print(f"FFmpeg:   {ff.get('version', ff.get('error'))}")
    print(f"          compiled HW encoders: {', '.join(ff.get('hw_encoders_compiled', [])) or 'none'} (unverified)")
    print(f"libmpv:   {rep['libmpv']['library'] or 'MISSING'}")
    mo = rep["morphology"]
    print(f"Readings: {'UniDic ' + mo.get('dictionary', '') + ' · ' + mo.get('sample', '') if mo['ok'] else 'UNAVAILABLE ' + mo['detail']}")
    for d in rep["gpu"]["vulkan_devices"]:
        print(f"Vulkan:   {d['name']} [{d['driver']}]")
    for d in rep["gpu"]["drm"]:
        print(f"VRAM:     {d['card']}: {d['vram_used_mb']}/{d['vram_total_mb']} MiB used, busy {d['busy_percent']}%")
    print(f"ROCm:     {'system install found' if rep['gpu']['rocm']['system_rocm'] else rep['gpu']['rocm']['note']}")
    m = rep["memory"]
    print(f"RAM:      {m.get('MemAvailable_mb', '?')} MiB available of {m.get('MemTotal_mb', '?')} MiB")
    for k, v in rep["storage"].items():
        print(f"Storage:  {k} {v['path']} ({v['free_gb']} GiB free)")
    print()
    for e in rep["engines"]:
        print(f"Engine:   {e['label']}: {'ok' if e['available'] else 'UNAVAILABLE ' + e['reason']}  ({e['python']})")
    for mo in rep["models"]:
        print(f"Model:    {mo['id']:<16} {mo['size_bytes']/2**30:5.2f} GiB  {mo['format']}  {mo['license']}")
    for inf in rep["inference"]:
        print()
        if not inf.get("ok"):
            print(f"Inference {inf['model']}: FAILED {inf.get('error')}")
            continue
        b = inf["backend"]
        print(f"Inference {inf['model']} on {inf['input']}")
        print(f"          backend {b.get('engine')} device={b.get('device')} compute={b.get('compute_type', b.get('provider'))}")
        print(f"          GPU offload: {'yes' if inf['gpu_offload'] else 'NO — ' + inf['fallback']}")
        print(f"          load {inf['load_s']} s, decode {inf['decode_s']} s, RTF {inf['rtf']}, "
              f"{inf['cpu_cores_busy_avg']} cores busy avg, peak RSS {inf['peak_rss_mb']} MiB")
        if inf.get("text"):
            print(f"          text: {inf['text']}")
    print()
    print("OK" if rep["ok"] else "Problems: " + "; ".join(rep["problems"]))
    return EXIT_OK if rep["ok"] else EXIT_MISSING


def cmd_models_list(args) -> int:
    models = engines.discover_models()
    engs = engines.engines()
    if args.json:
        _print(args, {"engines": [e.__dict__ for e in engs], "models": [m.to_json() for m in models]})
        return EXIT_OK
    for m in models:
        print(f"{m.id:<16} {m.size_bytes/2**30:6.2f} GiB  {m.format:<16} {m.quantization}")
        print(f"{'':<16} {m.path}\n{'':<16} {m.license} · {m.source}")
    if not models:
        print("No recognition weights found.")
    return EXIT_OK


def cmd_presets(args) -> int:
    rows = [p.__dict__ for p in presets.PRESETS.values()]
    if args.json:
        _print(args, rows)
        return EXIT_OK
    for p in presets.PRESETS.values():
        state = "" if p.available else f"  [not yet: {p.missing}]"
        print(f"{p.id:<10} {p.description}{state}")
    return EXIT_OK


def cmd_probe(args) -> int:
    info = probe(args.media)
    data = {"path": str(info.path), "format": info.format_name, "start_time": str(info.start_time),
            "duration": str(info.duration),
            "streams": [{"index": s.index, "kind": s.kind, "codec": s.codec, "language": s.language,
                         "title": s.title, "channels": s.channels, "sample_rate": s.sample_rate,
                         "time_base": f"{s.time_base.num}/{s.time_base.den}",
                         "offset": str(info.stream_offset(s))} for s in info.streams],
            "chapters": [{"start": str(c.start), "end": str(c.end), "title": c.title} for c in info.chapters]}
    if args.json:
        _print(args, data)
    else:
        dur = fmt_clock(info.duration) if info.duration else "?"
        print(f"{info.path.name}  {info.format_name}  {dur}")
        for s in info.streams:
            if s.kind in ("audio", "subtitle", "video"):
                print(f"  {s.kind:<9} {s.label()}  offset {float(info.stream_offset(s)):+.3f}s")
    return EXIT_OK


def _cancel_on_sigint() -> tuple[threading.Event, object]:
    ev = threading.Event()
    previous = signal.getsignal(signal.SIGINT)

    def handler(signum, frame):
        if ev.is_set():
            raise KeyboardInterrupt
        print("\ncancelling… (Ctrl+C again to force)", file=sys.stderr)
        ev.set()
    signal.signal(signal.SIGINT, handler)
    return ev, previous


def cmd_transcribe(args) -> int:
    if args.mode == "lyrics":
        print("lyrics mode is not implemented yet (milestone 7)", file=sys.stderr)
        return EXIT_MISSING
    req = tsvc.TranscribeRequest(
        media=Path(args.media), project=Path(args.project) if args.project else None,
        stream_index=args.stream, start=parse_clock(args.start) if args.start else 0,
        end=parse_clock(args.end) if args.end else None, preset=args.preset, model=args.model,
        language=args.language, channel_mode=args.channel, initial_prompt=args.prompt,
        hotwords=args.hotwords, threads=args.threads, subtitle_split=not args.no_split,
        vad_clip=not args.no_vad_clip, allow_fewer=args.replace_anyway)
    cancel, previous = _cancel_on_sigint()
    try:
        res = tsvc.transcribe(req, _progress_printer(args), cancel)
    except Cancelled:
        _print(args, {"ok": False, "cancelled": True}, "cancelled")
        return EXIT_CANCEL
    finally:
        signal.signal(signal.SIGINT, previous)
    out = res.to_json()
    exports = []
    for fmt in args.export or []:
        with Project.open(res.project) as proj:
            dest_dir = Path(args.output_dir) if args.output_dir else Path(args.media).resolve().parent
            dest = dest_dir / export_svc.default_name(proj, res.source_id, "ja", fmt)
            exports.append(export_svc.export(proj, fmt, dest, "ja", res.source_id,
                                             overwrite=args.overwrite).to_json())
    out["exports"] = exports
    if args.json:
        _print(args, out)
    else:
        b = res.backend
        print(f"project   {res.project}")
        print(f"segments  {res.segments} ({res.flagged} flagged for review; heuristic)")
        if res.held_back:
            print(f"kept      the current {res.held_back['current']} lines: this run heard only "
                  f"{res.held_back['new']} (wrong preset or track?). --replace-anyway replaces them.")
        if res.replaced or res.kept_manual:
            print(f"replaced  {res.replaced} untouched lines; kept {res.kept_manual} edited/approved")
        print(f"backend   {b.get('engine')} device={b.get('device')} "
              f"compute={b.get('compute_type', b.get('provider'))} threads={b.get('threads')} "
              f"{'(CPU — no GPU offload)' if not b.get('gpu') else ''}")
        print(f"timing    {res.timings} RTF {b.get('rtf')}  peak RSS {(b.get('usage') or {}).get('peak_rss_mb')} MiB")
        for e in exports:
            print(f"exported  {e['path']}  {'verified' if e['verified'] else 'VERIFY FAILED'}: {e['detail']}")
    if any(not e["verified"] for e in exports):
        return EXIT_VERIFY
    return EXIT_OK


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
    from .services.transcribe import default_project_path
    media = Path(args.media).resolve()
    project = Path(args.project) if args.project else default_project_path(media)
    return media, project


def _export_tracks(project: Path, languages: list[str], fmt: str, workdir: Path, layout: str = "top") -> list[Path]:
    from .services.video import export_tracks
    return export_tracks(project, languages, fmt, workdir, layout)


def cmd_mux(args) -> int:
    import tempfile
    from .services import video as V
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
    from .services import video as V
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


def cmd_diarize(args) -> int:
    from .services.diarize import diarize_project
    cancel, previous = _cancel_on_sigint()
    try:
        res = diarize_project(Path(args.project), args.threshold, args.speakers, progress=_progress_printer(args),
                              cancel=cancel)
    except Cancelled:
        return EXIT_CANCEL
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_MISSING
    finally:
        signal.signal(signal.SIGINT, previous)
    _print(args, res.to_json(), f"{res.speakers} speaker(s); labelled {res.labelled} line(s), kept {res.kept_manual} "
                                f"you set · {res.elapsed_s} s (heuristic labels; Ctrl+Z in the editor undoes)")
    return EXIT_OK


def cmd_escalate(args) -> int:
    from .services.escalate import escalate
    cancel, previous = _cancel_on_sigint()
    try:
        res = escalate(Path(args.project), args.segment, tuple(args.variants.split(",")) if args.variants else None,
                       tuple(args.presets.split(",")), args.window, progress=_progress_printer(args), cancel=cancel)
    except Cancelled:
        return EXIT_CANCEL
    finally:
        signal.signal(signal.SIGINT, previous)
    lines = [f"window {res.window[0]:.2f}–{res.window[1]:.2f} s · {res.candidates} distinct hearing(s) · {res.elapsed_s} s"]
    lines += [f"  {a['engine']:<36} {a.get('text', '✗ ' + a.get('error', ''))}" for a in res.attempts]
    lines.append("Alternatives are on the line now (editor: keys 1–9). Nothing was replaced.")
    _print(args, res.to_json(), "\n".join(lines))
    return EXIT_OK


def cmd_lyrics(args) -> int:
    from .services import transcribe as tsvc
    from .services.lyrics import analyze
    target = Path(args.target)
    cancel, previous = _cancel_on_sigint()
    try:
        if target.suffix != ".koto":
            media = target.resolve()
            project = Path(args.project) if args.project else tsvc.default_project_path(media)
            tsvc.transcribe(tsvc.TranscribeRequest(
                media=media, project=project, preset="lyrics",
                start=parse_clock(args.start) if args.start else Fraction(0),
                end=parse_clock(args.end) if args.end else None, stream_index=args.stream),
                _progress_printer(args), cancel)
        else:
            project = target
        res = analyze(project, None if args.no_second else "accurate", _progress_printer(args), cancel)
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
    from .services.lyric_video import LINES, LyricVideoRequest, make_lyric_video
    lines = tuple(x.strip() for x in args.lines.split(",") if x.strip())
    if not lines or not set(lines) <= {*LINES, "ja"}:
        print(f"kotowanko: --lines takes some of {', '.join(LINES)} (or ja instead of karaoke)", file=sys.stderr)
        return EXIT_USAGE
    try:
        w, h = (int(x) for x in args.size.lower().split("x"))
    except ValueError:
        print("kotowanko: --size looks like 1920x1080", file=sys.stderr)
        return EXIT_USAGE
    from .translate.hosted import HOSTED, split_id
    if args.model and split_id(args.model):
        print(f"Sending the lyrics to {HOSTED[split_id(args.model)[0]]} for the English.", file=sys.stderr)
    song = Path(args.song)
    dest = Path(args.output) if args.output else song.with_name(f"{song.stem} (lyrics).mp4")
    req = LyricVideoRequest(song, Path(args.picture), dest, project=Path(args.project) if args.project else None,
                            lines=lines, size=(w, h), fps=args.fps, second_hearing=not args.no_second,
                            translator=args.model, recognise="always" if args.again else "if-needed",
                            overwrite=args.overwrite,
                            lyrics_text=Path(args.lyrics).read_text(encoding="utf-8") if args.lyrics else None)
    cancel, previous = _cancel_on_sigint()
    try:
        res = make_lyric_video(req, _progress_printer(args), cancel)
    except Cancelled:
        return EXIT_CANCEL
    finally:
        signal.signal(signal.SIGINT, previous)
    if res.aligned:
        print(f"pasted lyrics: {res.aligned['matched']:.0%} of their sounds heard, "
              f"{res.aligned['estimated_lines']} line(s) timed by estimate (flagged)"
              + (f", {res.aligned['fine_timed']} timed syllable by syllable" if res.aligned.get("fine_timed") else "")
              + (f"; karaoke aligner failed: {res.aligned['fine_timing_error']}"
                 if res.aligned.get("fine_timing_error") else ""), file=sys.stderr)
    _print(args, res.to_json(), f"{res.dest}\n{res.lines} lyric line(s), {res.uncertain} uncertain "
                                f"(fix them in the editor: {res.project}, then run again) · {res.elapsed_s} s\n"
                                f"checked: {res.detail}")
    return EXIT_OK


def cmd_second_listen(args) -> int:
    from .services import second_listen
    cancel, previous = _cancel_on_sigint()
    try:
        res = second_listen.run(Path(args.project), progress=_progress_printer(args), cancel=cancel)
    except Cancelled:
        return EXIT_CANCEL
    finally:
        signal.signal(signal.SIGINT, previous)
    lines = [f"{res.gaps} missed stretch(es), {res.thin_lines} thin line(s) listened to again · {res.elapsed_s} s",
             f"added {res.added} line(s), replaced {res.replaced}, English {res.english}, ignored {res.skipped_noise} "
             "as noise (all flagged for review: N in the editor)"]
    lines += [f"  {d['at']:8.2f}  {d['text']}" + (f"   (was {d['was']!r})" if d.get("was") else "") for d in res.details]
    _print(args, res.to_json(), "\n".join(lines))
    return EXIT_OK


def cmd_review(args) -> int:
    from dataclasses import asdict
    from .services import review
    if args.reviewer in review.HOSTED:
        print(f"Sending the project's Japanese lines and translations to {review.HOSTED[args.reviewer]}.",
              file=sys.stderr)
    req = review.ReviewRequest(project=Path(args.project), reviewer=args.reviewer, model=args.model,
                               force=args.force, series=args.series, parallel=args.parallel)
    cancel, previous = _cancel_on_sigint()
    try:
        res = review.review_project(req, _progress_printer(args), cancel)
    except review.Cancelled:
        return EXIT_CANCEL
    except review.ReviewError as exc:
        print(f"kotowanko: {exc}", file=sys.stderr)
        return EXIT_ERR
    finally:
        signal.signal(signal.SIGINT, previous)
    lines = [f"{res.reviewed} line(s) reviewed by {res.reviewer} in {res.requests} request(s) · {res.elapsed_s} s",
             f"changed {res.changed}, possibly misheard {res.misheard} (flagged: N in the editor)"
             + (f", {len(res.rejected)} suggestion(s) refused by validation" if res.rejected else "")]
    for c in res.changes:
        lines += [f"  {c['ja']}", f"    - {c['before']}", f"    + {c['after']}   ({c['reason']})"]
    data = asdict(res)
    data["project"] = str(res.project)
    _print(args, data, "\n".join(lines))
    return EXIT_OK


def cmd_segments(args) -> int:
    with Project.open(args.project) as proj:
        segs = proj.segments()
        rows = [{"id": s.id, "start": str(s.start), "end": str(s.end), "start_clock": fmt_clock(s.start),
                 "end_clock": fmt_clock(s.end), "text": s.text_ja, "review": s.review_state,
                 "flags": s.flags, "translations": s.translations} for s in segs]
    if args.json:
        _print(args, rows)
    else:
        for r in rows:
            mark = "⚑" if r["flags"] else " "
            print(f"{mark} {r['start_clock']} → {r['end_clock']}  {r['text']}")
            for lang, tr in (r["translations"] or {}).items():
                if isinstance(tr, dict) and tr.get("text"):
                    state = tr.get("state", "") + (" stale" if tr.get("stale") else "") + \
                        (" ⚑" if tr.get("problems") else "")
                    print(f"      {lang}: {tr['text']}  ({state.strip()})")
    return EXIT_OK


def cmd_edit(args) -> int:
    if not args.undo and (not args.segment or args.text is None):
        print("kotowanko: error: edit needs --segment and --text (or --undo)", file=sys.stderr)
        return EXIT_USAGE
    with Project.open(args.project) as proj:
        if args.undo:
            label = proj.undo()
            _print(args, {"undone": label}, f"undone: {label}")
            return EXIT_OK
        seg = proj.set_text(args.segment, args.text)
        _print(args, {"id": seg.id, "text": seg.text_ja, "review": seg.review_state},
               f"{seg.id}: {seg.text_ja}")
    return EXIT_OK


def cmd_import_runtime(args) -> int:
    from .translate.runtime import import_llama_build
    dest = import_llama_build(Path(args.source), args.name)
    _print(args, {"runtime": str(dest)}, f"imported llama.cpp runtime to {dest}")
    return EXIT_OK


def cmd_add_translator(args) -> int:
    from .translate.server import TranslatorModel, add_model
    if bool(args.gguf) == bool(args.url):
        print("kotowanko: error: give exactly one of --gguf or --url", file=sys.stderr)
        return EXIT_USAGE
    m = TranslatorModel(id=args.id, kind="gguf" if args.gguf else "endpoint", format=args.format,
                        gguf=str(Path(args.gguf).resolve()) if args.gguf else None, runtime=args.runtime,
                        context=args.context, url=args.url, remote_model=args.remote_model,
                        license=args.license or "check model card", label=args.label or args.id,
                        n_cpu_moe=args.n_cpu_moe, fit_memory=args.fit_memory)
    if m.gguf and not Path(m.gguf).is_file():
        raise FileNotFoundError(m.gguf)
    if m.url:
        from .translate.server import endpoint_for
        endpoint_for(m)  # validates loopback/trusted host
    add_model(m, make_default=args.default)
    _print(args, m.to_json(), f"added translation model {m.id}")
    return EXIT_OK


def cmd_translators(args) -> int:
    from .translate.server import list_models
    from . import paths as _paths
    default = _paths.load_config().get("translation", {}).get("default")
    models = [m.to_json() for m in list_models()]
    if args.json:
        _print(args, {"default": default, "models": models})
        return EXIT_OK
    for m in models:
        star = "*" if m["id"] == default else " "
        where = m.get("gguf") or m.get("url")
        size = f"{m['size_bytes'] / 2**30:.2f} GiB" if m.get("size_bytes") else ""
        print(f"{star} {m['id']:<22} {m['format']:<10} {size:>10}  {m['license']}\n    {where}")
    if not models:
        print("No translation models configured.")
    return EXIT_OK


def cmd_translate(args) -> int:
    from .services import importer
    from .services import translate as trsvc
    from .translate.hosted import HOSTED, HostedError
    if args.provider not in ("local", *HOSTED):
        print("kotowanko: error: --provider must be local, claude or codex", file=sys.stderr)
        return EXIT_USAGE
    model_id = args.model
    if args.provider in HOSTED:  # --model is then the CLI's own model name (opus, sonnet, …)
        model_id = args.provider + (f":{args.model}" if args.model else "")
        print(f"Sending the Japanese lines, series names and show description to {HOSTED[args.provider]}.",
              file=sys.stderr)
    segment_ids = [x.strip() for x in args.segments.split(",") if x.strip()] if args.segments else None
    src = args.input
    imported = None
    if src == "-":
        imported = importer.import_text(sys.stdin.read(), Path(args.project) if args.project else None)
        project = imported.project
    elif src.endswith(".koto"):
        project = Path(src)
        if not project.is_file():
            raise FileNotFoundError(f"project not found: {project}")
    else:
        path = Path(src)
        if not path.is_file():
            raise FileNotFoundError(f"not found: {path}")
        imported = importer.import_file(path, Path(args.project) if args.project else None, args.encoding)
        project = imported.project
    req = trsvc.TranslateRequest(project=project, target=args.target, model=model_id, style=args.style,
                                 segment_ids=segment_ids,
                                 force=args.force, sentence_units=not args.no_sentence_units,
                                 context_lines=args.context, names=args.names, series=args.series,
                                 scene=args.scene, include_karaoke=args.include_karaoke, idioms=not args.no_idioms,
                                 source_id=imported.source_id if imported else None)
    cancel, previous = _cancel_on_sigint()
    try:
        res = trsvc.translate_project(req, _progress_printer(args), cancel)
    except Cancelled:
        _print(args, {"ok": False, "cancelled": True}, "cancelled (finished lines are saved)")
        return EXIT_CANCEL
    except HostedError as exc:
        print(f"kotowanko: {exc} (finished lines are saved)", file=sys.stderr)
        return EXIT_ERR
    finally:
        signal.signal(signal.SIGINT, previous)
    out = res.to_json()
    if imported:
        out["imported"] = imported.to_json()
    exports = []
    if args.export:
        with Project.open(project) as proj:
            sources = proj.sources()
            sid = sources[0]["id"] if len(sources) == 1 else None
            if imported:
                sid = imported.source_id
            for fmt in args.export:
                if args.output and len(args.export) == 1:
                    dest = Path(args.output)
                else:
                    base = Path(args.output_dir) if args.output_dir else (
                        Path(src).resolve().parent if src not in ("-",) and not src.endswith(".koto")
                        else project.resolve().parent)
                    dest = base / export_svc.default_name(proj, sid, args.target, fmt)
                exports.append(export_svc.export(proj, fmt, dest, args.target, sid,
                                                 overwrite=args.overwrite).to_json())
    out["exports"] = exports
    if args.json:
        _print(args, out)
    else:
        if imported:
            print(f"imported  {imported.segments} lines ({imported.encoding}, {imported.encoding_confidence})")
        b = res.backend
        print(f"project   {res.project}")
        print(f"model     {res.model} · {b.get('kind', '')} device={b.get('device', '?')} "
              f"{'(GPU)' if b.get('gpu') else ''} load {b.get('load_s', '-')} s, "
              f"VRAM +{b.get('vram_delta_mib', '?')} MiB")
        print(f"lines     {res.translated} translated ({res.reused} from memory), {res.skipped_protected} protected (approved/manual) kept, "
              f"{res.skipped_current} already current · {res.elapsed_s} s")
        if res.changed_during:
            print(f"discarded {res.changed_during} result(s): the Japanese changed while translating; run again")
        for f in res.flagged:
            print(f"  ⚑ {f['ja']} → {f['text'] or '∅'}  [{'; '.join(f['problems'])}]")
        for e in exports:
            print(f"exported  {e['path']}  {'verified' if e['verified'] else 'VERIFY FAILED'}: {e['detail']}")
    if any(not e["verified"] for e in exports):
        return EXIT_VERIFY
    return EXIT_OK


def cmd_romanize(args) -> int:
    from .japanese import morph
    from .japanese.romaji import Options
    from .services import importer
    from .services import romanize as rz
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


def cmd_get_unidic(args) -> int:
    from .japanese import morph
    ok, where = morph.available()
    if ok:
        _print(args, {"installed": where}, f"UniDic already installed at {where}")
        return EXIT_OK
    info = morph.UNIDIC_INFO
    desc = (f"Source:  {info['source']}\nURL:     {info['url']}\nVersion: {info['version']}\n"
            f"Size:    {info['download_bytes'] / 2**20:.0f} MiB download, ~{info['disk_mib']} MiB on disk\n"
            f"License: {info['license']}\nDest:    {morph.unidic_dir()}")
    if not args.yes:
        _print(args, {"would_download": info, "dest": str(morph.unidic_dir())},
               desc + "\n\nRe-run with --yes to download.")
        return EXIT_USAGE
    print(desc, file=sys.stderr)
    dest = morph.install_unidic(morph.unidic_dir(), _progress_printer(args))
    _print(args, {"installed": str(dest)}, f"installed UniDic to {dest}")
    return EXIT_OK


def cmd_install_pack(args) -> int:
    from .services import installers
    if not args.pack:
        rows = [{"id": p.id, "title": p.title, "installed": p.installed(), "download_mib": round(p.download_mib),
                 "disk_mib": round(p.disk_mib), "license": p.license} for p in installers.packs()]
        _print(args, rows, "\n".join(f"{'✓' if r['installed'] else ' '} {r['id']:16} {r['title']} "
                                     f"(~{r['disk_mib']} MiB; {r['license']})" for r in rows))
        return EXIT_OK
    try:
        p = installers.get(args.pack)
    except KeyError as e:
        print(e.args[0], file=sys.stderr)
        return EXIT_USAGE
    if p.installed():
        _print(args, {"installed": p.id}, f"{p.title} is already installed")
        return EXIT_OK
    if not args.yes:
        _print(args, {"would_install": p.id, "source": p.source, "download_mib": round(p.download_mib),
                      "disk_mib": round(p.disk_mib), "license": p.license},
               p.describe() + "\n\nRe-run with --yes to download and install.")
        return EXIT_USAGE
    print(p.describe(), file=sys.stderr)
    p.install(_progress_printer(args), None)
    _print(args, {"installed": p.id}, f"installed {p.title}")
    return EXIT_OK


def _reference_ass(ref: str, stream: int | None) -> str:
    """Read an .ass/.srt file, or extract a subtitle stream from a media file (read-only)."""
    import subprocess
    import tempfile
    path = Path(ref)
    if not path.is_file():
        raise FileNotFoundError(f"reference not found: {path}")
    if path.suffix.lower() in (".ass", ".ssa"):
        from .text.encoding import read_text
        return read_text(path).text
    if path.suffix.lower() == ".srt":
        from .formats.srt import parse_srt
        from .text.encoding import read_text
        ev = parse_srt(read_text(path).text)
        # minimal ASS wrapper so one code path handles both
        from .formats.ass import cs_to_ass
        body = "\n".join(f"Dialogue: 0,{cs_to_ass(e.start_ms // 10)},{cs_to_ass(e.end_ms // 10)},Default,,0,0,0,,"
                         + e.text.replace("\n", "\\N") for e in ev)
        return "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n" + body
    info = probe(path)
    subs = info.subtitle_streams()
    if not subs:
        raise MediaError(f"{path.name} has no subtitle stream")
    st = info.stream(stream) if stream is not None else next(
        (s for s in subs if (s.language or "").startswith("en")), subs[0])
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "ref.ass"
        r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", f"0:{st.index}",
                            "-c:s", "ass", str(out)], capture_output=True, text=True)
        if r.returncode != 0:
            raise MediaError(f"could not extract subtitles: {r.stderr[-300:]}")
        return out.read_text(encoding="utf-8")


def cmd_evaluate(args) -> int:
    from . import evaluate as ev
    ref = ev.reference_from_ass(_reference_ass(args.reference, args.ref_stream))
    with Project.open(args.project) as proj:
        hyp = ev.hyp_from_project(proj, args.language, exclude_flags=set(args.exclude_flags or []))
        runs = proj.runs()
    start = parse_clock(args.start) if args.start else None
    end = parse_clock(args.end) if args.end else None
    if start is None or end is None:  # default: the span covered by recognition runs
        from .timebase import TimeBase
        spans = [(TimeBase(r["tb_num"], r["tb_den"]).to_seconds(r["range_start_ticks"]),
                  TimeBase(r["tb_num"], r["tb_den"]).to_seconds(r["range_end_ticks"]))
                 for r in runs if r["status"] == "done" and r["range_end_ticks"] is not None]
        if not spans and hyp:
            spans = [(Fraction(0), Fraction(max(h[1] for h in hyp)))]
        start = start if start is not None else min(s for s, _ in spans)
        end = end if end is not None else max(e for _, e in spans)
    res = ev.evaluate(hyp, ref, float(start), float(end), args.window)
    tm = ev.timing(hyp, ref, float(start), float(end))
    out = {**res.to_json(), "timing": tm, "start": float(start), "end": float(end), "window_s": args.window,
           "reference": args.reference, "language": args.language,
           "note": "chrF vs one human reference; compare variants, not an absolute accuracy"}
    if args.windows:
        out["per_window"] = [{"start": w.start, "chrf": round(w.chrf, 1), "hyp": w.hyp, "ref": w.ref}
                             for w in res.windows]
    _print(args, out, f"chrF {res.chrf:.2f} over {len(res.windows)} × {args.window:g}s windows "
                      f"({float(start):.0f}–{float(end):.0f}s), coverage {res.coverage:.0%}, "
                      f"hyp/ref chars {res.hyp_chars}/{res.ref_chars}\n"
                      f"timing: on-screen recall {tm['time_recall']:.0%}, precision {tm['time_precision']:.0%}, "
                      f"median start offset {tm['start_offset_median_ms']} ms, "
                      f"{tm['starts_within_500ms']:.0%} of cue starts within 0.5 s")
    return EXIT_OK


def cmd_resegment(args) -> int:
    from .services.resegment import resegment
    seg = {k: v for k, v in (("max_dur", args.max_dur), ("max_chars", args.max_chars)) if v is not None}
    res = resegment(Path(args.project), args.run, split=not args.no_split, vad_clip=not args.no_vad_clip,
                    seg_settings=seg)
    _print(args, res.to_json(), f"replaced {res.replaced} line(s) with {res.created} "
                                f"({res.flagged} flagged); kept {res.kept_manual} edited/approved")
    return EXIT_OK


def _series_arg(args) -> str:
    """--series wins; otherwise the series of the given project or media file."""
    from .services import glossary as G
    if getattr(args, "series", None):
        return args.series
    target = getattr(args, "target_path", None)
    if target:
        p = Path(target)
        if p.suffix == ".koto":
            with Project.open(p) as proj:
                s = G.series_of_project(proj)
                if s:
                    return s
        return G.series_from_filename(p)
    raise SystemExit("give --series NAME or a project/media file")


def _entry_line(e) -> str:
    state = "on " if e.enabled else "off"
    eng = e.target or "(no English yet)"
    return f"  {state} {e.confidence:6} {e.source:<12} → {eng:<18} {e.kind:<6} {e.count:>3}×  {e.reason}"


def cmd_names(args) -> int:
    from .services import glossary as G
    act = args.names_cmd
    if act == "build":
        paths_in = [Path(p) for p in args.inputs]
        projects = []
        for p in paths_in:
            if p.suffix == ".koto":
                projects.append(p)
            else:
                from .services.transcribe import default_project_path
                pp = default_project_path(p.resolve())
                if not pp.exists():
                    print(f"no project for {p} yet (run `kotowanko subtitle` or `transcribe` first)", file=sys.stderr)
                    return EXIT_MISSING
                projects.append(pp)
        if args.series:
            series = args.series
        elif projects:
            with Project.open(projects[0]) as proj:
                series = G.series_of_project(proj)
        else:
            print("give project/media files or --series", file=sys.stderr)
            return EXIT_USAGE
        if args.series:
            for pp in projects:
                with Project.open(pp) as proj:
                    G.set_series(proj, args.series)
        rk = None if args.romanize_kanji is None else args.romanize_kanji == "on"
        g = G.build(series, projects, romanize_kanji=rk)
        _print(args, g.to_json(), f"{series}: {len(g.enabled())} name(s) in use, {len(g.entries)} listed "
                                  f"from {len(g.projects)} episode(s) → {G.glossary_path(series)}\n"
                                  + "\n".join(_entry_line(e) for e in g.entries))
        return EXIT_OK
    if act == "series":
        with Project.open(Path(args.project)) as proj:
            if args.name is not None:
                G.set_series(proj, args.name)
            s = G.series_of_project(proj)
        _print(args, {"project": args.project, "series": s}, s or "(none)")
        return EXIT_OK
    args.target_path = getattr(args, "input", None)
    series = _series_arg(args)
    if act == "lookup":
        from .services import cast_lookup as CL
        try:
            if args.anilist_id is None:
                title = args.title or series
                if not args.json:
                    print(f"Sending the title {title!r} to {CL.HOST} (nothing else is sent)…", file=sys.stderr)
                shows = CL.search(title)
                _print(args, [s.__dict__ for s in shows],
                       "\n".join(f"  {s.id:>7}  {s.label()}" for s in shows) +
                       ("\n\nImport one with: kotowanko names lookup --series "
                        f"{json.dumps(series, ensure_ascii=False)} --anilist-id ID" if shows else "no matches "
                        "(AniList covers anime; live-action shows are not in it)"))
                return EXIT_OK if shows else EXIT_MISSING
            if not args.json:
                print(f"Fetching the cast of AniList show {args.anilist_id} from {CL.HOST}…", file=sys.stderr)
            g, show, n = CL.import_cast(series, args.anilist_id)
        except CL.LookupError_ as exc:
            print(str(exc), file=sys.stderr)
            return EXIT_ERR
        online = [e for e in g.entries if e.origin == "online"]
        _print(args, g.to_json(), f"{series}: imported {n} name(s) from {show.label()} ({show.url})\n" +
               "\n".join(_entry_line(e) for e in online))
        return EXIT_OK
    if act == "list":
        g = G.load(series)
        _print(args, g.to_json(), f"{series} ({G.glossary_path(series)})\n" +
               ("\n".join(_entry_line(e) for e in g.entries) or "  (empty — run `kotowanko names build`)"))
        return EXIT_OK
    try:
        if act == "set":
            e = G.set_entry(series, args.source, args.english, args.kind)
        elif act in ("on", "off"):
            e = G.set_enabled(series, args.source, act == "on")
        elif act == "remove":
            ok = G.remove_entry(series, args.source)
            _print(args, {"removed": ok}, "removed" if ok else "not found")
            return EXIT_OK if ok else EXIT_MISSING
    except KeyError as exc:
        print(str(exc).strip("'\""), file=sys.stderr)
        return EXIT_MISSING
    _print(args, e.__dict__, _entry_line(e))
    return EXIT_OK


MEDIA_EXT = {".mkv", ".mp4", ".avi", ".mov", ".webm", ".mpg", ".mpeg", ".ts", ".m2ts", ".vob", ".wmv", ".flv",
             ".ogm", ".wav", ".flac", ".mp3", ".aac", ".m4a", ".ogg", ".opus", ".wma", ".ape"}


def _show_subtitles(files, timings):
    for out in files:
        ok = "✓" if out["verified"] else "✗ VERIFY FAILED"
        print(f"  {ok} {out['path']}  ({out['events']} lines{'; ' + out['detail'].split('; ', 1)[1] if '; ' in out['detail'] else ''})")
    print(f"  {timings}", file=sys.stderr)


def _run_subtitle_jobs(args, files: list[Path], languages: list[str]) -> int:
    from .services import pipeline
    from .services import translate as trsvc
    from .translate.server import get_model
    session = None
    if any(l not in ("ja", "romaji", "hiragana", "katakana", "furigana") for l in languages):
        session = trsvc.TranslationSession(get_model(args.model))
    polish = getattr(args, "polish", None)
    if polish:
        from .services import review as _review
        if polish in _review.HOSTED:
            print(f"Polishing sends each episode's lines to {_review.HOSTED[polish]}.", file=sys.stderr)
    cancel, previous = _cancel_on_sigint()
    results, failures = [], []

    def job_for(f: Path, recognise: str):
        return pipeline.SubtitleJob(media=f, target=args.target, languages=tuple(languages), preset=args.preset,
                                    output_dir=Path(args.output_dir) if args.output_dir else None,
                                    overwrite=args.overwrite, stream_index=args.stream, recognise=recognise,
                                    names=getattr(args, "names", "auto"), review=getattr(args, "polish", None) or "",
                                    review_model=getattr(args, "polish_model", None))
    try:
        recognise = "always" if args.redo_recognition else "if-needed"
        if session and len(files) > 1 and getattr(args, "names", "auto") == "auto":
            # recognise every episode first: the name glossary then covers the whole series
            for i, f in enumerate(list(files), 1):
                if not args.json:
                    print(f"[{i}/{len(files)}] recognising {f.name}", file=sys.stderr)
                try:
                    pipeline.preflight(job_for(f, recognise))
                    pipeline.recognise(job_for(f, recognise), _progress_printer(args), cancel)
                except Cancelled:
                    _print(args, {"ok": False, "cancelled": True, "done": []},
                           "cancelled (finished work is saved in the projects)")
                    return EXIT_CANCEL
                except (MediaError, RuntimeError, ProjectError) as exc:
                    failures.append({"media": str(f), "error": str(exc)})
                    files.remove(f)
                    if not args.json:
                        print(f"  ✗ {exc}", file=sys.stderr)
            recognise = "if-needed"
        for i, f in enumerate(files, 1):
            if not args.json:
                print(f"[{i}/{len(files)}] {f.name}", file=sys.stderr)
            job = job_for(f, recognise)
            try:
                r = pipeline.make_subtitles(job, _progress_printer(args), cancel, session)
            except Cancelled:
                _print(args, {"ok": False, "cancelled": True, "done": [x.to_json() for x in results]},
                       "cancelled (finished work is saved in the projects)")
                return EXIT_CANCEL
            except (FileExistsError, MediaError, RuntimeError, ProjectError) as exc:
                failures.append({"media": str(f), "error": str(exc)})
                if not args.json:
                    print(f"  ✗ {exc}", file=sys.stderr)
                continue
            results.append(r)
            if not args.json:
                _show_subtitles(r.files, r.timings)
                rv = r.backend.get("review")
                if rv:
                    print(f"  polish    {rv['reviewer']}: " + (f"failed ({rv['error']}); the unpolished subtitles were "
                          "written" if rv.get("error") else f"changed {rv['changed']} line(s), {rv['misheard']} "
                          "possibly misheard (flagged)"), file=sys.stderr)
    finally:
        signal.signal(signal.SIGINT, previous)
        if session:
            session.close()
    if args.json:
        _print(args, {"done": [r.to_json() for r in results], "failed": failures})
    if failures:
        return EXIT_ERR
    if any(not o["verified"] for r in results for o in r.files):
        return EXIT_VERIFY
    return EXIT_OK


def cmd_subtitle(args) -> int:
    files = [Path(f) for f in args.media]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise FileNotFoundError(", ".join(missing))
    return _run_subtitle_jobs(args, files, [l.strip() for l in args.languages.split(",") if l.strip()])


def _queue_files(inputs):
    files = []
    for name in inputs:
        root = Path(name)
        if root.is_dir():
            files.extend(sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in MEDIA_EXT))
        elif root.is_file():
            files.append(root)
        else:
            raise FileNotFoundError(name)
    if not files:
        raise FileNotFoundError(f"no media files under {', '.join(inputs)}")
    return files


def _batch_options(args):
    langs = [l.strip() for l in (args.languages or (args.translate or "ja")).split(",") if l.strip()]
    if args.translate and args.translate not in langs:
        langs.append(args.translate)
    return dict(languages=langs, target=args.translate or "en", preset=args.preset, model=args.model,
                output_dir=args.output_dir, overwrite=args.overwrite, stream_index=args.stream,
                recognise="always" if args.redo_recognition else "if-needed", names=args.names)


def _run_queue(args, queue, ids=None):
    counts = {"recognising": 0, "translating": 0}
    selected = [i for i in queue.list() if ids is None or i["id"] in ids]
    total = sum(i["state"] not in ("done", "failed") for i in selected)

    def show(item):
        state = item["state"]
        if state in counts:
            counts[state] += 1
            label = "recognising " if state == "recognising" else ""
            print(f"[{counts[state]}/{total}] {label}{Path(item['media']).name}", file=sys.stderr)
        elif state == "failed":
            print(f"  ✗ {item['error']}", file=sys.stderr)
        elif state == "done":
            _show_subtitles(item["files"], item["result"]["timings"])

    cancel, previous = _cancel_on_sigint()
    try:
        report = queue.run(_progress_printer(args), cancel, ids=ids, on_item=None if args.json else show)
    finally:
        signal.signal(signal.SIGINT, previous)
    if report.pop("cancelled"):
        _print(args, {"ok": False, "cancelled": True, "done": report["done"]},
               "cancelled (finished work is saved in the projects)")
        return EXIT_CANCEL
    if ids is not None:
        # A repeated batch may include previously failed items awaiting explicit retry.
        for item in selected:
            if item["state"] == "failed":
                report["failed"].append({"media": item["media"], "error": item["error"]})
                if not args.json:
                    show(item)
    _print(args, report)
    if report["failed"]:
        return EXIT_ERR
    if any(not out["verified"] for r in report["done"] for out in r["files"]):
        return EXIT_VERIFY
    return EXIT_OK


def cmd_batch(args) -> int:
    from .services.queue import Queue
    if not Path(args.folder).is_dir():
        raise FileNotFoundError(f"not a folder: {args.folder}")
    files = _queue_files([args.folder])
    queue = Queue()
    options = _batch_options(args)
    if any(lang not in ("ja", "romaji", "hiragana", "katakana", "furigana") for lang in options["languages"]):
        # Preserve batch's missing-model exit code before scheduling any work.
        from .translate.server import get_model
        get_model(args.model)
    result = queue.add(files, options)
    return _run_queue(args, queue, set(result["added"] + result["skipped"]))


def cmd_queue(args) -> int:
    from .services.queue import Queue
    queue = Queue()
    action = args.queue_action
    if action == "add":
        result = queue.add(_queue_files(args.inputs), _batch_options(args))
        _print(args, result, f"Added {len(result['added'])}, skipped {len(result['skipped'])}")
    elif action == "list":
        items = queue.list()
        rows = [f"{i['id']}  {i['state']}  {i['media']}  {i['error'] or ''}".rstrip() for i in items]
        _print(args, items, "\n".join(rows) or "Queue is empty")
    elif action == "run":
        return _run_queue(args, queue)
    elif action == "retry":
        count = queue.retry_failed()
        _print(args, {"retried": count}, f"Requeued {count}")
    else:
        count = queue.remove(args.id) if action == "remove" else queue.clear_done()
        _print(args, {"removed": count}, f"Removed {count}")
    return EXIT_OK


def cmd_crosscheck(args) -> int:
    from .services.crosscheck import crosscheck_project
    cancel, previous = _cancel_on_sigint()
    try:
        res = crosscheck_project(Path(args.project), args.preset, args.threshold, _progress_printer(args), cancel)
    except Cancelled:
        return EXIT_CANCEL
    finally:
        signal.signal(signal.SIGINT, previous)
    _print(args, [r.to_json() for r in res], "\n".join(
        f"checked {r.lines_checked} lines: {r.lines_changed} corrected ({r.replacements} words), "
        f"{r.disagreements} other disagreements flagged" for r in res))
    return EXIT_OK


def cmd_dict(args) -> int:
    import sqlite3
    from dataclasses import asdict
    from .japanese import dictionary as d

    op = args.operation
    try:
        if op == "install":
            print(d.LICENSE, file=sys.stderr)
            for filename, size in d.SOURCES.values():
                print(f"{d.BASE}{filename} (~{size:,} bytes)", file=sys.stderr, flush=True)
            d.install(progress=_progress_printer(args))
        if op in ("install", "info"):
            data = d.info()
            lines = [data["license"], f"{data['path']} ({data['index_bytes']:,} bytes)",
                     f"Built {data['built']} (schema {data['schema']})"]
            for key, source in data["sources"].items():
                lines.append(f"{key}  {data['counts'][key]:,} entries  {source['bytes']:,} bytes  "
                             f"{source['date']}  {source['source']}")
            human = "\n".join(lines)
        elif op == "kanji":
            item = d.kanji(args.text)
            data = asdict(item) if item else None
            human = "\n".join(f"{k}: {', '.join(v) if isinstance(v, list) else v}"
                              for k, v in data.items() if v) if data else "No matches"
        elif op == "export-anki":
            from .services.study import export_anki
            count = export_anki(args.project, args.output, source_id=args.source_id, min_len=args.min_len,
                                include_names=args.include_names, overwrite=args.overwrite)
            data = dict(notes=count, path=args.output)
            human = f"{count} notes written to {args.output}"
        else:
            entries = d.names(args.text) if op == "names" else d.lookup_text(args.text)
            data = [asdict(e) for e in entries]
            lines = []
            for e in entries:
                meaning = ", ".join(e.translations) if op == "names" else "; ".join(
                    ", ".join(s.glosses) for s in e.senses)
                lines.append(f"{'、'.join(e.kanji)} 【{'、'.join(e.readings)}】 {meaning}")
            human = "\n".join(lines) or "No matches"
        _print(args, data, human)
        return EXIT_OK
    except (FileNotFoundError, FileExistsError):
        raise
    except (sqlite3.Error, OSError) as exc:
        raise RuntimeError(str(exc)) from exc


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kotowanko", description="ことわんこ！ Japanese transcription workstation")
    p.add_argument("--version", action="version", version=f"kotowanko {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="machine-readable output")
    sub = p.add_subparsers(dest="cmd", required=True)

    dictionary = sub.add_parser("dict", help="offline Japanese dictionaries and study cards")
    operations = dictionary.add_subparsers(dest="operation", required=True)
    for op in ("install", "info", "lookup", "kanji", "names", "export-anki"):
        command = operations.add_parser(op, parents=[common])
        command.set_defaults(func=cmd_dict)
        if op in ("lookup", "kanji", "names"):
            command.add_argument("text")
        elif op == "export-anki":
            command.add_argument("project")
            command.add_argument("--output", required=True)
            command.add_argument("--overwrite", action="store_true")
            command.add_argument("--include-names", action="store_true")
            command.add_argument("--min-len", type=int, default=1)
            command.add_argument("--source-id")

    d = sub.add_parser("doctor", parents=[common], help="check tools, GPU, engines; run a small real inference")
    d.add_argument("--no-inference", action="store_true", help="skip the inference check")
    d.add_argument("--model", action="append", help="model id to test (repeatable; default all)")
    d.add_argument("--sample", help="media file whose first 10 s are used instead of a synthetic tone")
    d.set_defaults(func=cmd_doctor)

    m = sub.add_parser("models", help="model management")
    msub = m.add_subparsers(dest="mcmd", required=True)
    ml = msub.add_parser("list", parents=[common], help="list installed engines and weights")
    ml.set_defaults(func=cmd_models_list)
    mr = msub.add_parser("import-runtime", parents=[common],
                         help="copy an existing llama.cpp build into Kotowanko's runtime dir")
    mr.add_argument("source", help="directory containing llama-server")
    mr.add_argument("--name", default="llama.cpp-plamo")
    mr.set_defaults(func=cmd_import_runtime)
    ma = msub.add_parser("add-translator", parents=[common], help="register a local translation model")
    ma.add_argument("id")
    ma.add_argument("--gguf", help="GGUF weights (Kotowanko starts llama-server on loopback)")
    ma.add_argument("--url", help="existing OpenAI-compatible server, e.g. http://127.0.0.1:11434")
    ma.add_argument("--remote-model", help="model name on that server")
    ma.add_argument("--format", choices=["plamo", "json-batch"], default="json-batch")
    ma.add_argument("--runtime", default="llama.cpp-plamo")
    ma.add_argument("--context", type=int, default=8192)
    ma.add_argument("--n-cpu-moe", type=int, default=0,
                    help="MoE models larger than VRAM: keep the expert weights of the first N layers in RAM")
    ma.add_argument("--fit-memory", action="store_true",
                    help="model larger than free VRAM: put what fits on the GPU and the rest in RAM (automatic)")
    ma.add_argument("--license")
    ma.add_argument("--label")
    ma.add_argument("--default", action="store_true")
    ma.set_defaults(func=cmd_add_translator)
    mu = msub.add_parser("get-unidic", parents=[common],
                         help="download UniDic 3.1 for readings/romaji (shows size and license first)")
    mu.add_argument("--yes", action="store_true", help="confirm the download")
    mu.set_defaults(func=cmd_get_unidic)
    mi = msub.add_parser("install", parents=[common],
                         help="install an optional data pack (shows source, size and license first; no pack: list)")
    mi.add_argument("pack", nargs="?")
    mi.add_argument("--yes", action="store_true", help="confirm the download")
    mi.set_defaults(func=cmd_install_pack)
    mt = msub.add_parser("translators", parents=[common], help="list configured translation models")
    mt.set_defaults(func=cmd_translators)

    pr = sub.add_parser("presets", parents=[common], help="list recognition presets")
    pr.set_defaults(func=cmd_presets)

    pb = sub.add_parser("probe", parents=[common], help="show streams of a media file")
    pb.add_argument("media")
    pb.set_defaults(func=cmd_probe)

    t = sub.add_parser("transcribe", parents=[common], help="recognise Japanese speech into a project")
    t.add_argument("media")
    t.add_argument("--replace-anyway", action="store_true",
                   help="replace the current lines even when this run hears far fewer (normally they are kept)")
    t.add_argument("--language", default="ja")
    t.add_argument("--preset", default=presets.DEFAULT_PRESET, help=", ".join(presets.PRESETS))
    t.add_argument("--mode", choices=["speech", "lyrics"], default="speech")
    t.add_argument("--model", help="override model id (see `models list`)")
    t.add_argument("--stream", type=int, help="absolute audio stream index (see `probe`)")
    t.add_argument("--start", help="range start, e.g. 1:30 or 90.5")
    t.add_argument("--end", help="range end")
    t.add_argument("--channel", default="mix", choices=["mix", "left", "right", "center", "mid", "side"])
    t.add_argument("--project", help="project file (.koto); default ~/.local/share/kotowanko/projects/")
    t.add_argument("--prompt", help="initial prompt/context hint (names, terms)")
    t.add_argument("--hotwords", help="hotwords hint")
    t.add_argument("--threads", type=int)
    t.add_argument("--no-split", action="store_true", help="keep the recogniser's long segments")
    t.add_argument("--no-vad-clip", action="store_true", help="do not snap line timing to detected speech")
    t.add_argument("--export", action="append", choices=list(export_svc.FORMATS), help="also export (repeatable)")
    t.add_argument("--output-dir", help="export directory (default: next to the media)")
    t.add_argument("--overwrite", action="store_true")
    t.set_defaults(func=cmd_transcribe)

    e = sub.add_parser("export", parents=[common], help="export a project")
    e.add_argument("project")
    e.add_argument("--format", required=True, choices=list(export_svc.FORMATS))
    e.add_argument("--languages", default="ja")
    e.add_argument("--output", help="explicit output file (single language)")
    e.add_argument("--output-dir")
    e.add_argument("--timestamps", action="store_true", help="TXT: prefix timestamps")
    e.add_argument("--raw-timing", action="store_true",
                   help="SRT: exact recognised times (no 0.3 s lead-out / 1 s minimum display)")
    e.add_argument("--layout", default="top", choices=list(export_svc.ASS_LAYOUTS),
                   help="ASS with two languages (en+ja): second language at the top, or stacked above")
    e.add_argument("--overwrite", action="store_true")
    e.set_defaults(func=cmd_export)

    lv = sub.add_parser("lyric-video", parents=[common],
                        help="a song and a picture → a video with karaoke Japanese, romaji and English")
    lv.add_argument("song", help="audio (or video) file with the song; only read")
    lv.add_argument("picture", help="picture shown behind the lyrics (any size: fitted over a blurred fill)")
    lv.add_argument("-o", "--output", help="video to write (.mp4 or .mkv; default: '<song> (lyrics).mp4')")
    lv.add_argument("--lines", default="karaoke,romaji,en",
                    help="what to show, top to bottom: karaoke (Japanese lighting up as sung) or ja, romaji, en")
    lv.add_argument("--lyrics", help="text file with the real lyrics: used as the text, only the timing comes from "
                                     "the song (sheets with romaji and translation lines are understood)")
    lv.add_argument("--project", help="lyrics project to use or create (default: the song's project)")
    lv.add_argument("--again", action="store_true", help="recognise again even if the project has lyrics")
    lv.add_argument("--no-second", action="store_true", help="skip the second hearing (faster, fewer flags)")
    lv.add_argument("--model", help="local translation model for the English (default translator)")
    lv.add_argument("--size", default="1920x1080")
    lv.add_argument("--fps", type=int, default=30)
    lv.add_argument("--overwrite", action="store_true")
    lv.set_defaults(func=cmd_lyric_video)

    ly = sub.add_parser("lyrics", parents=[common],
                        help="songs: separate vocals, recognise, mark uncertain lines/repeats (no guessing)")
    ly.add_argument("target", help="media file (recognises in lyrics mode first) or a project")
    ly.add_argument("--project")
    ly.add_argument("--start")
    ly.add_argument("--end")
    ly.add_argument("--stream", type=int)
    ly.add_argument("--no-second", action="store_true", help="skip the second recogniser (faster, fewer checks)")
    ly.set_defaults(func=cmd_lyrics)

    sl = sub.add_parser("second-listen", parents=[common],
                        help="catch missed speech and English the first recognition dropped (audio only)")
    sl.add_argument("project")
    sl.set_defaults(func=cmd_second_listen)

    rv = sub.add_parser("review", parents=[common],
                        help="second pass: a stronger model fixes mistranslations and literal idioms "
                             "(claude/codex send lines to Anthropic/OpenAI through your installed CLI)")
    rv.add_argument("project")
    rv.add_argument("--with", dest="reviewer", required=True,
                    help="claude | codex | local:<model id> (see `models translators`)")
    rv.add_argument("--model", help="model for the CLI, e.g. opus or sonnet (default: the CLI's own setting)")
    rv.add_argument("--force", action="store_true", help="review lines this reviewer already reviewed")
    rv.add_argument("--series", help="series for names and show description (default: from the file name)")
    rv.add_argument("--parallel", type=int, default=3, help="requests at once for claude/codex (default 3)")
    rv.set_defaults(func=cmd_review)

    dz = sub.add_parser("diarize", parents=[common], help="label lines by speaker (who speaks when; heuristic)")
    dz.add_argument("project")
    dz.add_argument("--speakers", type=int, help="number of speakers if you know it")
    dz.add_argument("--threshold", type=float, default=0.9, help="clustering threshold (higher = fewer speakers)")
    dz.set_defaults(func=cmd_diarize)

    es = sub.add_parser("escalate", parents=[common],
                        help="try harder on one line: re-recognise it from cleaned-up audio with each recogniser")
    es.add_argument("project")
    es.add_argument("segment", help="segment id (see `kotowanko segments P --json`)")
    es.add_argument("--variants", help="comma list: voice-band,denoise-gtcrn,denoise-dpdfnet,vocals (default: all installed)")
    es.add_argument("--presets", default="reazon,accurate")
    es.add_argument("--window", type=float, default=5.0, help="minimum passage length in seconds")
    es.set_defaults(func=cmd_escalate)

    mx = sub.add_parser("mux", parents=[common],
                        help="new MKV with subtitle tracks added (video/audio copied unchanged, verified)")
    mx.add_argument("media")
    mx.add_argument("--project", help="project (default: the media's project)")
    mx.add_argument("--languages", default="en",
                    help="comma list of tracks; join with + for one bilingual ASS track, e.g. en+ja,en,ja")
    mx.add_argument("--format", default="auto", choices=["auto", "srt", "ass"],
                    help="auto: ASS for bilingual tracks, SRT otherwise")
    mx.add_argument("--subs", action="append", default=[], metavar="FILE[:LANG[:TITLE]]",
                    help="add an existing subtitle file as well (LANG is a 3-letter code, e.g. eng)")
    mx.add_argument("--default", type=int, default=1, help="which added track is the default (1-based, 0 = none)")
    mx.add_argument("--replace-subs", action="store_true", help="drop the source's own subtitle tracks")
    mx.add_argument("--quick", action="store_true", help="skip the packet-count check")
    mx.add_argument("--output", help="output .mkv (default: <media>.kotowanko.mkv next to the media)")
    mx.add_argument("--overwrite", action="store_true")
    mx.set_defaults(func=cmd_mux)

    bn = sub.add_parser("burn", parents=[common], help="re-encode with subtitles drawn into the picture (verified)")
    bn.add_argument("media")
    bn.add_argument("--project", help="project (default: the media's project)")
    bn.add_argument("--language", default="en", help="e.g. en, or en+ja for bilingual")
    bn.add_argument("--subs", help="burn this subtitle file instead of exporting from the project")
    bn.add_argument("--layout", default="top", choices=list(export_svc.ASS_LAYOUTS))
    from .services.video import ENCODERS
    bn.add_argument("--encoder", default="auto", choices=list(ENCODERS),
                    help="auto: GPU (VAAPI HEVC) when it works, else libx264")
    bn.add_argument("--quality", type=int, help="CRF (x264/x265) or QP (VAAPI); lower is better, default 18-20")
    bn.add_argument("--audio", default="all", help="all, none, or an audio track number (0-based)")
    bn.add_argument("--output", help="output .mkv/.mp4 (default: <media>.burned-<lang>.mkv next to the media)")
    bn.add_argument("--overwrite", action="store_true")
    bn.set_defaults(func=cmd_burn)

    tr = sub.add_parser("translate", parents=[common],
                        help="translate a project, ASS/SSA, SRT, TXT or stdin (-): locally, or with your claude/codex CLI")
    tr.add_argument("input", help="project.koto, subtitles.ass/.ssa/.srt, text.txt or - for stdin")
    tr.add_argument("--target", default="en")
    tr.add_argument("--provider", default="local", choices=["local", "claude", "codex"],
                    help="local (default; nothing leaves the machine), or claude / codex: your installed CLI "
                         "translates and the lines are sent to Anthropic / OpenAI")
    tr.add_argument("--model", help="local: translation model id (see `models translators`); "
                                    "claude/codex: the CLI's model (e.g. opus, sonnet)")
    tr.add_argument("--segments", help="only these segment ids, comma-separated (see `segments`)")
    from .translate.providers import STYLES
    tr.add_argument("--style", default="natural", choices=list(STYLES))
    tr.add_argument("--encoding", help="override detected text encoding (e.g. cp932, euc_jp)")
    tr.add_argument("--project", help="project file to create/use for subtitle or text input")
    tr.add_argument("--include-karaoke", action="store_true", help="also translate ASS karaoke events")
    tr.add_argument("--force", action="store_true", help="re-translate current machine lines (never approved/manual)")
    tr.add_argument("--context", type=int, default=20, help="previous lines given to the translator as context")
    tr.add_argument("--no-sentence-units", action="store_true",
                    help="translate each subtitle piece alone instead of whole recognised sentences")
    tr.add_argument("--names", default="auto", choices=["auto", "use", "off"],
                    help="series name glossary: auto = refresh from all episodes and use (default)")
    tr.add_argument("--series", help="series this project belongs to (default: from the media file name)")
    tr.add_argument("--scene", help="optional note for the translator about the setting (PLaMo context), "
                                    "e.g. 'TV drama about two friends founding a startup'")
    tr.add_argument("--no-idioms", action="store_true",
                    help="do not give the translator the dictionary meaning of idioms and set phrases in a line")
    tr.add_argument("--export", action="append", choices=list(export_svc.FORMATS))
    tr.add_argument("--output", help="explicit output file (single export)")
    tr.add_argument("--output-dir")
    tr.add_argument("--overwrite", action="store_true")
    tr.set_defaults(func=cmd_translate)

    nm = sub.add_parser("names", parents=[common], help="series name glossary (built automatically; edit here)")
    nsub = nm.add_subparsers(dest="names_cmd", required=True)
    nb = nsub.add_parser("build", parents=[common], help="find names in all episodes of a series")
    nb.add_argument("inputs", nargs="*", help="projects (.koto) or media files of the series")
    nb.add_argument("--series", help="series name (default: from the file name); also assigns the inputs to it")
    nb.add_argument("--romanize-kanji", choices=["on", "off"],
                    help="give kanji names without English their romanised reading (a guess; saved per series)")
    nk = nsub.add_parser("lookup", parents=[common],
                         help="ONLINE, only when you run it: look up the official cast on AniList (sends the title)")
    nk.add_argument("input", nargs="?", help="a project or media file of the series")
    nk.add_argument("--series")
    nk.add_argument("--title", help="search with this title instead of the series name")
    nk.add_argument("--anilist-id", type=int, help="import the cast of this AniList show (from the search list)")
    nl = nsub.add_parser("list", parents=[common], help="show a series glossary")
    nl.add_argument("input", nargs="?", help="a project or media file of the series")
    nl.add_argument("--series")
    ns = nsub.add_parser("set", parents=[common], help="set the English for a name or term (yours is never overwritten)")
    ns.add_argument("source", help="Japanese as written, e.g. ガク")
    ns.add_argument("english")
    ns.add_argument("--kind", default="person", choices=["person", "place", "other", "term"])
    ns.add_argument("--input", help="a project or media file of the series")
    ns.add_argument("--series")
    for name, helptext in (("on", "use an entry"), ("off", "stop using an entry"), ("remove", "delete an entry")):
        x = nsub.add_parser(name, parents=[common], help=helptext)
        x.add_argument("source")
        x.add_argument("--input", help="a project or media file of the series")
        x.add_argument("--series")
    nse = nsub.add_parser("series", parents=[common], help="show or set which series a project belongs to")
    nse.add_argument("project")
    nse.add_argument("name", nargs="?")
    nm.set_defaults(func=cmd_names)

    from .japanese.romaji import LONG_STYLES, SYSTEMS
    rz = sub.add_parser("romanize", parents=[common], help="romaji or kana for a project, SRT, TXT, text or stdin")
    rz.add_argument("input", nargs="?", default="-", help="project.koto, subtitles.srt, text.txt or - (stdin)")
    rz.add_argument("--text", help="romanize this string directly")
    rz.add_argument("--system", default="hepburn", choices=list(SYSTEMS))
    rz.add_argument("--long-vowels", default="macron", choices=list(LONG_STYLES))
    rz.add_argument("--kana", choices=["hiragana", "katakana"], help="output kana instead of romaji")
    rz.add_argument("--no-capitalize", action="store_true")
    rz.add_argument("--no-hyphen", action="store_true", help="attach honorifics without a hyphen")
    rz.add_argument("--encoding")
    rz.add_argument("--project")
    rz.add_argument("--force", action="store_true", help="recompute current romaji (locked lines are kept)")
    rz.add_argument("--format", choices=list(export_svc.FORMATS))
    rz.add_argument("--output")
    rz.add_argument("--output-dir")
    rz.add_argument("--overwrite", action="store_true")
    rz.set_defaults(func=cmd_romanize)

    ev = sub.add_parser("evaluate", parents=[common],
                        help="score a project's subtitles against a reference track (chrF per time window)")
    ev.add_argument("project")
    ev.add_argument("--reference", required=True, help="media with a subtitle stream, or .ass/.srt")
    ev.add_argument("--ref-stream", type=int, help="subtitle stream index (default: first English)")
    ev.add_argument("--language", default="en")
    ev.add_argument("--start")
    ev.add_argument("--end")
    ev.add_argument("--window", type=float, default=30.0)
    ev.add_argument("--windows", action="store_true", help="include per-window texts (JSON)")
    ev.add_argument("--exclude-flags", nargs="*", help="drop lines carrying these flag codes (e.g. no_speech)")
    ev.set_defaults(func=cmd_evaluate)

    rs = sub.add_parser("resegment", parents=[common],
                        help="rebuild subtitle lines from stored raw recognition (no re-recognition)")
    rs.add_argument("project")
    rs.add_argument("--run", help="run id (default: latest finished)")
    rs.add_argument("--no-split", action="store_true")
    rs.add_argument("--no-vad-clip", action="store_true")
    rs.add_argument("--max-dur", type=float)
    rs.add_argument("--max-chars", type=int)
    rs.set_defaults(func=cmd_resegment)

    def _job_args(a):
        a.add_argument("--preset", default=presets.SUBTITLE_PRESET)
        a.add_argument("--model", help="translation model id")
        a.add_argument("--stream", type=int, help="audio stream index (default: Japanese/default track)")
        a.add_argument("--output-dir", help="where to write subtitles (default: next to each media file)")
        a.add_argument("--overwrite", action="store_true", help="replace existing subtitle files")
        a.add_argument("--redo-recognition", action="store_true",
                       help="recognise again even if a project exists (edited lines are still kept)")
        a.add_argument("--names", default="auto", choices=["auto", "use", "off"],
                       help="series name glossary: auto = build from all episodes and use (default)")
        a.add_argument("--polish", metavar="REVIEWER",
                       help="after translating, polish with claude | codex | local:<model id> (claude/codex send "
                            "each episode's lines to Anthropic/OpenAI through your installed CLI)")
        a.add_argument("--polish-model", help="model for the polishing CLI, e.g. opus")

    su = sub.add_parser("subtitle", parents=[common],
                        help="media → recognised, translated, verified subtitle files in one step")
    su.add_argument("media", nargs="+")
    su.add_argument("--target", default="en")
    su.add_argument("--languages", default="en", help="comma list to export: en, ja, romaji, hiragana")
    _job_args(su)
    su.set_defaults(func=cmd_subtitle)

    ba = sub.add_parser("batch", parents=[common], help="subtitle every media file under a folder (recursive)")
    ba.add_argument("folder")
    ba.set_defaults(func=cmd_batch)

    queue = sub.add_parser("queue", help="manage persistent subtitle jobs")
    actions = queue.add_subparsers(dest="queue_action", required=True)
    add = actions.add_parser("add", parents=[common], help="queue files and recursive folders")
    add.add_argument("inputs", nargs="+")
    add.set_defaults(func=cmd_queue)
    for parser in (ba, add):
        parser.add_argument("--translate", help="target language, e.g. en")
        parser.add_argument("--languages", help="comma list to export (default: the target, or ja)")
        _job_args(parser)
    for action in ("list", "run", "retry", "remove", "clear-done"):
        command = actions.add_parser(action, parents=[common])
        if action == "remove":
            command.add_argument("id", type=int)
        command.set_defaults(func=cmd_queue)

    cc = sub.add_parser("crosscheck", parents=[common],
                        help="second recogniser fixes words the first was unsure about (evidence kept)")
    cc.add_argument("project")
    cc.add_argument("--preset", default="reazon")
    cc.add_argument("--threshold", type=float, default=0.5, help="replace only below this word probability")
    cc.set_defaults(func=cmd_crosscheck)

    s = sub.add_parser("segments", parents=[common], help="list a project's segments")
    s.add_argument("project")
    s.set_defaults(func=cmd_segments)

    ed = sub.add_parser("edit", parents=[common], help="correct a segment's Japanese text or undo")
    ed.add_argument("project")
    ed.add_argument("--segment")
    ed.add_argument("--text")
    ed.add_argument("--undo", action="store_true")
    ed.set_defaults(func=cmd_edit)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "json"):
        args.json = False
    try:
        return args.func(args)
    except (FileNotFoundError, KeyError) as exc:
        _err(args, exc, EXIT_MISSING)
        return EXIT_MISSING
    except FileExistsError as exc:
        _err(args, exc, EXIT_ERR)
        return EXIT_ERR
    except (MediaError, ProjectError, RuntimeError, ValueError) as exc:
        _err(args, exc, EXIT_ERR)
        return EXIT_ERR
    except KeyboardInterrupt:
        return EXIT_CANCEL


def _err(args, exc, code) -> None:
    msg = str(exc).strip("'\"")
    if getattr(args, "json", False):
        print(json.dumps({"ok": False, "error": msg, "type": type(exc).__name__, "exit": code}, ensure_ascii=False))
    else:
        print(f"kotowanko: error: {msg}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
