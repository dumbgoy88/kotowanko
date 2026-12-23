"""Commands: translate, review, evaluate, names, models import-runtime/add-translator/translators."""

from __future__ import annotations

import json
import signal
import sys
from fractions import Fraction
from pathlib import Path

from ..media.extract import Cancelled
from ..media.probe import MediaError, probe
from ..project.store import Project
from ..services import export as export_svc
from ..timebase import parse_clock
from .common import (
    EXIT_CANCEL,
    EXIT_ERR,
    EXIT_MISSING,
    EXIT_OK,
    EXIT_USAGE,
    EXIT_VERIFY,
    _cancel_on_sigint,
    _print,
    _progress_printer,
)


def cmd_review(args) -> int:
    from dataclasses import asdict

    from ..services import review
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


def cmd_import_runtime(args) -> int:
    from ..translate.runtime import import_llama_build
    dest = import_llama_build(Path(args.source), args.name)
    _print(args, {"runtime": str(dest)}, f"imported llama.cpp runtime to {dest}")
    return EXIT_OK


def cmd_add_translator(args) -> int:
    from ..translate.server import TranslatorModel, add_model
    if sum(map(bool, (args.gguf, args.url, args.vote))) != 1:
        print("kotowanko: error: give exactly one of --gguf, --url or --vote", file=sys.stderr)
        return EXIT_USAGE
    if args.vote:
        from ..services.vote import MIN_VOTERS, voters
        ids = list(dict.fromkeys(x.strip() for x in args.vote.split(",") if x.strip()))
        m = TranslatorModel(id=args.id, kind="vote", format="vote", runtime="", context=0, voters=ids,
                            license=args.license or "see the voters", label=args.label or args.id)
        ready, missing = voters(m)
        if len(ready) < MIN_VOTERS:
            print(f"kotowanko: error: a vote needs at least {MIN_VOTERS} working translators. " + "; ".join(missing),
                  file=sys.stderr)
            return EXIT_USAGE
        add_model(m, make_default=args.default)
        _print(args, m.to_json(), f"added {m.id}: {', '.join(v.id for v in ready)} vote")
        return EXIT_OK
    m = TranslatorModel(id=args.id, kind="gguf" if args.gguf else "endpoint", format=args.format,
                        gguf=str(Path(args.gguf).resolve()) if args.gguf else None, runtime=args.runtime,
                        context=args.context, url=args.url, remote_model=args.remote_model,
                        license=args.license or "check model card", label=args.label or args.id,
                        n_cpu_moe=args.n_cpu_moe, fit_memory=args.fit_memory,
                        lora=str(Path(args.lora).resolve()) if args.lora else None, server_args=args.server_arg)
    if m.lora and not Path(m.lora).is_file():
        raise FileNotFoundError(m.lora)
    if m.gguf and not Path(m.gguf).is_file():
        raise FileNotFoundError(m.gguf)
    if m.url:
        from ..translate.server import endpoint_for
        endpoint_for(m)  # validates loopback/trusted host
    add_model(m, make_default=args.default)
    _print(args, m.to_json(), f"added translation model {m.id}")
    return EXIT_OK


def cmd_translators(args) -> int:
    from .. import paths as _paths
    from ..translate.server import list_models
    default = _paths.load_config().get("translation", {}).get("default")
    models = [m.to_json() for m in list_models()]
    if args.json:
        _print(args, {"default": default, "models": models})
        return EXIT_OK
    for m in models:
        star = "*" if m["id"] == default else " "
        where = m.get("gguf") or m.get("url") or "vote of " + ", ".join(m["voters"])
        size = f"{m['size_bytes'] / 2**30:.2f} GiB" if m.get("size_bytes") else ""
        print(f"{star} {m['id']:<22} {m['format']:<10} {size:>10}  {m['license']}\n    {where}")
    if not models:
        print("No translation models configured.")
    return EXIT_OK


def cmd_translate(args) -> int:
    from ..services import importer
    from ..services import translate as trsvc
    from ..translate.hosted import HOSTED, HostedError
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


def _reference_ass(ref: str, stream: int | None) -> str:
    """Read an .ass/.srt file, or extract a subtitle stream from a media file (read-only)."""
    import subprocess
    import tempfile
    path = Path(ref)
    if not path.is_file():
        raise FileNotFoundError(f"reference not found: {path}")
    if path.suffix.lower() in (".ass", ".ssa"):
        from ..text.encoding import read_text
        return read_text(path).text
    if path.suffix.lower() == ".srt":
        from ..formats.srt import parse_srt
        from ..text.encoding import read_text
        ev = parse_srt(read_text(path).text)
        # minimal ASS wrapper so one code path handles both
        from ..formats.ass import cs_to_ass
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
    from .. import evaluate as ev
    ref = ev.reference_from_ass(_reference_ass(args.reference, args.ref_stream))
    with Project.open(args.project) as proj:
        hyp = ev.hyp_from_project(proj, args.language, exclude_flags=set(args.exclude_flags or []))
        runs = proj.runs()
    start = parse_clock(args.start) if args.start else None
    end = parse_clock(args.end) if args.end else None
    if start is None or end is None:  # default: the span covered by recognition runs
        from ..timebase import TimeBase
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


def _series_arg(args) -> str:
    """--series wins; otherwise the series of the given project or media file."""
    from ..services import glossary as G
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


def cmd_notes(args) -> int:
    from ..services import wordplay
    ok, why = wordplay.available()
    if not ok:
        print(f"error: {why} (`kotowanko models get-unidic`, `kotowanko dict install`)", file=sys.stderr)
        return EXIT_MISSING
    res = wordplay.mark(Path(args.project))
    _print(args, res.to_json(), "\n".join(f"  {n['at']:8.2f}  {n['line']}\n            {n['note']}" for n in res.notes)
           or "no puns or twisted idioms found (dictionary heuristics: they find few, not all)")
    return EXIT_OK


def cmd_names(args) -> int:
    from ..services import glossary as G
    act = args.names_cmd
    if act == "build":
        paths_in = [Path(p) for p in args.inputs]
        projects = []
        for p in paths_in:
            if p.suffix == ".koto":
                projects.append(p)
            else:
                from ..services.transcribe import default_project_path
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
        tip = "" if any(e.origin == "online" for e in g.entries) else (
            "\ntip: `kotowanko names lookup` (anime, online: sends the title to AniList) is what fixes main "
            "characters' names the recogniser mishears")
        _print(args, g.to_json(), f"{series}: {len(g.enabled())} name(s) in use, {len(g.entries)} listed "
                                  f"from {len(g.projects)} episode(s) → {G.glossary_path(series)}\n"
                                  + "\n".join(_entry_line(e) for e in g.entries) + tip)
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
        from ..services import cast_lookup as CL
        if args.never:
            CL.decline(series)
            _print(args, {"series": series, "asked": False}, f"{series}: neither the app nor the tips will ask again")
            return EXIT_OK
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
    if act == "suggest":
        found = G.suggest_cast_names(series)
        accept = args.accept
        if accept is not None:
            chosen = [sg for sg in found if not accept or sg.source in accept]
            for sg in chosen:
                G.accept_alias(series, sg.source, sg.target, sg.cast)
            _print(args, [sg.__dict__ for sg in chosen], "\n".join(f"  {sg.source} → {sg.target}" for sg in chosen)
                   or "nothing to accept")
            return EXIT_OK
        _print(args, [sg.__dict__ for sg in found],
               "\n".join(f"  {sg.source} → {sg.target}   (sounds like {sg.cast}, {sg.score:.2f}; seen {sg.count}×)"
                         for sg in found) + ("\n\nAccept with: kotowanko names suggest --series "
                                             f"{json.dumps(series, ensure_ascii=False)} --accept SOURCE…" if found
                                             else "no suggestions (look up the cast first: `kotowanko names lookup`)"))
        return EXIT_OK
    if act == "honorifics":
        g = G.set_option(series, "honorifics", args.mode) if args.mode else G.load(series)
        mode = g.options.get("honorifics") or "keep"
        _print(args, {"series": series, "honorifics": mode},
               f"{series}: honorifics after glossary names are {'dropped' if mode == 'drop' else 'kept'}"
               + ("" if mode == "drop" else " (localised names still drop them)"))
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
