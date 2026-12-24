"""Commands: doctor, models list/haas-weights, presets, probe, transcribe, diarize, escalate, second-listen, consensus, cut-lines, diagnose, segments, edit, resegment, crosscheck."""

from __future__ import annotations

import signal
import sys
from pathlib import Path

from .. import __version__
from ..asr import engines, presets
from ..media.extract import Cancelled
from ..media.probe import probe
from ..project.store import Project
from ..services import export as export_svc
from ..services import transcribe as tsvc
from ..timebase import fmt_clock, parse_clock
from .common import (
    EXIT_CANCEL,
    EXIT_MISSING,
    EXIT_OK,
    EXIT_USAGE,
    EXIT_VERIFY,
    _cancel_on_sigint,
    _cast_tip,
    _print,
    _progress_printer,
)


def cmd_doctor(args) -> int:
    from ..doctor import run_doctor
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


def cmd_haas_weights(args) -> int:
    from .. import paths
    from ..services import speech_models
    cfg = paths.load_config()
    if args.original:
        cfg.pop("haas_weights", None)
        paths.save_config(cfg)
    elif args.folder:
        own = Path(args.folder).expanduser().resolve()
        missing = [f for f in speech_models.HAAS_WEIGHTS if not (own / f).is_file()]
        if missing:
            print(f"{own} is not a folder of Haas weights: {', '.join(missing)} missing", file=sys.stderr)
            return EXIT_USAGE
        cfg["haas_weights"] = str(own)
        paths.save_config(cfg)
    entry = next((m for m in engines.discover_models(cfg) if m.engine == "haas"), None)
    if entry is None:
        print("The haas-ja pack is not installed (kotowanko models install haas-ja).", file=sys.stderr)
        return EXIT_MISSING
    _print(args, entry.to_json()) if args.json else print(f"{entry.name}\n{entry.path}")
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


def cmd_transcribe(args) -> int:
    if args.mode == "lyrics":
        print("lyrics mode is not implemented yet (milestone 7)", file=sys.stderr)
        return EXIT_MISSING
    from ..services import pipeline
    hotwords = args.hotwords
    if args.names != "off":
        job = pipeline.SubtitleJob(media=Path(args.media), project=Path(args.project) if args.project else None,
                                   preset=args.preset, recognise="always")
        _cast_tip(args, [job])
        hotwords = pipeline.with_name_hints(hotwords, pipeline.series_of(job), args.preset)
    req = tsvc.TranscribeRequest(
        media=Path(args.media), project=Path(args.project) if args.project else None,
        stream_index=args.stream, start=parse_clock(args.start) if args.start else 0,
        end=parse_clock(args.end) if args.end else None, preset=args.preset, model=args.model,
        language=args.language, channel_mode=args.channel, initial_prompt=args.prompt,
        hotwords=hotwords, threads=args.threads, subtitle_split=not args.no_split,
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


def cmd_diarize(args) -> int:
    from ..services.diarize import diarize_project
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
    from ..services.escalate import escalate
    cancel, previous = _cancel_on_sigint()
    try:
        res = escalate(Path(args.project), args.segment, tuple(args.variants.split(",")) if args.variants else None,
                       tuple(args.presets.split(",")) if args.presets else None, args.window, progress=_progress_printer(args), cancel=cancel)
    except Cancelled:
        return EXIT_CANCEL
    finally:
        signal.signal(signal.SIGINT, previous)
    lines = [f"window {res.window[0]:.2f}–{res.window[1]:.2f} s · {res.candidates} distinct hearing(s) · {res.elapsed_s} s"]
    lines += [f"  {a['engine']:<36} {a.get('text', '✗ ' + a.get('error', ''))}" for a in res.attempts]
    lines.append("Alternatives are on the line now (editor: keys 1–9). Nothing was replaced.")
    _print(args, res.to_json(), "\n".join(lines))
    return EXIT_OK


def cmd_second_listen(args) -> int:
    from ..services import second_listen
    cancel, previous = _cancel_on_sigint()
    try:
        res = second_listen.run(Path(args.project), progress=_progress_printer(args), cancel=cancel)
    except Cancelled:
        return EXIT_CANCEL
    finally:
        signal.signal(signal.SIGINT, previous)
    lines = [f"{res.gaps} missed stretch(es), {res.thin_lines} thin line(s), {res.swept} window(s) of undetected "
             f"audio listened to again · {res.elapsed_s} s",
             f"added {res.added} line(s), replaced {res.replaced}, English {res.english}, ignored {res.skipped_noise} "
             f"as noise; {res.sweep_added} of the added came from undetected audio (all flagged for review: N in "
             "the editor; `kotowanko diagnose` explains a time)"]
    lines += [f"  {d['at']:8.2f}  {d['text']}" + (f"   (was {d['was']!r})" if d.get("was") else "") for d in res.details]
    _print(args, res.to_json(), "\n".join(lines))
    return EXIT_OK


def cmd_consensus(args) -> int:
    from ..services import consensus
    ok, why = consensus.available()
    if not ok:
        print(f"error: {why}", file=sys.stderr)
        return EXIT_MISSING
    good, why = consensus.advisable(Path(args.project))
    if not good:  # asked for by name: say so, then do it (Ctrl+Z in the editor undoes it)
        print(f"warning: {why}", file=sys.stderr)
    cancel, previous = _cancel_on_sigint()
    try:
        res = consensus.run(Path(args.project), progress=_progress_printer(args), cancel=cancel,
                            all_lines=args.all, fast=args.fast)
    except Cancelled:
        return EXIT_CANCEL
    finally:
        signal.signal(signal.SIGINT, previous)
    lines = [f"{res.lines} line(s) heard by {', '.join(res.recognisers)} · {res.elapsed_s} s",
             f"changed {res.changed} to the version the recognisers agree on (flagged for review: N in the editor)"]
    lines += [f"  {d['at']:8.2f}  {d['text']}   (was {d['was']!r})" for d in res.details]
    _print(args, res.to_json(), "\n".join(lines))
    return EXIT_OK


def cmd_cut_lines(args) -> int:
    from ..services import line_cuts
    cancel, previous = _cancel_on_sigint()
    try:
        res = line_cuts.run(Path(args.project), progress=_progress_printer(args), cancel=cancel)
    except Cancelled:
        return EXIT_CANCEL
    finally:
        signal.signal(signal.SIGINT, previous)
    lines = [f"cut {res.cut} overlong line(s) into {res.lines}"]
    lines += [f"  {d['at']:8.2f}  {' | '.join(d['text'])}" for d in res.details]
    _print(args, res.to_json(), "\n".join(lines))
    return EXIT_OK


def cmd_diagnose(args) -> int:
    from ..services.diagnose import diagnose
    try:
        at = float(parse_clock(args.at))
    except ValueError as exc:
        print(f"error: --at: {exc}", file=sys.stderr)
        return EXIT_USAGE
    d = diagnose(Path(args.project), at, args.window)
    out = [f"{fmt_clock(at)}: {d.verdict}", "", "lines now:"]
    out += [f"  {x['start']:8.2f}–{x['end']:8.2f}  {x['text']}" + (f"  → {x['english']}" if x["english"] else "")
            for x in d.lines] or ["  (none)"]
    out += ["first recognition heard:"]
    out += [f"  {x['start']:8.2f}–{x['end']:8.2f}  {x['text']}" for x in d.heard] or ["  (nothing)"]
    out += ["first voice detector: " + ("not cached" if d.speech is None else
                                        ", ".join(f"{a:.2f}–{b:.2f}" for a, b in d.speech) or "no speech")]
    out += ["second listen:" + ("" if d.second_listen_ran else " has not run (or ran before it kept a record)")]
    for e in d.second_listen:
        heard = "  ".join(f"{k}: {e[k]}" for k in ("reazonspeech", "whisper", "vocals", "mix") if e.get(k))
        out.append(f"  {e['kind']:5} {e['a']:8.2f}–{e['b']:8.2f}  {e['outcome']}" + (f"   ({heard})" if heard else ""))
    _print(args, d.to_json(), "\n".join(out))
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


def cmd_resegment(args) -> int:
    from ..services.resegment import resegment
    seg = {k: v for k, v in (("max_dur", args.max_dur), ("max_chars", args.max_chars)) if v is not None}
    res = resegment(Path(args.project), args.run, split=not args.no_split, vad_clip=not args.no_vad_clip,
                    seg_settings=seg)
    _print(args, res.to_json(), f"replaced {res.replaced} line(s) with {res.created} "
                                f"({res.flagged} flagged); kept {res.kept_manual} edited/approved")
    return EXIT_OK


def cmd_crosscheck(args) -> int:
    from ..services.crosscheck import crosscheck_project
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
