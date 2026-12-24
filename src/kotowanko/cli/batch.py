"""Commands: subtitle, batch, queue (one-step subtitles for many files)."""

from __future__ import annotations

import signal
import sys
from pathlib import Path

from ..media.extract import Cancelled
from ..media.probe import MediaError
from ..project.store import ProjectError
from .common import (EXIT_CANCEL, EXIT_ERR, EXIT_OK, EXIT_VERIFY, _cancel_on_sigint, _cast_tip, _print,
                     _progress_printer)

MEDIA_EXT = {".mkv", ".mp4", ".avi", ".mov", ".webm", ".mpg", ".mpeg", ".ts", ".m2ts", ".vob", ".wmv", ".flv",
             ".ogm", ".wav", ".flac", ".mp3", ".aac", ".m4a", ".ogg", ".opus", ".wma", ".ape"}


def _show_subtitles(files, timings):
    for out in files:
        ok = "✓" if out["verified"] else "✗ VERIFY FAILED"
        print(f"  {ok} {out['path']}  ({out['events']} lines{'; ' + out['detail'].split('; ', 1)[1] if '; ' in out['detail'] else ''})")
    print(f"  {timings}", file=sys.stderr)


def _run_subtitle_jobs(args, files: list[Path], languages: list[str]) -> int:
    from ..services import pipeline
    from ..services import translate as trsvc
    from ..translate.server import get_model
    session = None
    if any(l not in ("ja", "romaji", "hiragana", "katakana", "furigana") for l in languages):
        session = trsvc.TranslationSession(get_model(args.model))
    polish = getattr(args, "polish", None)
    if polish:
        from ..services import review as _review
        if polish in _review.HOSTED:
            print(f"Polishing sends each episode's lines to {_review.HOSTED[polish]}.", file=sys.stderr)
    cancel, previous = _cancel_on_sigint()
    results, failures = [], []

    def job_for(f: Path, recognise: str):
        return pipeline.SubtitleJob(media=f, target=args.target, languages=tuple(languages), preset=args.preset,
                                    output_dir=Path(args.output_dir) if args.output_dir else None,
                                    overwrite=args.overwrite, stream_index=args.stream, recognise=recognise,
                                    retranslate=args.retranslate,
                                    names=getattr(args, "names", "auto"),
                                    consensus=not getattr(args, "no_consensus", False), review=getattr(args, "polish", None) or "",
                                    review_model=getattr(args, "polish_model", None))
    recognise = "always" if args.redo_recognition else "if-needed"
    _cast_tip(args, [job_for(f, recognise) for f in files])
    try:
        if session and len(files) > 1 and getattr(args, "names", "auto") == "auto":
            # recognise every episode first: the name glossary then covers the whole series
            for i, f in enumerate(list(files), 1):
                if not args.json:
                    print(f"[{i}/{len(files)}] recognising {f.name}", file=sys.stderr)
                try:
                    pipeline.preflight(job_for(f, recognise), args.model)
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
                recognise="always" if args.redo_recognition else "if-needed", retranslate=args.retranslate,
                names=args.names,
                consensus=not getattr(args, "no_consensus", False))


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

    from ..services.queue import _job
    _cast_tip(args, [_job(i) for i in selected if i["state"] not in ("done", "failed")])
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
    from ..services.queue import Queue
    if not Path(args.folder).is_dir():
        raise FileNotFoundError(f"not a folder: {args.folder}")
    files = _queue_files([args.folder])
    queue = Queue()
    options = _batch_options(args)
    if any(lang not in ("ja", "romaji", "hiragana", "katakana", "furigana") for lang in options["languages"]):
        # Preserve batch's missing-model exit code before scheduling any work.
        from ..translate.server import get_model
        get_model(args.model)
    result = queue.add(files, options)
    return _run_queue(args, queue, set(result["added"] + result["skipped"]))


def cmd_queue(args) -> int:
    from ..services.queue import Queue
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
